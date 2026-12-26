"""Single-request loopback chat for LayerStream Qwen4 adapters."""

import json
import time
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer


def render(messages):
    if not isinstance(messages, list) or not messages:
        raise ValueError("Supply text chat messages")
    parts = []
    for message in messages:
        if not isinstance(message, dict) or message.get("role") not in (
            "system",
            "user",
            "assistant",
        ):
            raise ValueError("Use system, user and assistant text turns")
        content = message.get("content")
        if isinstance(content, list) and all(
            isinstance(x, dict) and x.get("type") == "text" and isinstance(x.get("text"), str)
            for x in content
        ):
            content = "".join(x["text"] for x in content)
        if not isinstance(content, str):
            raise ValueError("This endpoint accepts text only")
        if any(mark in content for mark in ("<|im_start|>", "<|im_end|>")):
            raise ValueError("Unexpected chat delimiter in message text")
        parts.append(f"<|im_start|>{message['role']}\n{content}<|im_end|>\n")
    if messages[0]["role"] != "system":
        parts.insert(0, "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n")
    return "".join(parts) + "<|im_start|>assistant\n<think></think>"


class Qwen:
    def __init__(self, model, weights, recipe, tensors):
        import psutil

        from .backends.mlx_backend import MLXStreamingBackend
        from .config import RunConfig
        from .data import SimpleTokenizerAdapter

        memory = psutil.virtual_memory()
        budget = min(40, memory.total / 2**30, memory.available / 2**30 + 3)
        if budget < 10:
            raise ValueError("Insufficient memory to load the Qwen4 suffix")
        self.b = b = MLXStreamingBackend(str(model), target_memory_gb=budget)
        self.tok = SimpleTokenizerAdapter.load(model, b.spec.vocab_size)
        if not getattr(self.tok, "qwen4", False):
            raise ValueError("Expected the Qwen4 chat tokenizer")
        self.stop = {self.tok.eos_token_id}
        eos = b._mlx_cfg.get("eos_token_id")
        self.stop.update(eos if isinstance(eos, list) else [eos])
        cfg = RunConfig(
            model=str(model),
            data="",
            output_dir="",
            backend="mlx",
            quant_mode=b.spec.native_quant,
            **recipe,
        )
        cfg.validate()
        b.setup_suffix(cfg.boundary_layer, cfg)
        loaded = b.warmstart_weights(weights)
        if (
            loaded["copied"] != tensors
            or not tensors
            or any(v for k, v in loaded.items() if k.startswith("skipped"))
        ):
            raise ValueError("The adapter did not bind completely")
        b.container.eval()
        b._set_adapters_enabled(True)
        self.embed = b._load_embedding_only()
        self.prefix = {}
        for i in range(b.boundary_layer):
            if b.active_memory_gb() + 5 >= b.usable_limit_gb:
                break
            layer = b._load_single_layer(i)
            # Keep the same recurrence as generation.Session._sweep. Calling eval()
            # on frozen Qwen layers selects a different BF16 Metal kernel.
            self.prefix[i] = layer
        print(
            f"Loaded {len(self.prefix)}/{b.boundary_layer} prefix layers. Remaining layers stream from the model directory.",
            flush=True,
        )

    def tokens(self, ids, limit):
        b = self.b
        mx = b.mx
        states = []
        for step in range(limit):
            x = mx.array([ids], dtype=mx.int32)
            h = self.embed(x)
            if b._has_hc_mixer and b._hc_count > 1:
                h = mx.tile(h, (1, 1, b._hc_count))
            for i in range(b.spec.num_layers):
                layer = (
                    self.prefix.get(i)
                    if i < b.boundary_layer
                    else b.container.blocks[i - b.boundary_layer]
                )
                streamed = layer is None
                if streamed:
                    layer = b._load_single_layer(i)
                if step == 0:
                    states.append(b._generation_cache(layer))
                h = b._call_decoder_layer(layer, h, input_ids=x, cache=states[i])
                if streamed or (i + 1) % 4 == 0:
                    mx.eval(h)
                del layer
            logits = b.container.head(b.container.norm(h)[:, -1, :]).astype(mx.float32)
            if not mx.all(mx.isfinite(logits)).item():
                raise ValueError("Non-finite logits")
            token = mx.argmax(logits, axis=-1).item()
            b._check_memory_limit("local generation")
            if token in self.stop:
                return
            yield token
            ids = [token]


def serve(engine, alias, port, ctx):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def setup(self):
            super().setup()
            self.connection.settimeout(60)

        def reply(self, value, status=200):
            data = json.dumps(value).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def allowed(self):
            p = self.server.server_port
            return self.headers.get("Host") in {
                f"127.0.0.1:{port}",
                f"localhost:{port}",
                f"127.0.0.1:{p}",
                f"localhost:{p}",
            } and not self.headers.get("Origin")

        def do_GET(self):
            if not self.allowed():
                return self.send_error(403)
            if self.path == "/v1/models":
                return self.reply(
                    dict(
                        object="list", data=[dict(id=alias, object="model", owned_by="layerstream")]
                    )
                )
            if self.path == "/health":
                return self.reply(dict(status="ok"))
            self.send_error(404)

        def do_POST(self):
            if not self.allowed():
                return self.send_error(403)
            if self.path != "/v1/chat/completions":
                return self.send_error(404)
            streaming = False
            try:
                length = int(self.headers.get("Content-Length", 0))
                if (
                    not 1 <= length <= 1048576
                    or self.headers.get_content_type() != "application/json"
                ):
                    raise ValueError("Expected a JSON body under 1 MiB")
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict) or body.get("model") != alias:
                    raise ValueError(f"Use model {alias}")
                if body.get("tools") or body.get("n", 1) != 1:
                    raise ValueError("Use text only, no tools and one completion")
                prompt = engine.tok.encode(render(body.get("messages")))
                bos = getattr(engine.tok, "bos_token_id", None)
                if bos is not None and prompt[:1] != [bos]:
                    prompt.insert(0, bos)
                raw_limit = body.get("max_tokens")
                if raw_limit is None:
                    raw_limit = body.get("max_completion_tokens")
                limit = min(512, ctx - len(prompt)) if raw_limit is None else raw_limit
                if type(limit) is not int or not 1 <= limit <= ctx - len(prompt):
                    raise ValueError(f"Prompt plus output must fit {ctx} tokens")
                common = dict(
                    id="chatcmpl-" + uuid.uuid4().hex, created=int(time.time()), model=alias
                )

                def event(delta, finish=None):
                    data = dict(
                        **common,
                        object="chat.completion.chunk",
                        choices=[dict(index=0, delta=delta, finish_reason=finish)],
                    )
                    self.wfile.write(("data: " + json.dumps(data) + "\n\n").encode())
                    self.wfile.flush()

                streaming = body.get("stream") is True
                if streaming:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    event(dict(role="assistant"))
                tokens = []
                sent = ""
                for token in engine.tokens(prompt, limit):
                    tokens.append(token)
                    if streaming:
                        text = engine.tok.decode(tokens)
                        if text.startswith(sent) and not text.endswith("\ufffd") and text != sent:
                            event(dict(content=text[len(sent) :]))
                            sent = text
                finish = "length" if len(tokens) == limit else "stop"
                text = engine.tok.decode(tokens)
                if streaming:
                    if text != sent:
                        if text.startswith(sent):
                            tail_chunk = text[len(sent) :]
                        else:
                            common_len = 0
                            for ca, cb in zip(sent, text):
                                if ca != cb:
                                    break
                                common_len += 1
                            tail_chunk = text[common_len:]
                        if tail_chunk:
                            event(dict(content=tail_chunk))
                    event({}, finish)
                    self.wfile.write(b"data: [DONE]\n\n")
                else:
                    self.reply(
                        dict(
                            **common,
                            object="chat.completion",
                            choices=[
                                dict(
                                    index=0,
                                    message=dict(role="assistant", content=text),
                                    finish_reason=finish,
                                )
                            ],
                            usage=dict(
                                prompt_tokens=len(prompt),
                                completion_tokens=len(tokens),
                                total_tokens=len(prompt) + len(tokens),
                            ),
                        )
                    )
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                return
            except Exception as e:
                if not streaming:
                    self.reply(
                        dict(error=dict(message=str(e))), 400 if isinstance(e, ValueError) else 500
                    )
                else:
                    raise

    with HTTPServer(("127.0.0.1", port), Handler) as server:
        server.serve_forever()
