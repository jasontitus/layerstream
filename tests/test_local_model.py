import http.client
import json
import threading
from types import SimpleNamespace

import pytest

from layerstream import deployment, local_chat, local_model, qwen_pack


def test_local_chat(monkeypatch):
    class Engine:
        tok = SimpleNamespace(encode=lambda text: [5], decode=lambda ids: "abc"[: len(ids)])

        def tokens(self, prompt, limit):
            yield from [1, 2][:limit]

    ready = threading.Event()
    listeners = []

    def create(address, handler):
        from http.server import HTTPServer

        srv = HTTPServer((address[0], 0), handler)
        listeners.append(srv)
        ready.set()
        return srv

    monkeypatch.setattr(local_chat, "HTTPServer", create)
    thread = threading.Thread(
        target=local_chat.serve, args=(Engine(), "tuned", 13373, 16), daemon=True
    )
    thread.start()
    assert ready.wait(3)
    server = listeners[0]

    def post(extra, **kwargs):
        conn = http.client.HTTPConnection(*server.server_address, timeout=3)
        payload = {"model": "tuned", "messages": [{"role": "user", "content": "test"}], **extra}
        conn.request(
            "POST",
            "/v1/chat/completions",
            json.dumps(payload),
            headers={"Content-Type": "application/json", "Host": "127.0.0.1:13373", **kwargs},
        )
        resp = conn.getresponse()
        return resp.status, resp.read().decode()

    try:
        assert json.loads(post({})[1])["choices"][0]["message"]["content"] == "ab"
        status, events = post(dict(stream=True))
        assert status == 200 and events.endswith("data: [DONE]\n\n")
        assert '"content": "a"' in events and '"content": "b"' in events
        for value in (
            dict(model="base"),
            dict(tools=[{}]),
            dict(max_tokens=16),
            dict(max_tokens=True),
        ):
            assert post(value)[0] == 400
        assert post({}, Origin="https://example.com")[0] == 403
        assert post({}, Host="bad.test")[0] == 403
    finally:
        server.shutdown()
        thread.join(3)


def test_reject_wrong_table_or_model(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            dict(
                model_type="qwen4_moe",
                text_config=dict(
                    num_hidden_layers=40, hidden_size=2048, ple_layer_ids=[2], split_ngram_parts=128
                ),
            )
        )
    )
    (tmp_path / qwen_pack.INDEX).write_text(
        json.dumps(
            dict(
                weight_map={"model.layers.1" + qwen_pack.NGRAM + "0.scales": "weights.safetensors"}
            )
        )
    )
    with pytest.raises(ValueError, match="Missing weight"):
        qwen_pack.check_bf16(tmp_path)
    (tmp_path / "weights.safetensors").touch()
    with pytest.raises(ValueError, match="BF16"):
        qwen_pack.check_bf16(tmp_path)
    (tmp_path / "ngram_table.bin").touch()
    with pytest.raises(ValueError, match="override"):
        qwen_pack.check_bf16(tmp_path)


def test_no_silent_switch_or_path_escape(tmp_path):
    s = SimpleNamespace(runs_root=tmp_path)
    p = tmp_path / "search"
    p.mkdir()
    (p / "search.json").write_text(json.dumps(dict(state="Complete", winner="../run")))
    with pytest.raises(ValueError, match="candidate"):
        local_model.selected(p)
    (p / "search.json").write_text(json.dumps(dict(state="Complete", winner="confirm-all")))
    (p / "confirm-all").symlink_to(tmp_path)
    assert not local_model.choices(tmp_path)
    with pytest.raises(ValueError, match="completed"):
        deployment.handle(s, "local", dict(run_dir=str(p)))
    s._deployment = (SimpleNamespace(poll=lambda: None), {}, None)
    with pytest.raises(ValueError, match="Stop"):
        deployment.handle(s, "local", dict(run_dir=str(p)))


def test_only_advertise_adapter(monkeypatch):
    models = [dict(id="base")]
    conn = SimpleNamespace(
        request=lambda *_: None,
        close=lambda: None,
        getresponse=lambda: SimpleNamespace(
            status=200, read=lambda n: json.dumps({"data": models})
        ),
    )
    monkeypatch.setattr(http.client, "HTTPConnection", lambda *a, **kw: conn)
    s = SimpleNamespace(
        _deployment=(SimpleNamespace(poll=lambda: None), dict(alias="fine", port=11122), None)
    )
    assert deployment.status(s)["state"] == "starting"
    models.append(dict(id="fine"))
    assert deployment.status(s)["models"] == ["fine"]


def test_direct_prompt_matches_evaluation():
    assert local_chat.render([dict(role="user", content="go")]) == (
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        "<|im_start|>user\ngo<|im_end|>\n<|im_start|>assistant\n<think></think>"
    )


def test_linked_view_uses_only_bf16_partitions(tmp_path, monkeypatch):
    model = tmp_path / "mlx"
    source = tmp_path / "original"
    out = tmp_path / "combo"
    for root in (model, source):
        root.mkdir()
        (root / "config.json").write_text(
            json.dumps(
                dict(
                    model_type="qwen4_moe",
                    text_config=dict(
                        num_hidden_layers=40,
                        hidden_size=2048,
                        ple_layer_ids=[2],
                        split_ngram_parts=128,
                    ),
                    quantization=dict(mode="affine", bits=4),
                )
            )
        )
        (root / "tokenizer.json").write_text("{}")
    prefix = "model.layers.1" + qwen_pack.NGRAM
    for root, weights in [
        (model, {"model.layers.1.q_proj": "m.safetensors", prefix + "0.scales": "m.safetensors"}),
        (source, {prefix + f"shard_{i}.weight": "bf.safetensors" for i in range(128)}),
    ]:
        (root / qwen_pack.INDEX).write_text(json.dumps(dict(weight_map=weights)))
        for file in set(weights.values()):
            (root / file).touch()
    monkeypatch.setattr(
        qwen_pack, "ShardedNgrams", lambda *args: SimpleNamespace(scale=None, ends=[160003584])
    )
    qwen_pack.compose(model, source, out)
    parts = qwen_pack.check_bf16(out)
    assert len(parts) == 128 and set(parts.values()) == {"bf.safetensors"}
    assert (out / "bf.safetensors").resolve() == source / "bf.safetensors"
    assert (out / "m.safetensors").resolve() == model / "m.safetensors"
    assert "scales" in (model / qwen_pack.INDEX).read_text()
    assert "scales" not in (out / qwen_pack.INDEX).read_text()
    with pytest.raises(FileExistsError):
        qwen_pack.compose(model, source, out)
    (model / "tokenizer.json").write_text('{"other": 1}')
    with pytest.raises(ValueError, match="mismatch"):
        qwen_pack.compose(model, source, tmp_path / "other")


def test_preview_cannot_choose_arbitrary_destination(monkeypatch):
    requests = []
    response = dict(choices=[dict(message=dict(content="A"), finish_reason="stop")])
    conn = SimpleNamespace(
        request=lambda method, url, data, headers: requests.append((url, json.loads(data))),
        getresponse=lambda: SimpleNamespace(status=200, read=lambda size: json.dumps(response)),
        close=lambda: None,
    )

    def connect(host, port, timeout):
        assert (host, port) == ("127.0.0.1", 12345)
        return conn

    monkeypatch.setattr(http.client, "HTTPConnection", connect)
    sup = SimpleNamespace(
        _deployment=(
            SimpleNamespace(poll=lambda: None),
            dict(id="ok", alias="tuned", port=12345),
            None,
        )
    )
    with pytest.raises(ValueError):
        deployment.handle(sup, "ask", dict(id="old", prompt="test"))
    result = deployment.handle(sup, "ask", dict(id="ok", prompt="test", alias="base", port=9999))
    assert result == {"answer": "A", "capped": False}
    assert requests[0][1]["model"] == "tuned"


def test_port_check_allows_restart_but_rejects_another_listener():
    import socket

    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.listen(1)
        with pytest.raises(OSError):
            deployment._check_port(port)
        with socket.create_connection(("127.0.0.1", port)) as client:
            conn, _ = sock.accept()
            conn.close()
            assert client.recv(1) == b""
    deployment._check_port(port)
