"""Greedy answer cache regressions. No external weights or sockets."""

from types import SimpleNamespace as NS

import pytest

from layerstream.backends import _mlx_runtime_usable
from layerstream.generation import Session, Store, answer_bank, digest, prompt_ids


def test_unlabeled_questions_do_not_use_reference_or_its_length(tmp_path):
    tok = NS(qwen4=True, encode=lambda text: list(text.encode()), bos_token_id=1)
    bank = tmp_path / "bank.jsonl"
    bank.write_text('{"prompt":"Test"}\n{"prompt":"Test","answer":"' + "a" * 1000 + '"}\n')
    rows, dropped = answer_bank(bank, tok, 200)
    assert not dropped and rows[0].response_text is None
    assert rows[0].cache_key == rows[1].cache_key
    ids = prompt_ids(rows[0], tok, True)
    assert ids == prompt_ids(rows[1], tok, True)
    assert bytes(ids[1:]).endswith(b"<|im_start|>assistant\n<think></think>")
    assert answer_bank(bank, tok, len(ids) - 1) == ([], 2)
    bank.write_text('{"prompt":" "}')
    with pytest.raises(ValueError, match="nonempty"):
        answer_bank(bank, tok, 200)


def test_generation_store_identity_integrity_and_quota(tmp_path):
    stats = {"bytes_written": 0}
    store = Store(tmp_path, "model", 1, stats)
    key = ("prompt", "x", 7)
    store.put(key, b"data")
    assert store.get(key) == b"data"
    assert Store(tmp_path, "other", 1, stats).get(key) is None
    assert store.get(("prompt", "x", 8)) is None
    store.path(key).write_bytes(store.path(key).read_bytes()[:-1])
    with pytest.raises(ValueError, match="checksum"):
        store.get(key)
    with pytest.raises(OSError, match="quota"):
        Store(tmp_path, "model", 0, stats).put(("new",), b"data")


def test_prompt_is_independent_of_target():
    tok = NS(qwen4=True, encode=lambda text: [42] if text == "</think>" else [])
    for answer in [22, 17]:
        row = NS(
            input_ids=[1, 2, answer],
            labels=[-100, -100, answer],
            prompt_text="<|im_start|>assistant\n<think>",
        )
        assert prompt_ids(row, tok) == [1, 2]
        assert prompt_ids(row, tok, True) == [1, 2, 42]
    row.labels = [1, 2, 3]
    with pytest.raises(ValueError, match="nonempty"):
        prompt_ids(row, tok)


@pytest.mark.skipif(not _mlx_runtime_usable(), reason="Requires MLX")
def test_greedy_tree_cross_adapter_divergence_and_batching(tmp_path):
    import mlx.core as mx
    from mlx_lm.models.cache import ArraysCache

    class Fake:
        name = "mlx"
        boundary_layer = 2
        usable_limit_gb = 12
        _mlx_cfg = {"eos_token_id": 0}
        _has_hc_mixer = False
        spec = NS(boundary_width=1, vocab_size=20)
        streamer = NS(
            model_dir=tmp_path / "model",
            weight_map={},
            config={},
            has_local_prefix_shards=lambda k: True,
        )
        training = True
        enabled = True
        loads = 0
        variant = 1
        blocks = ["suffix"]

        def __init__(self):
            self.mx = mx
            self.container = self
            self.streamer.model_dir.mkdir()

        def eval(self):
            self.train(False)

        def train(self, mode):
            self.training = mode

        def _set_adapters_enabled(self, enabled):
            self.enabled = enabled

        def _load_embedding_only(self):
            return lambda ids: ids[..., None].astype(mx.float32)

        def _load_single_layer(self, i):
            self.loads += 1
            return i

        def _generation_cache(self, layer):
            return ArraysCache(size=1)

        def _call_decoder_layer(self, layer, h, mask, input_ids, cache):
            assert not self.training
            if layer == "suffix":
                return h
            # Prefix state depends on every token, including prior generated IDs.
            result = mx.cumsum(h, axis=1) + (0 if cache[0] is None else cache[0])
            cache[0] = result[:, -1:]
            return result

        def norm(self, h):
            return h

        def head(self, h):
            # [1] -> 2 -> 3 or 4 -> 0. [2] -> 0.
            ids = [
                2 if v == 1 else (4 if self.enabled and self.variant else 3) if v == 4 else 0
                for v in h[:, 0].tolist()
            ]
            return mx.eye(20)[mx.array(ids)]

        def _check_memory_limit(self, where):
            pass

    backend = Fake()
    cfg = NS(
        quant_mode="bf16",
        rco_target_bpw=2,
        boundary_layer=2,
        cache=NS(cache_dir=tmp_path / "bank", disk_quota_gb=1),
        lora_rank=1,
        lora_alpha=1,
        target_modules=["q_proj"],
        freeze_readout_layers=0,
    )

    def session():
        return Session(backend, cfg, NS(eos_token_id=0))

    ids = [[1], [2], [1]]
    a = session()
    assert a.generate(ids, None, 8) == [[2, 3, 0], [0], [2, 3, 0]]
    assert backend.loads == 6 and a.stats["prefix_passes"] == 3
    b = session()
    assert b.generate(ids, "variant", 8) == [[2, 4, 0], [0], [2, 4, 0]]
    assert b.stats["hits"] == 3 and b.stats["misses"] == 1
    assert backend.loads == 8 and backend.training and backend.enabled
    cfg.lora_alpha = 1.0  # Identical CLI and Python recipes must share generated answers.
    c = session()
    assert c.generate(
        [[1]], "variant", 1, prepare=lambda: pytest.fail("cache hit loaded model")
    ) == [[2]]
    assert c.generate(ids, "variant", 12) == [[2, 4, 0], [0], [2, 4, 0]]
    assert c.stats["answer_hits"] == 3
    backend.variant = 0
    assert c.generate(ids, "changed", 2) == [[2, 3], [0], [2, 3]]
    preview = session()
    assert preview.generate(
        ids, "changed", 1, prepare=lambda: pytest.fail("short preview loaded model")
    ) == [[2], [0], [2]]
    assert preview.stats["answer_hits"] == 2
    assert c.generate(ids, "changed", 9) == [[2, 3, 0], [0], [2, 3, 0]]
    assert backend.loads == 8
    assert c.store.get(("boundary", digest([1]), [2, 4])) is not None
    cfg.lora_layers = [2]
    masked = session()
    assert masked.generate(ids, "variant", 8) == [[2, 3, 0], [0], [2, 3, 0]]
    assert masked.stats["answer_hits"] == 0 and backend.loads == 8
