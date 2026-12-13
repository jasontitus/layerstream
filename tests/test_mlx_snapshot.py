"""Small, local cache round trips, including Qwen4 incremental decode."""

import pytest

from layerstream.backends import _mlx_runtime_usable

if not _mlx_runtime_usable():
    pytest.skip("MLX unavailable", allow_module_level=True)

import mlx.core as mx  # noqa: E402
from mlx_lm.models.cache import ArraysCache, KVCache  # noqa: E402

from layerstream.mlx_snapshot import flatten, restore  # noqa: E402
from layerstream.models.qwen4_moe_mlx import (  # noqa: E402
    Attention,
    GatedDeltaNet,
    PLELayer,
    QSACache,
    TextArgs,
)


def equal(a, b):
    assert a.dtype == b.dtype
    assert mx.array_equal(a, b).item()


def same_cache(left, right):
    a, b = flatten(left), flatten(right)
    assert a.keys() == b.keys()
    for key in a:
        equal(a[key], b[key])


def round_trip(tmp_path, original, blank):
    path = str(tmp_path / "cache.safetensors")
    mx.save_safetensors(path, flatten(original))
    assert restore(blank, mx.load(path)) is blank
    same_cache(original, blank)
    return blank


@pytest.mark.parametrize("n", [0, 1, 255, 256, 257])
def test_kv_trim_and_append(tmp_path, n):
    def append(cache, size):
        k = mx.arange(4 * size * 3).reshape(2, 2, size, 3).astype(mx.bfloat16)
        cache.update_and_fetch(k, k[..., :2])

    cache = KVCache()
    append(cache, n + 3)
    cache.trim(3)
    tensors = flatten(cache)
    if n:
        assert tensors["keys"].shape == (2, 2, n, 3)
        assert tensors["values"].shape == (2, 2, n, 2)
    else:
        assert set(tensors) == {"meta"}
    restored = round_trip(tmp_path, cache, KVCache())
    for size in [1, 3, 258]:
        for obj in (cache, restored):
            append(obj, size)
        same_cache(cache, restored)


@pytest.mark.parametrize("size,indexed", [(3, True), (11, True), (9, False)])
def test_qsa_decode_across_pool_boundaries(tmp_path, size, indexed):
    args = TextArgs(
        hidden_size=32,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        indexer_n_heads=2 if indexed else None,
        indexer_head_dim=16,
        indexer_budget=4,
        indexer_compress_ratio=4,
    )
    layer = Attention(args)
    original = QSACache(4, pos_offset=51)
    mx.eval(layer(mx.random.normal((1, size, 32)), cache=original))
    tensors = flatten(original)
    if indexed:
        assert tensors["raw_keys"].shape[1] == size
        if size >= 4:
            assert tensors["pooled"].shape[1] == size // 4
    else:
        assert set(tensors) == {"keys", "values", "meta"}
    restored = round_trip(tmp_path, original, QSACache(4))
    assert restored.rope_offset == 51 + size
    assert restored.pooled_f32_t is None
    for count in (1, 1, 4, 3):
        x = mx.random.normal((1, count, 32))
        equal(layer(x, cache=original), layer(x, cache=restored))
        same_cache(original, restored)


def test_qsa_capacity_growth_and_reuse(tmp_path):
    def append(cache, start, count):
        keys = mx.arange(start, start + count).reshape(1, count, 1).astype(mx.bfloat16)
        cache.write_raw(keys)
        old, blocks = cache.pooled_len, (start + count) // cache.ratio
        if blocks != old:
            values = mx.arange(old, blocks).reshape(1, -1, 1).astype(mx.float32)
            cache.write_pooled(values, old, blocks)
        cache.kv.update_and_fetch(keys[:, None], keys[:, None].astype(mx.float16))

    original = QSACache()
    append(original, 0, 255)
    saved = flatten(original)
    restored = round_trip(tmp_path, original, QSACache())
    assert restored.raw_keys.shape[1] == 255
    assert restored.pooled.shape[1] == 63
    assert restored.kv.keys.shape[2] == 255
    for start, count in [(255, 1), (256, 1), (257, 260)]:
        for cache in (restored, original):
            append(cache, start, count)
        same_cache(original, restored)
        n = original.pooled_len
        equal(original.pooled_f32_view(n), restored.pooled_f32_view(n))
    # Appending in the original's spare capacity must leave prior snapshots unchanged.
    previous = restore(QSACache(), saved)
    assert previous.offset == 255 and previous.pooled_len == 63
    equal(previous.raw_keys, original.raw_keys[:, :255])


def test_gdn_and_ple_decode(tmp_path):
    args = TextArgs(
        hidden_size=32,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        hc_count=2,
        vocab_size=64,
        eos_token_id=63,
        ngram_vocab_size_base=101,
        heads_per_ngram=2,
    )
    gdn = GatedDeltaNet(args)
    gdn.eval()
    ple = PLELayer(args, 0)
    table = ple.ple_embedding.ngram_embedding
    table.weight = mx.random.normal((table.rows, table.head_dim))
    ple.conv_weight = mx.random.normal(ple.conv_weight.shape)

    def run(cache, x, tokens):
        y = gdn(x, cache=cache)
        return ple(mx.concatenate([x, y], axis=-1), mx.array([tokens]), cache)

    cache = ArraysCache(4)
    mx.eval(run(cache, mx.random.normal((1, 5, 32)), [7, 63, 9, 8, 1]))
    assert cache[3].dtype == mx.int64
    restored = round_trip(tmp_path, cache, ArraysCache(4))
    for tokens in ([4], [5, 63, 6]):
        x = mx.random.normal((1, len(tokens), 32))
        equal(run(cache, x, tokens), run(restored, x, tokens))
        same_cache(cache, restored)


def test_recurrent_sparse_slots_and_independent_snapshots(tmp_path):
    cache = ArraysCache(4, left_padding=[1, 0])
    cache.prepare([10, 8])
    cache[2] = mx.ones((2, 3, 4), dtype=mx.float16)
    snapshot = flatten(cache)
    clone = restore(ArraysCache(4), snapshot)
    clone[2][0] = 9
    clone.advance(2)
    cache[2][1] = 7
    assert mx.all(snapshot["slot2"] == 1).item()
    equal(snapshot["lengths"], mx.array([10, 8]))
    assert clone[0] is None and clone[3] is None
    restored = round_trip(tmp_path, clone, ArraysCache(4))
    equal(restored.make_mask(8), clone.make_mask(8))


def test_strict_schema_and_shape_validation():
    q = QSACache(2)
    x = mx.ones((1, 5, 8))
    q.write_raw(x)
    q.write_pooled(x[:, :2], 0, 2)
    q.kv.update_and_fetch(x[:, None], x[:, None])
    data = flatten(q)
    for bad in (
        {k: v for k, v in data.items() if k != "raw_keys"},
        dict(data, pooled=x),
        dict(data, keys=x),
        dict(data, values=data["values"].astype(mx.int32)),
        dict(data, raw_keys=x[:, :-1]),
        dict(data, bogus=x),
        dict(data, meta=data["meta"].astype(mx.float32)),
    ):
        dest = QSACache(2)
        with pytest.raises(ValueError):
            restore(dest, bad)
        assert dest.offset == 0 and dest.raw_keys is None
    for dest in (KVCache(), QSACache(4), ArraysCache(2)):
        with pytest.raises(ValueError):
            restore(dest, data)
    with pytest.raises(ValueError):
        restore(ArraysCache(2), flatten(ArraysCache(4)))
    with pytest.raises(TypeError):
        flatten(object())
