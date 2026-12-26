"""DPO reference scores belong to one training run and a specific loss mask."""

import numpy as np
import pytest

from layerstream.quant_cache import PackedBoundaryCache, token_row_key


def test_reference_scores_do_not_leak_between_masks_or_runs(tmp_path):
    binding = {"model_sha256": "example", "boundary_layer": 1}
    cache = PackedBoundaryCache(tmp_path, binding)
    states = np.zeros((3, 4), dtype=np.float32)
    row = token_row_key([1, 2, 3])
    other = token_row_key([4, 2, 3])
    cache.put(row, states, ref_logprob=-99.0)
    cache.put(other, states)
    cache.set_ref_logprob(other, -88.0)
    cache.flush_index()
    original = cache.index_path.read_bytes()

    # Old indexes have one score per token sequence. Its mask is unknown.
    long_target = [-100, 2, 3]
    short_target = [-100, -100, 3]
    assert cache.get_ref_logprob(row, labels=long_target) is None
    cache.set_ref_logprob(row, -4.0, labels=long_target)
    assert cache.get_ref_logprob(row, labels=short_target) is None
    assert cache.get_ref_logprob(other, labels=long_target) is None
    cache.set_ref_logprob(row, 0.0, labels=short_target)
    assert cache.get_ref_logprob(row, labels=list(long_target)) == -4.0
    assert cache.get_ref_logprob(row, labels=short_target) == 0.0
    assert cache.get_ref_logprob(row) == -99.0
    assert cache.index_path.read_bytes() == original

    # A future index flush must also leave the in-memory scores out of the packs.
    cache.flush_index()
    assert cache.index_path.read_bytes() == original
    next_run = PackedBoundaryCache(tmp_path, binding)
    assert next_run.get_ref_logprob(row, labels=long_target) is None
    assert next_run.get_ref_logprob(row, labels=short_target) is None
    assert next_run.get_ref_logprob(row) == -99.0
    assert next_run.get_ref_logprob(other) == -88.0
    with pytest.raises(KeyError):
        next_run.set_ref_logprob("unknown", -1.0, labels=long_target)


def test_bound_dpo_reference_persistence_and_invalidation_across_trials(tmp_path):
    binding = {"model_sha256": "example", "boundary_layer": 2}
    suffix_ctx = {
        "binding": binding,
        "backend": "torch",
        "quant_mode": "bf16",
        "rco_target_bpw": 4.0,
        "cache_dtype": "fp8",
        "group_size": 32,
        "ce_chunk_tokens": 256,
        "suffix_files": {"model.safetensors": [1024, 999]},
    }
    row = token_row_key([10, 20, 30])
    labels_a = [-100, 20, 30]
    labels_b = [-100, -100, 30]

    with PackedBoundaryCache(tmp_path, binding, ref_binding=suffix_ctx) as trial1:
        trial1.put(row, np.ones((3, 8), dtype=np.float32), flush=True)
        trial1.set_ref_logprob(row, -3.25, labels=labels_a)
        trial1.flush_ref_logprobs()

    # Only allowed cache filenames exist (compatible with Studio /api/cache/purge allowlist)
    allowed_names = {"index.json", "binding.json", "source_files.json", ".writer.lock"}
    for f in tmp_path.iterdir():
        assert f.name in allowed_names or (f.name.startswith("pack_") and f.suffix == ".bin")

    # Trial 2 with identical suffix_ctx + labels reuses persisted score; unbound or altered ctx returns None
    with PackedBoundaryCache(tmp_path, binding, ref_binding=suffix_ctx) as trial2:
        assert trial2.get_ref_logprob(row, labels=labels_a) == -3.25
        assert trial2.get_ref_logprob(row, labels=labels_b) is None

    with PackedBoundaryCache(tmp_path, binding) as unbound:
        assert unbound.get_ref_logprob(row, labels=labels_a) is None

    altered_ctx = {**suffix_ctx, "quant_mode": "gsq_rco"}
    with PackedBoundaryCache(tmp_path, binding, ref_binding=altered_ctx) as trial_rco:
        assert trial_rco.get_ref_logprob(row, labels=labels_a) is None

