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
