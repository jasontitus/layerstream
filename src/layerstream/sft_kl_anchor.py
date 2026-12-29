"""Cached Frozen-Stock Top-K+Tail Logit KL Anchor & Analytic Chunked CE+KL Head for SFT.

Implements zero-extra-teacher-pass Top-K+Tail KL regularization (`KL(p_stock || p_student)`)
for standard `sft` across both `Mistral5StreamingBackend` (`V = 262,144`, eager layerwise SFT +
Fixed-Share Span Loss) and `MLXStreamingBackend` (`Qwen4-35B-A3B` `V = 248,320` `STQLinear`,
`mlx_affine4`, and dense heads) while preserving 100% backward compatibility when
`config.sft_kl_weight == 0.0`.

Key fail-closed guarantees:
1. **Supervised-Mask-Bound Sidecar Keys (`Trap B`)**:
   Keys every binary sidecar record by `(cache_key, sha256(sup_idx_i32)[:16], eff_topk)` and
   verifies `(magic=b"LSKL0001", n_sup, eff_topk, vocab_size, sup_mask_sha16)` + index/logprob
   bounds on load so 1-turn vs 2-turn `supervise=False` masks sharing `input_ids` never collide.
2. **Dual-Root Read/Write Store (`Trap C`)**:
   Reads from `<cache_dir>/kl_topk_v1/<ctx_sha16>/` then `<run_out_dir>/kl_topk_v1/<ctx_sha16>/`,
   and writes atomically to `<cache_dir>` when writable (so multi-trial runs reuse Stock top-K
   in `0.0s`) or `<run_out_dir>` under read-only `--require-cache` / `LOCK_SH` replicas.
   `ctx_sha16` hashes sampled bytes (`head + mid + tail + size`) of suffix & head shards so
   re-folded or updated packs invalidate stale teacher records automatically.
3. **Span-Share-Matched Analytic Forward + Backward (`< 1e-5` Autograd Parity, `sum_j g_j == 0`)**:
   Sets `w_kl_t = sft_kl_weight * w_ce_t` so `--span-shares` (`think,[/THINK],code`) and
   `per_doc_ce` (`mean` | `sqrt`) maintain identical local KL-to-CE regularization across spans,
   and computes exact shift-invariant gradients across all teacher/student `1e-6` tail-clamp
   regimes without retaining multi-chunk `[N_sup, V]` logits on MLX's autograd tape.
"""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import tempfile
from typing import Any

import numpy as np

from .data import IGNORE_INDEX

_KL_MAGIC = b"LSKL0001"
_KL_HDR_STRUCT = struct.Struct("<8sIIII8s")  # 32 bytes
KL_TAIL_EPS = 1e-6


def detect_hf_think_end_id(model_dir: Path) -> int | None:
    """Detect single-token `</think>` or `[/THINK]` ID from HuggingFace tokenizer metadata in <2 ms."""
    tc_p = model_dir / "tokenizer_config.json"
    if tc_p.is_file():
        try:
            tc = json.loads(tc_p.read_text(encoding="utf-8", errors="ignore"))
            dec = tc.get("added_tokens_decoder") or {}
            if isinstance(dec, dict):
                for id_str, info in dec.items():
                    tok_s = info.get("content") if isinstance(info, dict) else None
                    if tok_s in ("</think>", "[/THINK]") and str(id_str).isdigit():
                        return int(id_str)
        except Exception:
            pass
    for rel in ("tokenizer.json", "tokenizer-compat/tokenizer.json"):
        tp = model_dir / rel
        if tp.is_file():
            try:
                tj = json.loads(tp.read_text(encoding="utf-8", errors="ignore"))
                for item in (tj.get("added_tokens") or []):
                    if isinstance(item, dict) and item.get("content") in ("</think>", "[/THINK]"):
                        tid = item.get("id")
                        if isinstance(tid, int) and tid >= 0:
                            return tid
            except Exception:
                pass
    return None


def effective_kl_topk(requested_topk: int, vocab_size: int) -> int:
    """Clamp `topk` into `[1, vocab_size - 1]` so at least 1 tail token exists for any `V >= 2`."""
    v = int(vocab_size)
    if v < 2:
        raise ValueError(f"vocab_size must be >= 2 for Top-K+Tail KL anchor, got {v}")
    k = int(requested_topk)
    if k < 1:
        raise ValueError(f"sft_kl_topk must be >= 1, got {k}")
    return min(k, v - 1)


def supervised_shift_positions_and_targets(labels: Any) -> tuple[np.ndarray, np.ndarray]:
    """Extract causal-shifted supervised positions `sup_idx` (`int32`) and targets `y_sup` (`int32`)."""
    lbl = np.asarray(labels, dtype=np.int64).reshape(-1)
    if lbl.size <= 1:
        empty = np.empty((0,), dtype=np.int32)
        return empty, empty
    shift_y = lbl[1:]
    sup_idx = np.ascontiguousarray(np.flatnonzero(shift_y != IGNORE_INDEX), dtype=np.int32)
    y_sup = np.ascontiguousarray(shift_y[sup_idx], dtype=np.int32)
    return sup_idx, y_sup


def compute_sup_mask_sha16(sup_idx: np.ndarray) -> str:
    arr = np.ascontiguousarray(sup_idx, dtype="<i4").reshape(-1)
    return hashlib.sha256(arr.tobytes()).hexdigest()[:16]


def make_kl_record_key(cache_key: str, sup_idx: np.ndarray, requested_topk: int) -> str:
    mask_sha16 = compute_sup_mask_sha16(sup_idx)
    return f"{cache_key}_{mask_sha16}_k{int(requested_topk)}"


def fast_file_sample_sha256(path: Path, sample_bytes: int = 65536) -> str:
    """Fast content fingerprint (`size + head 64 KiB + mid 64 KiB + tail 64 KiB`) immune to mtime touch."""
    st = path.stat()
    size = int(st.st_size)
    h = hashlib.sha256()
    h.update(struct.pack("<Q", size))
    with path.open("rb") as f:
        if size <= sample_bytes * 3:
            h.update(f.read())
        else:
            h.update(f.read(sample_bytes))
            f.seek(size // 2 - sample_bytes // 2)
            h.update(f.read(sample_bytes))
            f.seek(max(0, size - sample_bytes))
            h.update(f.read(sample_bytes))
    return h.hexdigest()[:24]


def compute_sft_kl_context_sha16(
    *,
    cache_binding: dict[str, Any] | str,
    backend_name: str,
    boundary_layer: int,
    quant_mode: str,
    rco_target_bpw: float,
    requested_topk: int,
    model_dir: Path,
    shard_filenames: list[str] | set[str],
) -> str:
    """Cryptographic context digest over frozen suffix + head weights and Top-K settings."""
    shard_sigs: dict[str, str] = {}
    for sname in sorted(set(shard_filenames)):
        sp = model_dir / sname
        if sp.is_file():
            shard_sigs[sname] = fast_file_sample_sha256(sp)
    payload = {
        "schema": "sft_kl_topk_v1",
        "binding": cache_binding,
        "backend": str(backend_name),
        "boundary_layer": int(boundary_layer),
        "quant_mode": str(quant_mode),
        "rco_target_bpw": round(float(rco_target_bpw), 4),
        "requested_topk": int(requested_topk),
        "shards": shard_sigs,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


class SFTKLTopKStore:
    """Dual-root binary sidecar store + bounded RAM LRU for detached Stock `(top_idx, top_logp)`."""

    def __init__(
        self,
        *,
        cache_dir: Path | None,
        run_out_dir: Path,
        context_sha16: str,
        requested_topk: int,
        cache_writable: bool = True,
        ram_lru_entries: int = 64,
    ):
        self.requested_topk = int(requested_topk)
        self.context_sha16 = str(context_sha16)
        self.shared_root = (
            (Path(cache_dir) / "kl_topk_v1" / self.context_sha16) if cache_dir is not None else None
        )
        self.local_root = Path(run_out_dir) / "kl_topk_v1" / self.context_sha16
        self.write_root = (
            self.shared_root
            if (self.shared_root is not None and bool(cache_writable))
            else self.local_root
        )
        self._read_roots: list[Path] = []
        if self.shared_root is not None:
            self._read_roots.append(self.shared_root)
        if self.local_root not in self._read_roots:
            self._read_roots.append(self.local_root)
        self._ram_lru_cap = max(4, int(ram_lru_entries))
        self._ram_lru: OrderedDict[str, tuple[np.ndarray, np.ndarray]] = OrderedDict()

    def _candidate_paths(self, rec_key: str) -> list[Path]:
        fname = f"{rec_key}.bin"
        return [root / fname for root in self._read_roots]

    def has(self, cache_key: str, sup_idx: np.ndarray, *, vocab_size: int | None = None) -> bool:
        if len(sup_idx) == 0:
            return True
        rec_key = make_kl_record_key(cache_key, sup_idx, self.requested_topk)
        if rec_key in self._ram_lru:
            return True
        for p in self._candidate_paths(rec_key):
            if p.is_file():
                try:
                    self._read_and_validate(p, sup_idx=sup_idx, vocab_size=vocab_size)
                    return True
                except Exception:
                    continue
        return False

    def get(
        self,
        cache_key: str,
        sup_idx: np.ndarray,
        *,
        vocab_size: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        n_sup = int(len(sup_idx))
        if n_sup == 0:
            return np.empty((0, 0), dtype=np.int32), np.empty((0, 0), dtype=np.float32)
        rec_key = make_kl_record_key(cache_key, sup_idx, self.requested_topk)
        cached = self._ram_lru.get(rec_key)
        if cached is not None:
            self._ram_lru.move_to_end(rec_key)
            top_idx, top_logp = cached
            if top_idx.shape[0] != n_sup:
                raise ValueError(f"RAM KL sidecar row mismatch for {rec_key}: {top_idx.shape[0]} != {n_sup}")
            if vocab_size is not None and (int(top_idx.min()) < 0 or int(top_idx.max()) >= int(vocab_size)):
                raise ValueError(f"RAM KL sidecar index out of vocab bounds [0, {vocab_size}) for {rec_key}")
            return top_idx, top_logp

        last_err: Exception | None = None
        for p in self._candidate_paths(rec_key):
            if not p.is_file():
                continue
            try:
                top_idx, top_logp = self._read_and_validate(p, sup_idx=sup_idx, vocab_size=vocab_size)
                self._insert_lru(rec_key, top_idx, top_logp)
                return top_idx, top_logp
            except Exception as exc:
                last_err = exc
                continue
        if last_err is not None:
            raise ValueError(f"Corrupt SFT KL sidecar for {rec_key}: {last_err}") from last_err
        raise KeyError(f"Missing pre-cached SFT KL Top-K sidecar record {rec_key!r}")

    def put(
        self,
        cache_key: str,
        sup_idx: np.ndarray,
        top_idx: np.ndarray,
        top_logp: np.ndarray,
        *,
        vocab_size: int,
    ) -> Path:
        sup_i32 = np.ascontiguousarray(sup_idx, dtype="<i4").reshape(-1)
        n_sup = int(len(sup_i32))
        eff_k = effective_kl_topk(self.requested_topk, vocab_size)
        idx_arr = np.ascontiguousarray(top_idx, dtype="<i4")
        lp_arr = np.ascontiguousarray(top_logp, dtype="<f4")
        if idx_arr.shape != (n_sup, eff_k) or lp_arr.shape != (n_sup, eff_k):
            raise ValueError(
                f"Expected KL sidecar shapes ({n_sup}, {eff_k}), got idx={idx_arr.shape}, logp={lp_arr.shape}"
            )
        if n_sup > 0:
            if int(idx_arr.min()) < 0 or int(idx_arr.max()) >= int(vocab_size):
                raise ValueError(f"Teacher top_idx outside [0, {vocab_size})")
            if eff_k > 1 and not bool((np.diff(np.sort(idx_arr, axis=-1), axis=-1) > 0).all()):
                raise ValueError("Teacher top_idx contains duplicate vocabulary indices within a row")
            if not np.isfinite(lp_arr).all() or float(lp_arr.max()) > 1e-3:
                raise ValueError("Teacher top_logp contains non-finite or positive (>0) log-probabilities")

        rec_key = make_kl_record_key(cache_key, sup_i32, self.requested_topk)
        mask_sha16_bytes = bytes.fromhex(compute_sup_mask_sha16(sup_i32))
        hdr = _KL_HDR_STRUCT.pack(_KL_MAGIC, n_sup, eff_k, int(vocab_size), 0, mask_sha16_bytes)

        target_root = self.write_root
        try:
            target_root.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(dir=str(target_root), prefix=f".{rec_key}.", suffix=".tmp")
        except PermissionError:
            target_root = self.local_root
            target_root.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(dir=str(target_root), prefix=f".{rec_key}.", suffix=".tmp")

        dst = target_root / f"{rec_key}.bin"
        try:
            with os.fdopen(fd, "wb") as wf:
                wf.write(hdr)
                wf.write(idx_arr.tobytes())
                wf.write(lp_arr.tobytes())
            os.replace(tmp_name, dst)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

        self._insert_lru(rec_key, idx_arr, lp_arr)
        return dst

    def _insert_lru(self, rec_key: str, top_idx: np.ndarray, top_logp: np.ndarray) -> None:
        self._ram_lru[rec_key] = (top_idx, top_logp)
        self._ram_lru.move_to_end(rec_key)
        while len(self._ram_lru) > self._ram_lru_cap:
            self._ram_lru.popitem(last=False)

    def _read_and_validate(
        self,
        path: Path,
        *,
        sup_idx: np.ndarray,
        vocab_size: int | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        raw = path.read_bytes()
        if len(raw) < _KL_HDR_STRUCT.size:
            raise ValueError(f"Truncated KL sidecar header ({len(raw)} B) at {path}")
        magic, n_sup_hdr, eff_k_hdr, vocab_hdr, _res, mask_bytes = _KL_HDR_STRUCT.unpack_from(raw, 0)
        if magic != _KL_MAGIC:
            raise ValueError(f"Bad KL sidecar magic {magic!r} at {path}")
        sup_i32 = np.ascontiguousarray(sup_idx, dtype="<i4").reshape(-1)
        exp_mask_bytes = bytes.fromhex(compute_sup_mask_sha16(sup_i32))
        if mask_bytes != exp_mask_bytes:
            raise ValueError("Supervised mask SHA-256 mismatch in KL sidecar")
        if int(n_sup_hdr) != len(sup_i32):
            raise ValueError(f"n_sup mismatch in KL sidecar: {n_sup_hdr} != {len(sup_i32)}")
        if vocab_size is not None and int(vocab_hdr) != int(vocab_size):
            raise ValueError(f"vocab_size mismatch in KL sidecar: {vocab_hdr} != {vocab_size}")
        exp_k = effective_kl_topk(self.requested_topk, int(vocab_hdr))
        if int(eff_k_hdr) != exp_k:
            raise ValueError(f"eff_topk mismatch in KL sidecar: {eff_k_hdr} != {exp_k}")
        idx_nbytes = int(n_sup_hdr) * int(eff_k_hdr) * 4
        exp_total = _KL_HDR_STRUCT.size + 2 * idx_nbytes
        if len(raw) != exp_total:
            raise ValueError(f"KL sidecar byte length {len(raw)} != expected {exp_total}")

        off1 = _KL_HDR_STRUCT.size
        off2 = off1 + idx_nbytes
        top_idx = np.frombuffer(raw, dtype="<i4", count=int(n_sup_hdr) * int(eff_k_hdr), offset=off1).reshape(
            int(n_sup_hdr), int(eff_k_hdr)
        ).copy()
        top_logp = np.frombuffer(raw, dtype="<f4", count=int(n_sup_hdr) * int(eff_k_hdr), offset=off2).reshape(
            int(n_sup_hdr), int(eff_k_hdr)
        ).copy()
        if int(n_sup_hdr) > 0:
            if int(top_idx.min()) < 0 or int(top_idx.max()) >= int(vocab_hdr):
                raise ValueError(f"KL sidecar top_idx out of range [0, {vocab_hdr})")
            if int(eff_k_hdr) > 1 and not bool((np.diff(np.sort(top_idx, axis=-1), axis=-1) > 0).all()):
                raise ValueError("KL sidecar top_idx contains duplicate vocabulary indices within a row")
            if not np.isfinite(top_logp).all() or float(top_logp.max()) > 1e-3:
                raise ValueError("KL sidecar top_logp non-finite or > 0")
        return top_idx, top_logp


def extract_teacher_topk_mlx(
    shift_h: Any,
    sup_idx: np.ndarray,
    head_fn: Any,
    *,
    requested_topk: int = 64,
    chunk_tokens: int = 256,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Extract detached Stock `(top_idx_i32 [N_sup, K], top_logp_f32 [N_sup, K], vocab_size)` in bounded chunks."""
    import mlx.core as mx

    sup_i32 = np.ascontiguousarray(sup_idx, dtype=np.int32).reshape(-1)
    n_sup = int(len(sup_i32))
    if shift_h.ndim != 2:
        raise ValueError(f"shift_h must be 2D [S-1, D], got {shift_h.shape}")
    if n_sup == 0:
        probe_logits = head_fn(shift_h[:1])
        mx.eval(probe_logits)
        v_sz = int(probe_logits.shape[-1])
        eff_k0 = effective_kl_topk(requested_topk, v_sz)
        return np.empty((0, eff_k0), dtype=np.int32), np.empty((0, eff_k0), dtype=np.float32), v_sz

    h_sup = mx.stop_gradient(mx.take(shift_h, mx.array(sup_i32), axis=0))
    if type(head_fn).__name__ == "STQLinear":
        h_sup = h_sup.astype(mx.float32)
    mx.eval(h_sup)

    step = max(16, int(chunk_tokens))
    idx_chunks: list[np.ndarray] = []
    lp_chunks: list[np.ndarray] = []
    vocab_size: int | None = None
    eff_k: int | None = None

    for c0 in range(0, n_sup, step):
        c1 = min(n_sup, c0 + step)
        logits_c = head_fn(h_sup[c0:c1]).astype(mx.float32)
        if vocab_size is None:
            vocab_size = int(logits_c.shape[-1])
            eff_k = effective_kl_topk(requested_topk, vocab_size)
        assert eff_k is not None
        lse_c = mx.logsumexp(logits_c, axis=-1, keepdims=True)
        idx_c = mx.argpartition(-logits_c, kth=eff_k - 1, axis=-1)[:, :eff_k].astype(mx.int32)
        tlp_c = (mx.take_along_axis(logits_c, idx_c, axis=-1) - lse_c).astype(mx.float32)
        mx.eval(idx_c, tlp_c)
        idx_chunks.append(np.asarray(idx_c, dtype=np.int32))
        lp_chunks.append(np.asarray(tlp_c, dtype=np.float32))
        del logits_c, lse_c, idx_c, tlp_c

    assert vocab_size is not None
    top_idx_all = idx_chunks[0] if len(idx_chunks) == 1 else np.concatenate(idx_chunks, axis=0)
    top_lp_all = lp_chunks[0] if len(lp_chunks) == 1 else np.concatenate(lp_chunks, axis=0)
    return top_idx_all, top_lp_all, vocab_size


def mlx_weighted_ce_plus_topk_kl_chunk(
    logits: Any,
    y_c: Any,
    w_ce_c: Any,
    top_idx_c: Any,
    top_logp_c: Any,
    *,
    sft_kl_weight: float,
    eps: float = KL_TAIL_EPS,
) -> Any:
    """Autograd-compatible weighted CE + Top-K+Tail KL scalar sum on a `[C, V]` chunk (for non-ckpt fallback & parity tests)."""
    import mlx.core as mx

    logits_f32 = logits.astype(mx.float32)
    lse = mx.logsumexp(logits_f32, axis=-1, keepdims=True)  # [C, 1]
    target_logits = mx.take_along_axis(logits_f32, y_c.reshape(-1, 1), axis=-1).reshape(-1)
    ce_vec = lse.reshape(-1) - target_logits  # [C]

    tlp = top_logp_c.astype(mx.float32)
    p_t = mx.exp(tlp)  # [C, K]
    p_t_top = mx.sum(p_t, axis=-1)  # [C]
    p_t_tail = mx.maximum(1.0 - p_t_top, eps)  # [C]

    s_lp = mx.take_along_axis(logits_f32, top_idx_c, axis=-1) - lse  # [C, K]
    q_s = mx.exp(s_lp)
    s_top = mx.sum(q_s, axis=-1)  # [C]
    q_tail = mx.maximum(1.0 - s_top, eps)  # [C]

    kl_top = mx.sum(p_t * (tlp - s_lp), axis=-1)
    kl_tail = p_t_tail * (mx.log(p_t_tail) - mx.log(q_tail))
    kl_vec = kl_top + kl_tail

    w_ce = w_ce_c.astype(mx.float32).reshape(-1)
    w_kl = w_ce * float(sft_kl_weight)
    return mx.sum(w_ce * ce_vec + w_kl * kl_vec)


def analytic_ce_plus_topk_kl_fwd_bwd_chunk_mlx(
    logits: Any,
    y_c: Any,
    w_ce_c: Any,
    top_idx_c: Any,
    top_logp_c: Any,
    *,
    sft_kl_weight: float,
    out_dtype: Any | None = None,
    eps: float = KL_TAIL_EPS,
) -> tuple[Any, Any, Any]:
    """Exact analytic `(ce_weighted_sum, kl_weighted_sum, dlogits)` on a `[C, V]` chunk.

    Satisfies exact shift-invariance (`sum_j dlogits[t, j] == 0`) across ALL teacher/student
    `eps = 1e-6` tail-clamp regimes and matches MLX autograd of `mlx_weighted_ce_plus_topk_kl_chunk`
    to `< 1e-5` max abs diff without building any autograd graph over `[C, V]`.
    """
    import mlx.core as mx

    logits_f32 = logits.astype(mx.float32)
    c_rows = int(logits_f32.shape[0])
    target_dt = logits.dtype if out_dtype is None else out_dtype

    lse = mx.logsumexp(logits_f32, axis=-1, keepdims=True)  # [C, 1]
    q_all = mx.exp(logits_f32 - lse)  # [C, V]

    y_col = y_c.astype(mx.int32).reshape(c_rows, 1)
    z_y = mx.take_along_axis(logits_f32, y_col, axis=-1).reshape(-1)
    ce_vec = lse.reshape(-1) - z_y

    idx_i32 = top_idx_c.astype(mx.int32)
    tlp = top_logp_c.astype(mx.float32)
    p_t = mx.exp(tlp)  # [C, K]
    p_t_top = mx.sum(p_t, axis=-1)  # [C]
    p_t_tail = mx.maximum(1.0 - p_t_top, eps)  # [C]

    s_lp = mx.take_along_axis(logits_f32, idx_i32, axis=-1) - lse  # [C, K]
    q_top = mx.exp(s_lp)  # [C, K]
    s_top = mx.sum(q_top, axis=-1)  # [C]
    q_tail_raw = 1.0 - s_top  # [C]
    q_tail = mx.maximum(q_tail_raw, eps)  # [C]

    kl_top = mx.sum(p_t * (tlp - s_lp), axis=-1)
    kl_tail = p_t_tail * (mx.log(p_t_tail) - mx.log(q_tail))
    kl_vec = kl_top + kl_tail

    w_ce = w_ce_c.astype(mx.float32).reshape(-1)
    w_kl = w_ce * float(sft_kl_weight)

    ce_sum = mx.sum(w_ce * ce_vec)
    kl_sum = mx.sum(w_kl * kl_vec)

    # Zero derivative through `max(q_tail_raw, eps)` whenever student tail clamp is active (`q_tail_raw <= eps`)!
    alpha_tail = mx.where(q_tail_raw > eps, p_t_tail / q_tail, mx.zeros_like(p_t_tail))  # [C]
    c_base = p_t_top - alpha_tail * s_top  # [C]
    w_eff = (w_ce + w_kl * c_base).reshape(c_rows, 1)  # [C, 1]

    dlogits_f32 = w_eff * q_all  # [C, V]
    row_arange = mx.arange(c_rows, dtype=mx.int32)
    dlogits_f32 = dlogits_f32.at[row_arange, y_c.astype(mx.int32).reshape(-1)].add(-w_ce)

    sparse_delta = w_kl.reshape(c_rows, 1) * (alpha_tail.reshape(c_rows, 1) * q_top - p_t)  # [C, K]
    row_grid = mx.broadcast_to(row_arange.reshape(c_rows, 1), idx_i32.shape)
    dlogits_f32 = dlogits_f32.at[row_grid.reshape(-1), idx_i32.reshape(-1)].add(sparse_delta.reshape(-1))

    dlogits_out = dlogits_f32 if target_dt == mx.float32 else dlogits_f32.astype(target_dt)
    return ce_sum, kl_sum, dlogits_out


def chunked_head_ce_kl_loss_and_grad(
    h_sup: Any,
    y_sup: np.ndarray,
    tok_weights: np.ndarray,
    top_idx: np.ndarray,
    top_logp: np.ndarray,
    head_mod: Any,
    *,
    doc_weight: float = 1.0,
    sft_kl_weight: float = 0.1,
    chunk_tokens: int = 256,
    cast_input_bf16: bool = False,
) -> tuple[float, float, float, Any]:
    """Compute detached chunked `(total_loss, ce_loss, kl_loss, grad_h_sup_f32)` with bounded `[C, V]` memory.

    Supports:
    - Frozen 2D dense `head_mod.weight` (`hc @ W.T` / `dlogits @ W`),
    - `STQLinear` (`head_mod(hc)` / `head_mod._project(dlogits, None, True)`), and
    - Arbitrary frozen callables / quantized heads (`mx.vjp(head_mod, [hc], [dlogits])`).
    """
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    if isinstance(head_mod, nn.Module) and tree_flatten(head_mod.trainable_parameters()):
        raise ValueError("chunked_head_ce_kl_loss_and_grad requires a frozen head_mod")

    n_sup = int(h_sup.shape[0])
    if n_sup == 0:
        z = mx.zeros(h_sup.shape, dtype=mx.float32)
        mx.eval(z)
        return 0.0, 0.0, 0.0, z

    from .models.mistral5_ce_fast import _extract_frozen_2d_head_weight, choose_ce_chunk_tokens

    frozen_w = _extract_frozen_2d_head_weight(head_mod)
    is_stq = type(head_mod).__name__ == "STQLinear"
    vocab_guess = int(frozen_w.shape[0]) if frozen_w is not None else None
    eff_chunk = (
        choose_ce_chunk_tokens(chunk_tokens, vocab_size=vocab_guess)
        if frozen_w is not None
        else max(16, int(chunk_tokens))
    )

    h_det = mx.stop_gradient(h_sup)
    if is_stq:
        h_det = h_det.astype(mx.float32)
    elif frozen_w is not None:
        if cast_input_bf16 and h_det.dtype != mx.bfloat16:
            h_det = h_det.astype(mx.bfloat16)
        if h_det.dtype != frozen_w.dtype:
            h_det = h_det.astype(frozen_w.dtype)
    else:
        h_det = h_det.astype(mx.float32)

    y_mx = mx.array(np.ascontiguousarray(y_sup, dtype=np.int32))
    w_ce_mx = mx.array(np.ascontiguousarray(tok_weights, dtype=np.float32) * float(doc_weight))
    t_idx_mx = mx.array(np.ascontiguousarray(top_idx, dtype=np.int32))
    t_lp_mx = mx.array(np.ascontiguousarray(top_logp, dtype=np.float32))
    mx.eval(h_det, y_mx, w_ce_mx, t_idx_mx, t_lp_mx)

    w_t = mx.transpose(frozen_w) if frozen_w is not None else None
    ce_acc = mx.array(0.0, dtype=mx.float32)
    kl_acc = mx.array(0.0, dtype=mx.float32)
    dh_chunks: list[Any] = []

    for c0 in range(0, n_sup, eff_chunk):
        c1 = min(n_sup, c0 + eff_chunk)
        hc = h_det[c0:c1]
        yc = y_mx[c0:c1]
        wc = w_ce_mx[c0:c1]
        ic = t_idx_mx[c0:c1]
        lpc = t_lp_mx[c0:c1]

        if frozen_w is not None:
            assert w_t is not None
            logits_c = hc @ w_t
            ce_c, kl_c, dlogits_c = analytic_ce_plus_topk_kl_fwd_bwd_chunk_mlx(
                logits_c,
                yc,
                wc,
                ic,
                lpc,
                sft_kl_weight=sft_kl_weight,
                out_dtype=frozen_w.dtype,
            )
            dh_c = (dlogits_c @ frozen_w).astype(mx.float32)
        elif is_stq:
            logits_c = head_mod(hc).astype(mx.float32)
            ce_c, kl_c, dlogits_c = analytic_ce_plus_topk_kl_fwd_bwd_chunk_mlx(
                logits_c,
                yc,
                wc,
                ic,
                lpc,
                sft_kl_weight=sft_kl_weight,
                out_dtype=mx.float32,
            )
            dh_c = head_mod._project(dlogits_c, None, True).astype(mx.float32)
        else:
            def _fwd_head(x_in: Any) -> Any:
                x_cast = x_in.astype(mx.bfloat16) if cast_input_bf16 else x_in
                return head_mod(x_cast).astype(mx.float32)

            # Run forward once, compute dlogits_c, then 1 VJP pass wrt `hc`
            logits_c = _fwd_head(hc)
            ce_c, kl_c, dlogits_c = analytic_ce_plus_topk_kl_fwd_bwd_chunk_mlx(
                logits_c,
                yc,
                wc,
                ic,
                lpc,
                sft_kl_weight=sft_kl_weight,
                out_dtype=mx.float32,
            )
            _, (dh_raw,) = mx.vjp(_fwd_head, [hc], [dlogits_c])
            dh_c = dh_raw.astype(mx.float32)

        ce_acc = ce_acc + ce_c
        kl_acc = kl_acc + kl_c
        mx.eval(ce_acc, kl_acc, dh_c)
        del logits_c, dlogits_c, ce_c, kl_c
        dh_chunks.append(dh_c)

    dh_all = dh_chunks[0] if len(dh_chunks) == 1 else mx.concatenate(dh_chunks, axis=0)
    mx.eval(ce_acc, kl_acc, dh_all)
    ce_val = float(ce_acc.item())
    kl_val = float(kl_acc.item())
    return ce_val + kl_val, ce_val, kl_val, dh_all
