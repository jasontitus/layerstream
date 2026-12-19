"""Zero-disruption hot-rollout controller, Canary Shadow KLD gate, and circuit breaker for ANE offload."""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


def compute_aligned_topk_kld(lp_ref: np.ndarray, lp_ane_at_ref_ids: np.ndarray) -> tuple[float, float]:
    """Compute `(mean_kld, max_kld)` in nats over `(K+1)` buckets aligned strictly on `idx_ref` token IDs.

    Invariant to `mx.argpartition` unsorted permutation and rank-K tie-breaking.
    """
    ref = np.asarray(lp_ref, dtype=np.float64)
    ane = np.asarray(lp_ane_at_ref_ids, dtype=np.float64)
    if ref.shape != ane.shape or ref.ndim != 2:
        raise ValueError(f"Mismatched Top-K logprob shapes: {ref.shape} vs {ane.shape}")
    if ref.shape[0] == 0 or ref.shape[1] == 0:
        return 0.0, 0.0
    if not (np.isfinite(ref).all() and np.isfinite(ane).all()):
        return math.inf, math.inf

    p_top = np.exp(ref)
    q_top = np.exp(ane)
    p_tail = np.maximum(1.0 - np.sum(p_top, axis=-1), 1e-7)
    q_tail = np.maximum(1.0 - np.minimum(np.sum(q_top, axis=-1), 1e-7), 1e-7)
    kl_top = np.sum(p_top * (ref - ane), axis=-1)
    kl_rows = np.maximum(kl_top + p_tail * (np.log(p_tail) - np.log(q_tail)), 0.0)
    return float(np.mean(kl_rows)), float(np.max(kl_rows))


def _reject_nonfinite_json(val: str) -> Any:
    raise ValueError(f"Non-finite JSON constant {val!r} is not allowed in ane_rollout.json")


def _finite_float(val: Any, name: str, *, floor: float) -> float:
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"Non-finite float for {name}: {val!r}")
    return max(floor, f)


@dataclass(frozen=True)
class ANERolloutPolicy:
    enabled: bool = False
    force_enable: bool = False
    mode: str = "w8"
    num_workers: int = 2
    min_step: int = 1
    min_free_ram_gb: float = 18.0
    max_compressor_gb: float = 16.0
    canary_evals: int = 2
    max_canary_mean_kld: float = 0.008
    max_canary_max_kld: float = 0.035
    max_canary_nll_abs_err: float = 0.06
    reset_epoch: int = 0


class ANERolloutController:
    """Step-sampled hot-reloadable rollout controller with Canary Shadow KLD gate & separate status telemetry."""

    def __init__(
        self,
        *,
        env_var: str = "EXL3_ANE_ASYNC_TEACHER",
        rollout_file: str | Path | None = None,
        status_file: str | Path | None = None,
    ):
        self.env_var = env_var
        env_rf = os.environ.get("EXL3_ANE_ROLLOUT_FILE", "").strip()
        self.rollout_path: Path | None = (
            Path(rollout_file).expanduser().resolve()
            if rollout_file
            else (Path(env_rf).expanduser().resolve() if env_rf else None)
        )
        if status_file:
            self.status_path: Path | None = Path(status_file).expanduser().resolve()
        elif self.rollout_path is not None:
            self.status_path = self.rollout_path.with_name("ane_status.json")
        else:
            self.status_path = None

        self._policy = self._default_policy_from_env()
        self._last_mtime_ns: int | None = None
        self._last_sampled_step: int | None = None

        self.tripped = False
        self.trip_reason: str | None = None
        self._tripped_epoch = 0

        self.completed_canary_evals = 0
        self.active_evals = 0
        self.max_mean_kld_seen = 0.0
        self.max_nll_err_seen = 0.0

    def _default_policy_from_env(self) -> ANERolloutPolicy:
        raw = os.environ.get(self.env_var, "0").strip().lower()
        en = raw in ("1", "true", "yes", "on", "force")
        force = raw == "force"
        mode = os.environ.get("EXL3_ANE_MODE", "w8").strip().lower()
        if mode not in ("w8", "fp16"):
            mode = "w8"
        return ANERolloutPolicy(enabled=en, force_enable=force, mode=mode)

    @property
    def policy(self) -> ANERolloutPolicy:
        return self._policy

    @property
    def state(self) -> str:
        if self.tripped:
            return "tripped"
        if not self._policy.enabled:
            return "disabled"
        if self.completed_canary_evals < self._policy.canary_evals:
            return "canary"
        return "active"

    def reset_canary(self) -> None:
        self.completed_canary_evals = 0

    def sample_step(self, step: int) -> ANERolloutPolicy:
        """Sample rollout configuration at most once per optimizer step (prevents mid-step policy flips)."""
        if self._last_sampled_step == int(step):
            return self._policy
        self._last_sampled_step = int(step)
        prev_state = self.state
        prev_policy = self._policy
        prev_mode = prev_policy.mode

        base = self._default_policy_from_env()
        if self.rollout_path is not None:
            try:
                st = self.rollout_path.stat()
                if self._last_mtime_ns != st.st_mtime_ns:
                    raw = json.loads(
                        self.rollout_path.read_text(encoding="utf-8"),
                        parse_constant=_reject_nonfinite_json,
                    )
                    if not isinstance(raw, dict):
                        raise ValueError("ane_rollout.json root must be an object")
                    mode = str(raw.get("mode", base.mode)).strip().lower()
                    if mode not in ("w8", "fp16"):
                        raise ValueError(f"Unsupported mode {mode!r}")
                    pol = ANERolloutPolicy(
                        enabled=bool(raw.get("enabled", base.enabled)),
                        force_enable=bool(raw.get("force_enable", base.force_enable)),
                        mode=mode,
                        num_workers=max(1, min(8, int(raw.get("num_workers", base.num_workers)))),
                        min_step=max(0, int(raw.get("min_step", base.min_step))),
                        min_free_ram_gb=_finite_float(
                            raw.get("min_free_ram_gb", base.min_free_ram_gb), "min_free_ram_gb", floor=2.0
                        ),
                        max_compressor_gb=_finite_float(
                            raw.get("max_compressor_gb", base.max_compressor_gb), "max_compressor_gb", floor=1.0
                        ),
                        canary_evals=max(0, int(raw.get("canary_evals", base.canary_evals))),
                        max_canary_mean_kld=_finite_float(
                            raw.get("max_canary_mean_kld", base.max_canary_mean_kld), "max_canary_mean_kld", floor=1e-5
                        ),
                        max_canary_max_kld=_finite_float(
                            raw.get("max_canary_max_kld", base.max_canary_max_kld), "max_canary_max_kld", floor=1e-5
                        ),
                        max_canary_nll_abs_err=_finite_float(
                            raw.get("max_canary_nll_abs_err", base.max_canary_nll_abs_err),
                            "max_canary_nll_abs_err",
                            floor=1e-5,
                        ),
                        reset_epoch=int(raw.get("reset_epoch", 0)),
                    )
                    self._last_mtime_ns = st.st_mtime_ns
                    if self.tripped and pol.reset_epoch > self._tripped_epoch:
                        self.tripped = False
                        self.trip_reason = None
                        self.completed_canary_evals = 0
                    if pol.mode != prev_mode:
                        # Re-run Canary verification whenever quantization mode changes (fixes H6.4)
                        self.completed_canary_evals = 0
                    self._policy = pol
            except FileNotFoundError:
                self._last_mtime_ns = None
                self._policy = base
            except (OSError, ValueError, TypeError) as exc:
                self._policy = ANERolloutPolicy(enabled=False)
                self._write_status(extra={"parse_warning": str(exc), "step": int(step)})
                return self._policy
        else:
            if base.mode != prev_mode:
                self.completed_canary_evals = 0
            self._policy = base

        if self.state != prev_state or self._policy != prev_policy:
            self._write_status(extra={"step": int(step)})
        return self._policy

    def record_canary(
        self,
        *,
        step: int,
        mean_kld: float,
        max_kld: float,
        max_nll_err: float = 0.0,
        max_extra_err: float = 0.0,
        hw_tiles: int = 0,
        amx_tiles: int = 0,
        count_toward_promotion: bool = True,
    ) -> bool:
        """Validate one Canary Shadow evaluation. Trips circuit breaker and returns False on threshold breach."""
        p = self._policy
        if not (
            math.isfinite(mean_kld)
            and math.isfinite(max_kld)
            and math.isfinite(max_nll_err)
            and math.isfinite(max_extra_err)
        ):
            self.trip(f"non-finite canary metric at step {step}")
            return False

        self.max_mean_kld_seen = max(self.max_mean_kld_seen, float(mean_kld))
        self.max_nll_err_seen = max(self.max_nll_err_seen, float(max_nll_err), float(max_extra_err))

        if mean_kld > p.max_canary_mean_kld:
            self.trip(f"canary mean_kld {mean_kld:.6f} > {p.max_canary_mean_kld:.6f} at step {step}")
            return False
        if max_kld > p.max_canary_max_kld:
            self.trip(f"canary max_kld {max_kld:.6f} > {p.max_canary_max_kld:.6f} at step {step}")
            return False
        if max_nll_err > p.max_canary_nll_abs_err or max_extra_err > p.max_canary_nll_abs_err:
            err_v = max(max_nll_err, max_extra_err)
            self.trip(f"canary nll/extra abs err {err_v:.6f} > {p.max_canary_nll_abs_err:.6f} at step {step}")
            return False

        if count_toward_promotion:
            self.completed_canary_evals += 1
        self._write_status(
            extra={
                "step": int(step),
                "last_mean_kld": round(float(mean_kld), 6),
                "last_max_kld": round(float(max_kld), 6),
                "last_nll_err": round(float(max(max_nll_err, max_extra_err)), 6),
                "hw_tiles": int(hw_tiles),
                "amx_tiles": int(amx_tiles),
            }
        )
        return True

    def record_active(self, *, step: int, hw_tiles: int = 0, amx_tiles: int = 0) -> None:
        self.active_evals += 1
        self._write_status(extra={"step": int(step), "hw_tiles": int(hw_tiles), "amx_tiles": int(amx_tiles)})

    def trip(self, reason: str) -> None:
        self.tripped = True
        self.trip_reason = str(reason)
        self._tripped_epoch = self._policy.reset_epoch
        self._write_status()

    def _write_status(self, extra: dict[str, Any] | None = None) -> None:
        if self.status_path is None:
            return
        payload: dict[str, Any] = {
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "pid": os.getpid(),
            "state": self.state,
            "enabled": self._policy.enabled,
            "mode": self._policy.mode,
            "canary_evals": self.completed_canary_evals,
            "canary_target": self._policy.canary_evals,
            "active_evals": self.active_evals,
            "max_mean_kld_seen": round(self.max_mean_kld_seen, 6),
            "max_nll_err_seen": round(self.max_nll_err_seen, 6),
            "tripped": self.tripped,
            "trip_reason": self.trip_reason,
        }
        if extra:
            payload.update(extra)
        tmp = self.status_path.with_suffix(f".tmp.{os.getpid()}")
        try:
            self.status_path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp, self.status_path)
        except OSError:
            pass
        finally:
            tmp.unlink(missing_ok=True)
