"""Abstract streaming execution backend contract for Apple Silicon (MLX) and Linux/CUDA (PyTorch)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable

from ..config import RunConfig
from ..data import TokenizedExample
from ..quant_cache import PackedBoundaryCache


class StreamingBackend(ABC):
    """Common layer-streaming pre-cache, suffix training, evaluation, and adapter export interface."""

    name: str = "base"

    @abstractmethod
    def precache_prefix(
        self,
        examples: list[TokenizedExample],
        cache: PackedBoundaryCache,
        boundary_layer: int,
        *,
        purge_during_stream: bool = False,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Stream frozen prefix layers `0 .. boundary_layer-1` one layer at a time and populate `cache`."""

    @abstractmethod
    def setup_suffix(
        self,
        boundary_layer: int,
        config: RunConfig,
    ) -> dict[str, Any]:
        """Materialize only suffix layers `boundary_layer .. N-1` + `norm` + `lm_head` and attach adapters."""

    @abstractmethod
    def cache_reference_logprobs(
        self,
        examples: list[TokenizedExample],
        cache: PackedBoundaryCache,
        *,
        chunk_tokens: int = 256,
    ) -> int:
        """Pre-compute base reference sequence logprobs once on cached boundary states (for DPO)."""

    @abstractmethod
    def train_step(
        self,
        batch: list[TokenizedExample],
        cache: PackedBoundaryCache,
        *,
        step: int,
        total_steps: int,
        config: RunConfig,
    ) -> dict[str, Any]:
        """Execute one optimizer update (with gradient accumulation) on pre-cached boundary states."""

    @abstractmethod
    def evaluate_nll(
        self,
        examples: list[TokenizedExample],
        cache: PackedBoundaryCache,
        *,
        chunk_tokens: int = 256,
        adapter_enabled: bool = True,
        track_questions: bool = False,
        loop_depth: int | None = None,
    ) -> dict[str, Any]:
        """Compute exact token-weighted NLL and perplexity over held-out cached boundary states."""

    def evaluate_multi_depth_nll(
        self,
        examples: list[TokenizedExample],
        cache: PackedBoundaryCache,
        depths: list[int],
        *,
        chunk_tokens: int = 256,
        cached_stock_t1: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Share the pass chain `p = 0..max(depths)-1` across depths (`final_states_multi` + `stock_t1_cache`)."""
        by_depth: dict[str, Any] = {}
        for d in sorted(set(int(x) for x in depths)):
            if d == 1 and cached_stock_t1 is not None:
                by_depth["1"] = cached_stock_t1
            else:
                by_depth[str(d)] = self.evaluate_nll(
                    examples, cache, chunk_tokens=chunk_tokens, adapter_enabled=(d > 1), loop_depth=d
                )
        return {"by_depth": by_depth, "anchor_only_t2": None}

    def warmstart_weights(self, donor_path: str | Path) -> dict[str, Any]:
        """Load matching tensors from a donor checkpoint, logging copied vs skipped tensors loudly."""
        return {"copied": 0, "skipped_missing": 0, "skipped_shape_mismatch": []}

    def eigen_swa_ready(self) -> bool:
        """Return True when trailing Eigen-SWA statistics are populated for readout."""
        return False

    def snapshot_trainable_weights(self) -> dict[str, Any]:
        """Capture an in-memory copy of current trainable parameters before readout transforms."""
        return {}

    def restore_trainable_weights(self, snapshot: dict[str, Any]) -> None:
        """Restore trainable parameters from a snapshot captured by `snapshot_trainable_weights`."""

    def apply_eigen_swa(self) -> dict[str, Any]:
        """Apply zero-FLOP Curvature-Conditioned Eigen-SWA in-place and return telemetry."""
        return {"applied": False}

    @abstractmethod
    def generate_text(
        self,
        prompt_ids: list[int],
        *,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        adapter_enabled: bool = True,
    ) -> list[int]:
        """Stream-capable greedy/sampled generation for base-vs-adapter side-by-side comparison."""

    @abstractmethod
    def save_checkpoint(self, ckpt_dir: Path, metadata: dict[str, Any]) -> None:
        """Atomically persist trainable adapter/loop/suffix weights and optimizer state."""

    @abstractmethod
    def load_checkpoint(self, ckpt_dir: Path) -> dict[str, Any]:
        """Restore trainable weights and optimizer state for exact continuation."""

    @abstractmethod
    def export_adapters(self, export_dir: Path, config: RunConfig) -> dict[str, Any]:
        """Export standard HuggingFace PEFT (`adapter_model.safetensors`), MLX-LM, and Sushi formats."""

    @abstractmethod
    def active_memory_gb(self) -> float:
        """Return currently allocated accelerator / process memory in GiB."""
