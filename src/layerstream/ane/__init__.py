"""Apple Neural Engine (ANE) parallel offload runtime, zero-leak IPC workers, and hot-rollout controls."""

from __future__ import annotations

from .bridge import (
    ANE_BACKEND_AMX,
    ANE_BACKEND_HW,
    ANE_MODE_FP16,
    ANE_MODE_W8,
    ANEDeviceInfo,
    ANELinearTile,
    ane_device_info,
    compile_ane_bridge,
)
from .rollout import ANERolloutController, ANERolloutPolicy, compute_aligned_topk_kld
from .runtime import ANEHeadGradOutput, ANETeacherOutput, ANEVocabHeadPool

__all__ = [
    "ANE_BACKEND_AMX",
    "ANE_BACKEND_HW",
    "ANE_MODE_FP16",
    "ANE_MODE_W8",
    "ANEDeviceInfo",
    "ANEHeadGradOutput",
    "ANELinearTile",
    "ANERolloutController",
    "ANERolloutPolicy",
    "ANETeacherOutput",
    "ANEVocabHeadPool",
    "ane_device_info",
    "compile_ane_bridge",
    "compute_aligned_topk_kld",
]
