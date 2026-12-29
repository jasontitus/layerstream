"""X-Ray Autopilot: Zero-sudo CPU/GPU Flight Recorder, Source Resolver, Safe Workload Harness,
Overnight Optimizer, Transactional One-Click Installer, and Morning PR Report Dashboard for
Apple Silicon macOS (`cpu-xray` + `metal-xray` GPU/ANE) and Omarchy Arch Linux + Hyprland
(`cpu-xray` + `cuda-xray` slot).
"""
from __future__ import annotations

from .dashboard import generate_morning_report_html, serve_dashboard
from .flight_recorder import (
    AutopilotLedger,
    DarwinFlightRecorder,
    OmarchyLinuxFlightRecorder,
    ProcessSample,
    create_host_recorder,
)
from .installer import OneClickInstaller, default_overlay_root
from .overnight_runner import (
    OvernightConfig,
    OvernightRunner,
    generate_service_configs,
    select_xray_route,
)
from .source_resolver import ResolvedTarget, SourceResolver
from .workload_harness import SafeWorkloadSpec, resolve_safe_workload

__all__ = [
    "AutopilotLedger",
    "DarwinFlightRecorder",
    "OmarchyLinuxFlightRecorder",
    "OneClickInstaller",
    "OvernightConfig",
    "OvernightRunner",
    "ProcessSample",
    "ResolvedTarget",
    "SafeWorkloadSpec",
    "SourceResolver",
    "create_host_recorder",
    "default_overlay_root",
    "generate_morning_report_html",
    "generate_service_configs",
    "resolve_safe_workload",
    "select_xray_route",
    "serve_dashboard",
]
