"""Overnight Evolutionary X-Ray Optimization Grinder (`xray-evolve`, `$0.00` Local-First).

Designed for multi-hour (`k = 16 .. 100+` or `--budget-hours 8.0`) autonomous optimization runs on a single
local inference engine (`Sushi` or `mlx-serve`) targeting high-impact Metal GPU, multi-core/SIMD CPU,
embedded (`Raspberry Pi` / `ESP32`), or hybrid kernels.

Adversarially hardened across:
  - **Stage 0 (Mandatory 5-Gate Pre-Check, `AGENTS.md`):**
    Gate 1 live execution path (`live_dispatches > 0`), Gate 2 Amdahl wall-clock floor (`>= 2.0%`, rejecting
    invalid `target_wall_ms > e2e_wall_ms`), Gate 3 multi-shape production envelope (`64B`..`256 KiB` > Apple L1D)
    + multi-pass ABBA, Gate 4 `0`-ULP bit-exactness under speculative/looped decoding (`DSpark` / `MTP` / `T>1`),
    and Gate 5 upstream open-PR & recent-commit collision check.
  - **Stage 1 (4-Island MAP-Elites Evolutionary Archive):**
    4 specialized islands (`simd_tile`, `memory_sram`, `branchless_swar`, `fusion_crossover`), `(footprint_bin, strategy_family)`
    MAP-Elites cells, threshold-triggered ring migration, canonical comment-stripped fingerprint deduplication,
    per-island negative-memory ledger, duplicate-saturation termination guard, and brace-balanced multi-function file patching.
  - **Stage 2 (Golden-Reference Lock-Free Compile/Canary -> Hardware-Locked Multi-Shape ABBA Funnel):**
    Baseline compiled once to dump golden outputs (`0` symbol collisions with candidate helpers/tables), 96 prime/odd/unaligned/
    `>INT16_MAX`/`256 KiB` guard-zone canaries, and `fcntl`-locked multi-shape Palindromic ABBA.
  - **Stage 3 (Crash-Resumable WAL SQLite + `fsync` JSONL + Morning Report & `git apply`-Ready `.patch`).**
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import difflib
import fcntl
import hashlib
import ipaddress
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import shlex
import shutil
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable
import urllib.parse
import urllib.request

FENCE_RE = re.compile(r"```([A-Za-z0-9_+#.-]*)\s*\n(.*?)```", re.DOTALL)
_C_COMMENT_RE = re.compile(r"//[^\n]*|/\*.*?\*/", re.DOTALL)
_WS_RE = re.compile(r"\s+")
_VALID_MDNS_LOCAL_RE = re.compile(r"^[a-z0-9][a-z0-9-]*(?:\.[a-z0-9][a-z0-9-]*)*\.local$")

ISLAND_PROFILES: tuple[dict[str, str], ...] = (
    {
        "id": "island_0_simd_tile",
        "name": "SIMD / Matrix Tiling & Multi-Accumulator ILP",
        "directive": (
            "Focus on widening SIMD/vector execution (NEON 128-bit / DotProd / Metal simdgroup matrix tiles) "
            "and breaking serial loop-carried dependency chains into 2-4 independent accumulators."
        ),
    },
    {
        "id": "island_1_memory_sram",
        "name": "Memory Hierarchy, Coalescing, L1D/SRAM & Padding",
        "directive": (
            "Focus on memory access locality, L1D/threadgroup SRAM reuse, bank-conflict padding, alignment prologues, "
            "compact <= 1 KiB lookup tables, and eliminating redundant loads/stores."
        ),
    },
    {
        "id": "island_2_branchless_swar",
        "name": "Branchless Predication, Reciprocal Math & Bit-Parallel SWAR",
        "directive": (
            "Focus on eliminating data-dependent branches (using branchless SIMD masks, saturating arithmetic, "
            "exact integer reciprocal multiply-shifts, or 32/64-bit SWAR bit-parallelism) with exact prime-tail handling."
        ),
    },
    {
        "id": "island_3_fusion_crossover",
        "name": "Multi-Stage Fusion & 2-Parent Crossover Synthesis",
        "directive": (
            "Combine the strongest structural optimizations from two distinct elite parents (e.g., wide SIMD/ILP body "
            "+ branchless epilogue or additive `#if defined(...)` cross-hardware specialization) without regressing any shape."
        ),
    },
)


@dataclass
class PreOptimizationGateConfig:
    live_path_verified: bool = True
    live_dispatches: int = 1
    target_wall_ms: float = 10.0
    e2e_wall_ms: float = 100.0
    min_amdahl_share: float = 0.02
    force_sub_amdahl: bool = False
    production_shapes_count: int = 4
    multi_pass_abba_rounds: int = 5
    speculative_or_looped_decoding: bool = False
    require_zero_ulp: bool = False
    allow_nonzero_ulp: bool = False
    upstream_repo_dir: str | None = None
    target_rel_file: str | None = None
    check_upstream_prs: bool = True
    skip_upstream_pr_check: bool = False


@dataclass
class GateCheckReport:
    passed: bool
    amdahl_share: float
    theoretical_max_e2e_speedup_x: float
    require_zero_ulp: bool
    gates: dict[str, dict[str, Any]]
    rejection_reasons: list[str]


@dataclass
class CandidateEvalResult:
    compile_ok: bool
    canary_ok: bool
    zero_ulp_ok: bool
    budget_ok: bool
    verified_fast: bool
    geomean_speedup_x: float
    worst_shape_speedup_x: float
    shape_speedups: dict[str, float] = field(default_factory=dict)
    max_ulp: int = 0
    footprint_bytes: int = 0
    ipc: float = 0.0
    stall_ratio: float = 1.0
    forensics_summary: str = ""
    error: str | None = None
    stage_reached: str = "compile"


@dataclass
class EliteRecord:
    eval_id: int
    code_sha256: str
    island_idx: int
    cell_key: str
    generation: int
    operator: str
    geomean_speedup_x: float
    worst_shape_speedup_x: float
    footprint_bytes: int
    ipc: float
    code: str
    shape_speedups: dict[str, float]
    forensics_summary: str


def assert_local_or_lan_endpoint(api_base: str, *, allow_paid_cloud: bool = False) -> None:
    """Enforce Hard `$0.00` Zero-Spend Rule (`AGENTS.md`): block external cloud URLs & mapped-IPv6 bypasses."""
    if allow_paid_cloud:
        return
    parsed = urllib.parse.urlparse(api_base)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Unsupported API URL scheme in {api_base!r}")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError(f"Missing hostname in {api_base!r}")
    if host in ("127.0.0.1", "localhost", "::1") or _VALID_MDNS_LOCAL_RE.match(host):
        return
    try:
        ip = ipaddress.ip_address(host)
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        if (ip.is_loopback or ip.is_private or ip.is_link_local) and not ip.is_global:
            return
    except ValueError:
        pass
    raise PermissionError(
        f"Hard $0.00 Zero-Spend Rule blocked external endpoint {api_base!r}. "
        "Default to local Sushi / mlx-serve (127.0.0.1 or LAN), or pass --allow-paid-cloud ONLY after explicit user approval."
    )


class _ZeroSpendRedirectHandler(urllib.request.HTTPRedirectHandler):
    def __init__(self, *, allow_paid_cloud: bool = False) -> None:
        super().__init__()
        self.allow_paid_cloud = allow_paid_cloud

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        full_new = urllib.parse.urljoin(req.full_url, newurl)
        assert_local_or_lan_endpoint(full_new, allow_paid_cloud=self.allow_paid_cloud)
        return super().redirect_request(req, fp, code, msg, headers, full_new)


def build_zero_spend_url_opener(*, allow_paid_cloud: bool = False) -> urllib.request.OpenerDirector:
    """Ignore ambient HTTP(S)_PROXY env vars and re-validate every HTTP 3xx redirect target against `$0.00` local rule."""
    return urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        _ZeroSpendRedirectHandler(allow_paid_cloud=allow_paid_cloud),
    )


def verify_five_pre_optimization_gates(cfg: PreOptimizationGateConfig) -> GateCheckReport:
    """Verify all 5 mandatory pre-optimization gates (`AGENTS.md`) before spending evolutionary compute."""
    reasons: list[str] = []
    gates: dict[str, dict[str, Any]] = {}

    # Gate 1: Live Execution Path
    g1_ok = bool(cfg.live_path_verified and cfg.live_dispatches > 0)
    gates["gate1_live_execution_path"] = {
        "passed": g1_ok,
        "live_path_verified": cfg.live_path_verified,
        "live_dispatches": cfg.live_dispatches,
    }
    if not g1_ok:
        reasons.append("Gate 1 failed: target kernel/function has 0 verified live dispatches (dead/bypassed fallback path).")

    # Gate 2: Amdahl's Law Wall-Clock Floor (>= 2%)
    e2e_ms = float(cfg.e2e_wall_ms)
    tgt_ms = float(cfg.target_wall_ms)
    timing_valid = bool(e2e_ms > 0.0 and 0.0 <= tgt_ms <= e2e_ms)
    share = (tgt_ms / e2e_ms) if timing_valid else 0.0
    max_ceil = (1.0 / max(1.0 - share, 1e-6)) if timing_valid else 1.0
    g2_ok = bool(timing_valid and (share + 1e-9 >= cfg.min_amdahl_share or cfg.force_sub_amdahl))
    gates["gate2_amdahl_floor"] = {
        "passed": g2_ok,
        "timing_inputs_valid": timing_valid,
        "measured_share": round(share, 6),
        "min_required_share": cfg.min_amdahl_share,
        "theoretical_max_e2e_speedup_x": round(max_ceil, 4),
        "forced_override": cfg.force_sub_amdahl,
    }
    if not timing_valid:
        reasons.append(f"Gate 2 failed: invalid timing inputs (target_wall_ms={tgt_ms}, e2e_wall_ms={e2e_ms}; require 0 <= target <= e2e and e2e > 0).")
    elif not g2_ok:
        reasons.append(
            f"Gate 2 failed: target share {share * 100:.3f}% is below the {cfg.min_amdahl_share * 100:.1f}% Amdahl wall-clock floor "
            f"(theoretical max E2E ceiling = {max_ceil:.4f}x)."
        )

    # Gate 3: Realistic Multi-Shape & Multi-Pass Working-Set Matrix
    g3_ok = bool(cfg.production_shapes_count >= 3 and cfg.multi_pass_abba_rounds >= 3)
    gates["gate3_shape_and_multipass_matrix"] = {
        "passed": g3_ok,
        "production_shapes_count": cfg.production_shapes_count,
        "multi_pass_abba_rounds": cfg.multi_pass_abba_rounds,
    }
    if not g3_ok:
        reasons.append(
            f"Gate 3 failed: requires >= 3 production shapes (got {cfg.production_shapes_count}) and >= 3 multi-pass ABBA rounds (got {cfg.multi_pass_abba_rounds})."
        )

    # Gate 4: 0-ULP Bit-Exactness Under Speculative / Looped Decoding
    if cfg.speculative_or_looped_decoding and cfg.allow_nonzero_ulp:
        enforced_zero_ulp = False
        g4_ok = False
        reasons.append("Gate 4 failed: allow_nonzero_ulp cannot be enabled under speculative/looped decoding (DSpark / MTP / T>1).")
    else:
        enforced_zero_ulp = bool(cfg.require_zero_ulp or cfg.speculative_or_looped_decoding)
        cfg.require_zero_ulp = enforced_zero_ulp
        g4_ok = True
    gates["gate4_speculative_zero_ulp"] = {
        "passed": g4_ok,
        "speculative_or_looped_decoding": cfg.speculative_or_looped_decoding,
        "require_zero_ulp": enforced_zero_ulp,
    }

    # Gate 5: Upstream Open-PR & Recent-Commit Collision Check
    pr_collisions: list[str] = []
    recent_commits: list[str] = []
    pr_status = "skipped"
    g5_ok = True
    if cfg.check_upstream_prs and cfg.upstream_repo_dir:
        repo_p = Path(cfg.upstream_repo_dir).expanduser().resolve()
        if not repo_p.is_dir():
            g5_ok = False
            pr_status = "missing_repo_dir"
            reasons.append(f"Gate 5 failed: upstream_repo_dir {cfg.upstream_repo_dir!r} does not exist.")
        else:
            rel = (cfg.target_rel_file or "").strip()
            if rel:
                rel_p = Path(rel)
                if rel_p.is_absolute():
                    try:
                        rel = str(rel_p.resolve().relative_to(repo_p))
                    except ValueError:
                        rel = rel_p.name
                rel = rel.lstrip("./")
            git_bin = shutil.which("git")
            if git_bin and rel:
                gl = subprocess.run(
                    [git_bin, "log", "-n", "10", "--oneline", "--", rel],
                    cwd=repo_p, stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False, timeout=8,
                )
                if gl.returncode == 0 and gl.stdout.strip():
                    recent_commits = [ln.strip() for ln in gl.stdout.splitlines() if ln.strip()][:5]

            gh_bin = shutil.which("gh")
            if gh_bin and not cfg.skip_upstream_pr_check:
                try:
                    gh_cmd = [gh_bin, "pr", "list", "--state", "open", "--limit", "100", "--json", "number,title,files"]
                    if rel:
                        gh_cmd.extend(["--search", rel])
                    cp = subprocess.run(
                        gh_cmd, cwd=repo_p, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=15,
                    )
                    if cp.returncode == 0:
                        pr_status = "checked_live"
                        prs = json.loads(cp.stdout or "[]")
                        if rel:
                            for pr in prs:
                                files = [str((f or {}).get("path") or "") for f in (pr.get("files") or [])]
                                if rel in files:
                                    pr_collisions.append(f"PR #{pr.get('number')}: {pr.get('title')} touches {rel}")
                    else:
                        pr_status = "gh_unavailable_require_skip_flag"
                        g5_ok = False
                        reasons.append(
                            "Gate 5 failed: `gh pr list` failed on explicit upstream_repo_dir (pass --skip-upstream-pr-check when offline)."
                        )
                except Exception as exc:
                    pr_status = f"gh_error:{type(exc).__name__}"
                    g5_ok = False
                    reasons.append(
                        f"Gate 5 failed: `gh pr list` timed out or errored ({exc}); pass --skip-upstream-pr-check when offline."
                    )
            else:
                pr_status = "skipped_by_flag_or_no_gh"
                if not cfg.skip_upstream_pr_check and not gh_bin:
                    g5_ok = False
                    reasons.append("Gate 5 failed: `gh` CLI missing for explicit upstream_repo_dir (pass --skip-upstream-pr-check when offline).")

    if pr_collisions:
        g5_ok = False
        reasons.append("Gate 5 failed: colliding open upstream PR(s): " + "; ".join(pr_collisions))

    gates["gate5_upstream_pr_collision"] = {
        "passed": g5_ok,
        "status": pr_status,
        "collisions": pr_collisions,
        "recent_git_commits": recent_commits,
    }

    return GateCheckReport(
        passed=len(reasons) == 0,
        amdahl_share=round(share, 6),
        theoretical_max_e2e_speedup_x=round(max_ceil, 4),
        require_zero_ulp=enforced_zero_ulp,
        gates=gates,
        rejection_reasons=reasons,
    )


def canonicalize_code_fingerprint(code: str) -> str:
    """Strip C/C++/Metal comments and collapse whitespace so formatting-only duplicates dedup in O(1)."""
    no_comments = _C_COMMENT_RE.sub(" ", code or "")
    norm = _WS_RE.sub(" ", no_comments).strip()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def extract_fenced_code(raw_text: str) -> str:
    """Extract target code block while rejecting truncated unclosed `<think>` outputs."""
    text = raw_text or ""
    if "<think>" in text and "</think>" not in text:
        return ""
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    blocks = [(tag.strip().lower(), body.strip()) for tag, body in FENCE_RE.findall(text)]
    preferred = [b for t, b in blocks if t in ("c", "c11", "cpp", "c++", "metal", "msl", "zig", "rust", "")]
    if preferred:
        return preferred[-1]
    non_meta = [b for t, b in blocks if t not in ("json", "yaml", "tuning")]
    if non_meta:
        return non_meta[-1]
    return text.strip()


def split_target_function_span(source_code: str, function_name: str) -> tuple[str, str, str]:
    """Split a full source file into `(prefix, target_fn_src, suffix)` around `function_name`'s brace-balanced body.
    Falls back to `('', source_code, '')` if `source_code` is already a standalone snippet."""
    pattern = re.compile(rf"(?:^|\n)([^\n;{{}}]*\b{re.escape(function_name)}\s*\([^;{{}}]*\)\s*\{{)", re.MULTILINE)
    matches = [m for m in pattern.finditer(source_code) if not m.group(1).lstrip().startswith(("//", "/*", "*"))]
    if not matches:
        return "", source_code, ""
    m = matches[-1]
    fn_start = m.start(1)
    brace_open = source_code.find("{", m.start(1))
    if brace_open < 0:
        return "", source_code, ""

    depth = 0
    in_str: str | None = None
    in_line_comment = False
    in_blk_comment = False
    i = brace_open
    n = len(source_code)
    while i < n:
        ch = source_code[i]
        nxt = source_code[i + 1] if i + 1 < n else ""
        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
        elif in_blk_comment:
            if ch == "*" and nxt == "/":
                in_blk_comment = False
                i += 1
        elif in_str is not None:
            if ch == "\\":
                i += 1
            elif ch == in_str:
                in_str = None
        else:
            if ch == "/" and nxt == "/":
                in_line_comment = True
                i += 1
            elif ch == "/" and nxt == "*":
                in_blk_comment = True
                i += 1
            elif ch in ('"', "'"):
                in_str = ch
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end_idx = i + 1
                    return source_code[:fn_start], source_code[fn_start:end_idx], source_code[end_idx:]
        i += 1
    return "", source_code, ""


def classify_strategy_family(code: str) -> str:
    c = code or ""
    has_simd = bool(
        re.search(
            r"\b(?:vld[1-4]q?_|vst[1-4]q?_|vdotq?_|vpadd|vcntq?_|vqtbl|simdgroup_|simd_(?:sum|shuffle|broadcast)|matmul2d|_mm(?:256|512)?_|__aarch64__|(?:float|half|bfloat|uint|ushort)[248]\b)",
            c,
        )
    )
    has_lut = bool(re.search(r"\b(?:static\s+(?:const\s+)?uint(?:8|16|32)_t\s+\w+\s*\[|threadgroup\s+)", c))
    has_swar = bool(re.search(r"0x(?:01010101|0F0F0F0F|33333333|55555555|7F7F7F7F|80808080)", c, re.IGNORECASE))
    if has_simd and (has_swar or has_lut):
        return "hybrid_additive"
    if has_simd:
        return "simd_vector"
    if has_lut:
        return "table_sram"
    if has_swar:
        return "swar_bitparallel"
    return "scalar_ilp"


def classify_footprint_bin(footprint_bytes: int) -> str:
    if footprint_bytes <= 0:
        return "unknown"
    if footprint_bytes <= 256:
        return "tiny_le_256B"
    if footprint_bytes <= 768:
        return "compact_le_768B"
    if footprint_bytes <= 2048:
        return "medium_le_2KB"
    return "wide_gt_2KB"


class IslandMAPElitesArchive:
    """4-Island MAP-Elites Archive with Worst-Shape Floor Guard, Diversity Cells, and Ring Migration."""

    def __init__(self, num_islands: int = 4, min_worst_shape_x: float = 0.96, seed: int = 20261227) -> None:
        self.num_islands = max(1, num_islands)
        self.min_worst_shape_x = min_worst_shape_x
        self.rng = random.Random(seed)
        self.islands: list[dict[str, EliteRecord]] = [{} for _ in range(self.num_islands)]
        self.best_overall: EliteRecord | None = None

    def make_cell_key(self, footprint_bytes: int, code: str) -> str:
        return f"{classify_footprint_bin(footprint_bytes)}::{classify_strategy_family(code)}"

    def insert(self, rec: EliteRecord) -> bool:
        if rec.worst_shape_speedup_x + 1e-6 < self.min_worst_shape_x:
            return False
        idx = rec.island_idx % self.num_islands
        grid = self.islands[idx]
        cur = grid.get(rec.cell_key)
        improved_cell = cur is None or (
            rec.geomean_speedup_x > cur.geomean_speedup_x + 1e-6
            or (
                abs(rec.geomean_speedup_x - cur.geomean_speedup_x) <= 1e-6
                and rec.worst_shape_speedup_x > cur.worst_shape_speedup_x + 1e-6
            )
        )
        if improved_cell:
            grid[rec.cell_key] = rec
        if self.best_overall is None or (
            rec.geomean_speedup_x > self.best_overall.geomean_speedup_x + 1e-6
            or (
                abs(rec.geomean_speedup_x - self.best_overall.geomean_speedup_x) <= 1e-6
                and rec.worst_shape_speedup_x > self.best_overall.worst_shape_speedup_x + 1e-6
            )
        ):
            self.best_overall = rec
        return improved_cell

    def island_elites(self, island_idx: int) -> list[EliteRecord]:
        grid = self.islands[island_idx % self.num_islands]
        return sorted(grid.values(), key=lambda r: (r.geomean_speedup_x, r.worst_shape_speedup_x), reverse=True)

    def all_unique_elites(self) -> list[EliteRecord]:
        by_sha: dict[str, EliteRecord] = {}
        for grid in self.islands:
            for rec in grid.values():
                prev = by_sha.get(rec.code_sha256)
                if prev is None or rec.geomean_speedup_x > prev.geomean_speedup_x:
                    by_sha[rec.code_sha256] = rec
        return sorted(by_sha.values(), key=lambda r: (r.geomean_speedup_x, r.worst_shape_speedup_x), reverse=True)

    def sample_parent(self, island_idx: int) -> EliteRecord | None:
        cands = self.island_elites(island_idx)
        if not cands:
            cands = self.all_unique_elites()
        if not cands:
            return None
        k = min(3, len(cands))
        picks = self.rng.sample(cands, k)
        return max(picks, key=lambda r: r.geomean_speedup_x)

    def sample_crossover_pair(self, island_idx: int) -> tuple[EliteRecord, EliteRecord] | None:
        local_e = self.island_elites(island_idx)
        global_e = self.all_unique_elites()
        if len(global_e) < 2:
            return None
        p1 = local_e[0] if local_e else global_e[0]
        distinct = [e for e in global_e if e.code_sha256 != p1.code_sha256 and e.cell_key != p1.cell_key]
        if not distinct:
            distinct = [e for e in global_e if e.code_sha256 != p1.code_sha256]
        if not distinct:
            return None
        p2 = distinct[0] if len(distinct) == 1 else self.rng.choice(distinct[: min(4, len(distinct))])
        return p1, p2

    def migrate_ring(self) -> int:
        if self.num_islands < 2:
            return 0
        champions = [self.island_elites(i)[0] if self.island_elites(i) else None for i in range(self.num_islands)]
        moved = 0
        for i, champ in enumerate(champions):
            if champ is None:
                continue
            dst = (i + 1) % self.num_islands
            clone = EliteRecord(
                eval_id=champ.eval_id,
                code_sha256=champ.code_sha256,
                island_idx=dst,
                cell_key=champ.cell_key,
                generation=champ.generation,
                operator=f"migrant_from_island_{i}",
                geomean_speedup_x=champ.geomean_speedup_x,
                worst_shape_speedup_x=champ.worst_shape_speedup_x,
                footprint_bytes=champ.footprint_bytes,
                ipc=champ.ipc,
                code=champ.code,
                shape_speedups=dict(champ.shape_speedups),
                forensics_summary=champ.forensics_summary,
            )
            if self.insert(clone):
                moved += 1
        return moved


def _resolve_hw_lock_path(explicit_lock: str | None = None) -> str:
    if explicit_lock:
        return explicit_lock
    env_p = os.environ.get("XRAY_HW_LOCK_PATH")
    if env_p:
        return env_p
    uid = os.getuid() if hasattr(os, "getuid") else 0
    return str(Path(tempfile.gettempdir()) / f"_xray_evolve_hw_{uid}.lock")


def _parse_object_footprint_bytes(size_bin: str | None, obj_path: Path) -> int:
    if not size_bin or not obj_path.is_file():
        return 0
    for flags in (["-B"], []):
        cp = subprocess.run([size_bin, *flags, str(obj_path)], stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False, timeout=10)
        if cp.returncode == 0:
            rows = [ln.strip() for ln in cp.stdout.splitlines() if ln.strip()]
            if len(rows) >= 2:
                parts = rows[-1].split()
                nums = [int(tok) for tok in parts[:3] if tok.isdigit()]
                if nums:
                    return sum(nums)
    return 0


def build_multi_shape_c_evaluator(
    *,
    baseline_code: str,
    function_name: str,
    abi: str = "byte_reduce",
    lang: str = "c11",
    abba_rounds: int = 5,
    lock_path: str | None = None,
) -> Callable[[str], CandidateEvalResult]:
    """Build a Golden-Reference 3-stage C11/C++20 evaluator across 4 production working-set shapes
    (`64B`, `2048B`, `4099B` prime, `262144B` L2/SLC streaming > Apple 192 KiB L1D) with 96 prime/unaligned/
    `>INT16_MAX`/`256 KiB` guard-zone canaries, `llvm-mca` IPC forensics, and `fcntl`-locked Palindromic ABBA.

    Compiles `b_bin` ONCE into its own binary and dumps golden canary expectations so `c_bin` links ONLY
    candidate code + driver (`0` helper/table symbol collisions and full `extern "C"` C++ compatibility)."""
    is_cpp = lang.lower() in ("cpp", "cpp20", "c++")
    cc_bin = shutil.which("clang++" if is_cpp else "clang")
    mca_bin = shutil.which("llvm-mca") or "/opt/homebrew/opt/llvm/bin/llvm-mca"
    size_bin = (
        shutil.which("llvm-size")
        or ("/opt/homebrew/opt/llvm/bin/llvm-size" if Path("/opt/homebrew/opt/llvm/bin/llvm-size").is_file() else None)
        or shutil.which("size")
    )
    if not cc_bin:
        raise RuntimeError("Local clang/clang++ compiler not found for multi-shape CPU evolution.")

    resolved_lock = _resolve_hw_lock_path(lock_path)
    ext = "cpp" if is_cpp else "c"
    std_flag = "-std=c++20" if is_cpp else "-std=c11"
    preamble = (
        "#include <stddef.h>\n#include <stdint.h>\n#include <stdbool.h>\n"
        "#ifndef IRAM_ATTR\n#define IRAM_ATTR\n#endif\n#ifndef DRAM_ATTR\n#define DRAM_ATTR\n#endif\n"
    )

    def _proto_for(code_src: str) -> str:
        ext_c = 'extern "C" ' if (is_cpp and re.search(r'\bextern\s+"C"', code_src)) else ""
        if abi == "byte_reduce":
            return f"{ext_c}uint64_t {function_name}(const uint8_t* inp, size_t n);"
        return f"{ext_c}size_t {function_name}(const uint8_t* inp, size_t n, uint8_t* out);"

    def _build_standalone_driver(proto_line: str) -> str:
        if abi == "byte_reduce":
            dump_body = f"""
                uint64_t v = {function_name}(ptr, len);
                if (fwrite(&v, sizeof(v), 1, fp) != 1) return 3;
            """
            verify_body = f"""
                uint64_t exp = 0;
                if (fread(&exp, sizeof(exp), 1, fp) != 1) return 3;
                uint64_t got = {function_name}(ptr, len);
                if (exp != got) {{
                    fprintf(stderr, "CANARY_MISMATCH len=%zu off=%zu exp=%llu got=%llu\\n",
                            len, off, (unsigned long long)exp, (unsigned long long)got);
                    return 2;
                }}
            """
            bench_call = f'const uint8_t* p = buf + (it & 7); __asm__ volatile("" : "+r"(p) : : "memory"); sink += {function_name}(p, sz);'
        else:
            dump_body = f"""
                size_t cap = len + 64;
                memset(go, 0xA5, cap);
                size_t wn = {function_name}(ptr, len, go);
                uint64_t h = 1469598103934665603ULL ^ (uint64_t)wn;
                for (size_t k = 0; k < cap; ++k) {{ h ^= (uint64_t)go[k]; h *= 1099511628211ULL; }}
                uint64_t rec[2] = {{ (uint64_t)wn, h }};
                if (fwrite(rec, sizeof(uint64_t), 2, fp) != 2) return 3;
            """
            verify_body = f"""
                uint64_t rec[2] = {{0, 0}};
                if (fread(rec, sizeof(uint64_t), 2, fp) != 2) return 3;
                size_t cap = len + 64;
                memset(go, 0xA5, cap + 32);
                memset(go, 0xDE, 16);
                memset(go + 16 + cap, 0xEF, 16);
                size_t gn = {function_name}(ptr, len, go + 16);
                for (int g = 0; g < 16; ++g) {{
                    if (go[g] != 0xDE || go[16 + cap + g] != 0xEF) {{
                        fprintf(stderr, "CANARY_GUARD_OOB len=%zu off=%zu\\n", len, off);
                        return 4;
                    }}
                }}
                uint64_t h = 1469598103934665603ULL ^ (uint64_t)gn;
                for (size_t k = 0; k < cap; ++k) {{ h ^= (uint64_t)go[16 + k]; h *= 1099511628211ULL; }}
                if ((uint64_t)gn != rec[0] || h != rec[1]) {{
                    fprintf(stderr, "CANARY_TRANSFORM_MISMATCH len=%zu off=%zu exp_n=%llu got_n=%zu\\n",
                            len, off, (unsigned long long)rec[0], gn);
                    return 2;
                }}
            """
            bench_call = f"""
                const uint8_t* p = buf + (it & 7);
                uint8_t* q = go + 16;
                __asm__ volatile("" : "+r"(p), "+r"(q) : : "memory");
                size_t wn = {function_name}(p, sz, q);
                __asm__ volatile("" : : "r"(q) : "memory");
                sink += (uint64_t)wn + (wn ? q[0] + ((uint64_t)q[wn - 1] << 8) : 0ULL);
            """

        return f"""
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
{proto_line}
int main(int argc, char** argv) {{
    const char* mode = argc > 1 ? argv[1] : "bench";
    const char* gpath = argc > 2 ? argv[2] : "golden.bin";
    size_t max_sz = 262200;
    uint8_t* buf = (uint8_t*)malloc(max_sz + 64);
    uint8_t* go = (uint8_t*)malloc(max_sz * 2 + 256);
    if (!buf || !go) return 5;
    uint64_t s = 0x9E3779B97F4A7C15ULL;
    for (size_t i = 0; i < max_sz + 64; ++i) {{ s = s * 6364136223846793005ULL + 1ULL; buf[i] = (uint8_t)(s >> 56); }}
    const size_t lens[12] = {{0, 1, 2, 7, 15, 31, 63, 64, 257, 4099, 32771, 262144}};
    if (strcmp(mode, "dump") == 0) {{
        FILE* fp = fopen(gpath, "wb");
        if (!fp) return 3;
        for (int li = 0; li < 12; ++li) {{
            size_t len = lens[li];
            for (size_t off = 0; off < 8; ++off) {{
                const uint8_t* ptr = buf + off;
                {dump_body}
            }}
        }}
        fclose(fp);
        free(buf); free(go);
        return 0;
    }}
    if (strcmp(mode, "verify") == 0) {{
        FILE* fp = fopen(gpath, "rb");
        if (!fp) return 3;
        for (int li = 0; li < 12; ++li) {{
            size_t len = lens[li];
            for (size_t off = 0; off < 8; ++off) {{
                const uint8_t* ptr = buf + off;
                {verify_body}
            }}
        }}
        fclose(fp);
        free(buf); free(go);
        return 0;
    }}
    const size_t shapes[4] = {{64, 2048, 4099, 262144}};
    const int reps[4] = {{14000, 2400, 1500, 80}};
    volatile uint64_t sink = 0;
    for (int si = 0; si < 4; ++si) {{
        size_t sz = shapes[si];
        for (int it = 0; it < 16; ++it) {{ {bench_call} }}
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        for (int it = 0; it < reps[si]; ++it) {{ {bench_call} }}
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double us = (double)(t1.tv_sec - t0.tv_sec) * 1e6 + (double)(t1.tv_nsec - t0.tv_nsec) / 1e3;
        printf("%.3f%s", us, si == 3 ? "" : ",");
    }}
    printf(" %llu\\n", (unsigned long long)sink);
    free(buf); free(go);
    return 0;
}}
"""

    # Pre-build frozen baseline binary + 96-case golden reference blob ONCE in a persistent cache folder
    base_cache_dir = Path(tempfile.mkdtemp(prefix="xray_evolve_base_ref_"))
    base_proto = _proto_for(baseline_code)
    (base_cache_dir / f"base.{ext}").write_text(preamble + base_proto + "\n" + baseline_code, encoding="utf-8")
    (base_cache_dir / f"drv_b.{ext}").write_text(_build_standalone_driver(base_proto), encoding="utf-8")
    base_bin = base_cache_dir / "b_bin"
    golden_bin = base_cache_dir / "golden.bin"
    cb = subprocess.run(
        [cc_bin, std_flag, "-O3", "-falign-functions=64", f"base.{ext}", f"drv_b.{ext}", "-o", str(base_bin)],
        cwd=base_cache_dir, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30,
    )
    if cb.returncode != 0:
        raise ValueError(f"Baseline code failed to compile for `{function_name}`:\n{cb.stderr[-800:]}")
    subprocess.run([str(base_bin), "dump", str(golden_bin)], cwd=base_cache_dir, stdin=subprocess.DEVNULL, check=True, timeout=25)

    shape_names = ("tiny_64B", "l1_2048B", "prime_4099B", "l2_stream_262144B")

    def _evaluate(candidate_code: str) -> CandidateEvalResult:
        if not candidate_code.strip():
            return CandidateEvalResult(
                compile_ok=False, canary_ok=False, zero_ulp_ok=False, budget_ok=False,
                verified_fast=False, geomean_speedup_x=0.0, worst_shape_speedup_x=0.0,
                error="empty candidate code", stage_reached="compile",
            )
        try:
            with tempfile.TemporaryDirectory(prefix="xray_evolve_c_") as td:
                ws = Path(td)
                cand_proto = _proto_for(candidate_code)
                (ws / f"cand.{ext}").write_text(preamble + cand_proto + "\n" + candidate_code, encoding="utf-8")
                (ws / f"drv_c.{ext}").write_text(_build_standalone_driver(cand_proto), encoding="utf-8")

                # Stage 1: Lock-Free Compile + Object Footprint + `llvm-mca` Forensics
                cc = subprocess.run(
                    [cc_bin, std_flag, "-O3", "-falign-functions=64", f"cand.{ext}", f"drv_c.{ext}", "-o", "c_bin"],
                    cwd=ws, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=25,
                )
                if cc.returncode != 0:
                    return CandidateEvalResult(
                        compile_ok=False, canary_ok=False, zero_ulp_ok=False, budget_ok=True,
                        verified_fast=False, geomean_speedup_x=0.0, worst_shape_speedup_x=0.0,
                        error=cc.stderr[-800:], stage_reached="compile",
                    )

                fp_bytes = 0
                ipc_val = 0.0
                co = subprocess.run([cc_bin, std_flag, "-O3", "-c", f"cand.{ext}", "-o", "cand.o"], cwd=ws, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=15)
                if co.returncode == 0:
                    fp_bytes = _parse_object_footprint_bytes(size_bin, ws / "cand.o")
                cs = subprocess.run([cc_bin, std_flag, "-O3", "-S", f"cand.{ext}", "-o", "cand.s"], cwd=ws, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=15)
                if cs.returncode == 0 and mca_bin and Path(mca_bin).is_file():
                    mca_cp = subprocess.run([mca_bin, "-iterations=100", "cand.s"], cwd=ws, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=15)
                    if mca_cp.returncode == 0:
                        m_ipc = re.search(r"IPC:\s+([0-9.]+)", mca_cp.stdout)
                        if m_ipc:
                            ipc_val = float(m_ipc.group(1))

                # Stage 2: Lock-Free 96-Case Prime/Odd/Unaligned/>INT16_MAX/256KiB Guard-Zone Canaries
                vc = subprocess.run(["./c_bin", "verify", str(golden_bin)], cwd=ws, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=20)
                if vc.returncode != 0:
                    return CandidateEvalResult(
                        compile_ok=True, canary_ok=False, zero_ulp_ok=False, budget_ok=True,
                        verified_fast=False, geomean_speedup_x=0.0, worst_shape_speedup_x=0.0,
                        footprint_bytes=fp_bytes, ipc=ipc_val,
                        error=(vc.stderr or vc.stdout or f"canary parity exited {vc.returncode}").strip()[-600:],
                        stage_reached="canary",
                    )

                # Stage 3: Exclusive Hardware-Locked Multi-Shape Palindromic ABBA
                b_samples: list[list[float]] = [[] for _ in range(4)]
                c_samples: list[list[float]] = [[] for _ in range(4)]
                sinks: set[str] = set()
                lk_f = open(resolved_lock, "a+", encoding="utf-8")
                try:
                    fcntl.flock(lk_f.fileno(), fcntl.LOCK_EX)
                    for r_idx in range(max(3, abba_rounds)):
                        order = [("b", str(base_bin)), ("c", "./c_bin"), ("c", "./c_bin"), ("b", str(base_bin))]
                        if r_idx % 2 == 1:
                            order.reverse()
                        for tag, bin_p in order:
                            pr = subprocess.run([bin_p, "bench"], cwd=ws, stdin=subprocess.DEVNULL, capture_output=True, text=True, check=True, timeout=25)
                            parts = pr.stdout.strip().split()
                            times = [float(x) for x in parts[0].split(",")]
                            if len(parts) > 1:
                                sinks.add(parts[1])
                            target_arr = b_samples if tag == "b" else c_samples
                            for si in range(4):
                                target_arr[si].append(times[si])
                finally:
                    fcntl.flock(lk_f.fileno(), fcntl.LOCK_UN)
                    lk_f.close()

                if len(sinks) > 1:
                    return CandidateEvalResult(
                        compile_ok=True, canary_ok=False, zero_ulp_ok=False, budget_ok=True,
                        verified_fast=False, geomean_speedup_x=0.0, worst_shape_speedup_x=0.0,
                        max_ulp=1, footprint_bytes=fp_bytes, ipc=ipc_val,
                        error="benchmark sink checksum diverged across multi-shape timed runs (non-0-ULP)",
                        stage_reached="abba",
                    )

                shape_sp: dict[str, float] = {}
                for si, sname in enumerate(shape_names):
                    bm = statistics.median(b_samples[si])
                    cm = statistics.median(c_samples[si])
                    shape_sp[sname] = round(bm / max(cm, 1e-3), 4)

                sps = list(shape_sp.values())
                gm = math.exp(sum(math.log(max(x, 1e-6)) for x in sps) / len(sps))
                worst = min(sps)
                slowest_shape = min(shape_sp.items(), key=lambda kv: kv[1])[0]
                fastest_shape = max(shape_sp.items(), key=lambda kv: kv[1])[0]
                forensics = (
                    f"geomean={gm:.4f}x | worst={slowest_shape}({worst:.4f}x) | best={fastest_shape}({shape_sp[fastest_shape]:.4f}x) "
                    f"| footprint={fp_bytes}B | mca_ipc={ipc_val:.2f} | strategy={classify_strategy_family(candidate_code)}"
                )
                is_fast = bool(gm >= 1.05 and worst >= 0.96)
                return CandidateEvalResult(
                    compile_ok=True,
                    canary_ok=True,
                    zero_ulp_ok=True,
                    budget_ok=True,
                    verified_fast=is_fast,
                    geomean_speedup_x=round(gm, 4),
                    worst_shape_speedup_x=round(worst, 4),
                    shape_speedups=shape_sp,
                    max_ulp=0,
                    footprint_bytes=fp_bytes,
                    ipc=round(ipc_val, 3),
                    forensics_summary=forensics,
                    error=None if is_fast else f"insufficient speedup or shape regression ({forensics})",
                    stage_reached="abba",
                )
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError, ValueError, OSError) as exc:
            return CandidateEvalResult(
                compile_ok=False, canary_ok=False, zero_ulp_ok=False, budget_ok=False,
                verified_fast=False, geomean_speedup_x=0.0, worst_shape_speedup_x=0.0,
                error=f"{type(exc).__name__}: {exc}"[-600:],
                stage_reached="runtime_exception",
            )

    return _evaluate


def build_embedded_c_evaluator(
    *,
    baseline_code: str,
    function_name: str,
    target: str = "esp32c3",
    abi: str = "byte_reduce",
    lang: str = "c11",
) -> Callable[[str], CandidateEvalResult]:
    """Build an embedded cross-target (`esp32c3`, `rpi3`, `rpi4`, `rpi5`) evaluator wrapping `cpu_xray.embedded_targets`."""
    search_roots = []
    if os.environ.get("CPU_XRAY_SRC"):
        search_roots.append(Path(os.environ["CPU_XRAY_SRC"]))
    search_roots.extend(
        [
            Path.home() / "experiments/cpu-xray/src",
            Path.home() / "experiments/metal-xray/src",
            Path("/Users/jasontitus/.gemini/antigravity/brain/e844b897-d8d2-444a-ba94-a4d5b2efbb2f/scratch/metal_xray_ane_checkout/src"),
        ]
    )
    for cand_src in search_roots:
        if (cand_src / "cpu_xray/embedded_targets.py").is_file() and str(cand_src) not in sys.path:
            sys.path.insert(0, str(cand_src))
            break
    from cpu_xray.embedded_targets import emulate_embedded_candidate

    def _evaluate(candidate_code: str) -> CandidateEvalResult:
        try:
            rep = emulate_embedded_candidate(
                baseline_code=baseline_code,
                candidate_code=candidate_code,
                function_name=function_name,
                target=target,
                abi=abi,
                lang=lang,
                verify_modern_host=True,
                min_mca_speedup=1.05,
            )
        except Exception as exc:
            return CandidateEvalResult(
                compile_ok=False, canary_ok=False, zero_ulp_ok=False, budget_ok=False,
                verified_fast=False, geomean_speedup_x=0.0, worst_shape_speedup_x=0.0,
                error=f"{type(exc).__name__}: {exc}", stage_reached="runtime_exception",
            )
        comp_ok = bool(rep.get("compile_ok"))
        bud_ok = bool(rep.get("budget_ok", False))
        can_ok = bool(rep.get("correct", False))
        host_sp = float((rep.get("modern_host") or {}).get("host_wall_speedup_x") or 1.0)
        emb_sp = float(rep.get("speedup_x") or 0.0)
        host_ok = bool(rep.get("modern_host_non_regression_ok", False))
        fp_b = int((rep.get("footprint") or {}).get("text_bytes") or 0) + int((rep.get("footprint") or {}).get("total_sram_l1d_bytes") or 0)
        ipc_v = float(((rep.get("mca") or {}).get("candidate") or {}).get("ipc") or 0.0)
        shapes = {f"target_{target}_emulated": round(emb_sp, 4), "modern_host_native": round(host_sp, 4)}
        worst = min(emb_sp, host_sp) if (comp_ok and can_ok) else 0.0
        forensics = (
            f"target_{target}={emb_sp:.4f}x | modern_host={host_sp:.4f}x | footprint={fp_b}B | mca_ipc={ipc_v:.2f} "
            f"| dyn_insns={(rep.get('qemu') or {}).get('cand_dynamic_insns')}"
        )
        return CandidateEvalResult(
            compile_ok=comp_ok,
            canary_ok=can_ok,
            zero_ulp_ok=can_ok,
            budget_ok=bud_ok and host_ok,
            verified_fast=bool(rep.get("verified_fast") and host_ok),
            geomean_speedup_x=round(emb_sp, 4),
            worst_shape_speedup_x=round(worst, 4),
            shape_speedups=shapes,
            max_ulp=0 if can_ok else 1,
            footprint_bytes=fp_b,
            ipc=round(ipc_v, 3),
            forensics_summary=forensics,
            error=rep.get("error"),
            stage_reached="abba" if (comp_ok and can_ok) else ("canary" if comp_ok else "compile"),
        )

    return _evaluate


def build_custom_cmd_evaluator(eval_cmd: str, *, code_filename: str = "candidate.code") -> Callable[[str], CandidateEvalResult]:
    """Wrap any external JSON-emitting benchmark command (`Sushi` Metal kernel harness, `mlx-serve` kernel test, etc.)."""
    argv = shlex.split(eval_cmd)
    if not argv:
        raise ValueError("--eval-cmd cannot be empty")

    def _evaluate(candidate_code: str) -> CandidateEvalResult:
        try:
            with tempfile.TemporaryDirectory(prefix="xray_evolve_cmd_") as td:
                cpath = Path(td) / code_filename
                cpath.write_text(candidate_code, encoding="utf-8")
                env = {**os.environ, "XRAY_EVOLVE_CANDIDATE_FILE": str(cpath)}
                cp = subprocess.run(argv, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=300)
                lines = [ln.strip() for ln in cp.stdout.splitlines() if ln.strip()]
                if not lines:
                    return CandidateEvalResult(
                        compile_ok=False, canary_ok=False, zero_ulp_ok=False, budget_ok=False,
                        verified_fast=False, geomean_speedup_x=0.0, worst_shape_speedup_x=0.0,
                        error=(cp.stderr or f"eval_cmd exited {cp.returncode} with empty stdout")[-600:],
                    )
                data = json.loads(lines[-1])
                gm = float(data.get("geomean_speedup_x", data.get("speedup_x", 0.0)))
                worst = float(data.get("worst_shape_speedup_x", gm))
                return CandidateEvalResult(
                    compile_ok=bool(data.get("compile_ok", False)),
                    canary_ok=bool(data.get("canary_ok", data.get("correct", False))),
                    zero_ulp_ok=bool(data.get("zero_ulp_ok", int(data.get("max_ulp", 0)) == 0)),
                    budget_ok=bool(data.get("budget_ok", True)),
                    verified_fast=bool(data.get("verified_fast", False)),
                    geomean_speedup_x=round(gm, 4),
                    worst_shape_speedup_x=round(worst, 4),
                    shape_speedups=dict(data.get("shape_speedups") or {}),
                    max_ulp=int(data.get("max_ulp", 0)),
                    footprint_bytes=int(data.get("footprint_bytes", 0)),
                    ipc=float(data.get("ipc", 0.0)),
                    forensics_summary=str(data.get("forensics_summary") or ""),
                    error=data.get("error"),
                    stage_reached=str(data.get("stage_reached") or "abba"),
                )
        except (subprocess.TimeoutExpired, json.JSONDecodeError, ValueError, OSError) as exc:
            return CandidateEvalResult(
                compile_ok=False, canary_ok=False, zero_ulp_ok=False, budget_ok=False,
                verified_fast=False, geomean_speedup_x=0.0, worst_shape_speedup_x=0.0,
                error=f"custom_cmd_error ({type(exc).__name__}): {exc}"[-600:],
                stage_reached="runtime_exception",
            )

    return _evaluate


def make_openai_local_proposer(
    *,
    api_base: str,
    served_model: str | None = None,
    allow_paid_cloud: bool = False,
    max_tokens: int = 4096,
    timeout_s: float = 480.0,
    reasoning_budget_tokens: int | None = 1280,
) -> Callable[[list[dict[str, str]], float], str]:
    """Create a `$0.00` redirect-guarded OpenAI-compatible proposer (`Sushi --serve` or `mlx-serve`)."""
    assert_local_or_lan_endpoint(api_base, allow_paid_cloud=allow_paid_cloud)
    opener = build_zero_spend_url_opener(allow_paid_cloud=allow_paid_cloud)
    resolved_model = served_model
    if not resolved_model:
        with opener.open(api_base.rstrip("/") + "/models", timeout=10.0) as resp:
            items = json.loads(resp.read().decode("utf-8")).get("data") or []
            resolved_model = str(items[0]["id"]) if items else "local-model"

    url = api_base.rstrip("/") + "/chat/completions"

    def _propose(messages: list[dict[str, str]], temperature: float) -> str:
        payload: dict[str, Any] = {
            "model": resolved_model,
            "messages": messages,
            "temperature": round(float(temperature), 3),
            "max_tokens": max_tokens,
        }
        if reasoning_budget_tokens and reasoning_budget_tokens > 0:
            payload["reasoning_budget_tokens"] = int(reasoning_budget_tokens)
        body = json.dumps(payload).encode("utf-8")
        last_err = ""
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
                with opener.open(req, timeout=timeout_s) as r:
                    obj = json.loads(r.read().decode("utf-8"))
                ch = (obj.get("choices") or [{}])[0]
                content = str((ch.get("message") or {}).get("content") or "")
                return extract_fenced_code(content)
            except PermissionError:
                raise
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                time.sleep(1.0 * (attempt + 1))
        raise RuntimeError(f"Local proposer failed against {url}: {last_err}")

    return _propose


class EvolutionaryXRayGrinder:
    """Crash-Resumable Multi-Hour (`k = 16 .. 100+`) 4-Island MAP-Elites Evolutionary Optimizer."""

    def __init__(
        self,
        *,
        work_dir: Path,
        baseline_code: str,
        function_name: str,
        domain: str,
        engine_name: str,
        model_label: str,
        evaluator: Callable[[str], CandidateEvalResult],
        proposer: Callable[[list[dict[str, str]], float], str],
        gate_cfg: PreOptimizationGateConfig,
        baseline_file_path: str | Path | None = None,
        min_worst_shape_x: float = 0.96,
        num_islands: int = 4,
        migrate_every: int = 12,
        enable_turn2_repair: bool = True,
        code_fence_lang: str = "c",
        extra_task_context: str = "",
        seed: int = 20261227,
    ) -> None:
        self.work_dir = Path(work_dir).expanduser().resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.full_baseline_code = baseline_code
        self.file_prefix, self.baseline_fn_code, self.file_suffix = split_target_function_span(baseline_code, function_name)
        self.baseline_file_path = Path(baseline_file_path) if baseline_file_path else None
        self.function_name = function_name
        self.domain = domain
        self.engine_name = engine_name
        self.model_label = model_label
        self.evaluator = evaluator
        self.proposer = proposer
        self.gate_cfg = gate_cfg
        self.require_zero_ulp = bool(gate_cfg.require_zero_ulp or gate_cfg.speculative_or_looped_decoding)
        self.gate_cfg.require_zero_ulp = self.require_zero_ulp
        self.min_worst_shape_x = min_worst_shape_x
        self.archive = IslandMAPElitesArchive(num_islands=num_islands, min_worst_shape_x=min_worst_shape_x, seed=seed)
        self.migrate_every = max(1, migrate_every)
        self.enable_turn2_repair = enable_turn2_repair
        self.code_fence_lang = code_fence_lang
        self.extra_task_context = extra_task_context
        self.rng = random.Random(seed)

        self.db_path = self.work_dir / "evolve_state.db"
        self.jsonl_path = self.work_dir / "evaluations.jsonl"
        self.seen_fingerprints: dict[str, int] = {}
        self.island_recent_failures: list[list[str]] = [[] for _ in range(self.archive.num_islands)]
        self.dedup_hits = 0
        self.next_eval_id = 1
        self._init_db_and_reload()

    def _assemble_full_candidate(self, cand_fn_or_file: str) -> str:
        c = (cand_fn_or_file or "").strip()
        if not c:
            return ""
        if not self.file_prefix and not self.file_suffix:
            return c
        # If the LLM emitted only the target function (not duplicating prefix/suffix), splice into full file context!
        pre_s = self.file_prefix.strip()
        if pre_s and pre_s[: min(64, len(pre_s))] in c:
            return c
        return f"{self.file_prefix}{c}\n{self.file_suffix}"

    def _is_archive_eligible(
        self,
        *,
        compile_ok: bool,
        canary_ok: bool,
        zero_ulp_ok: bool,
        budget_ok: bool,
        worst_shape_speedup_x: float,
        shape_count: int,
    ) -> bool:
        if not (compile_ok and canary_ok and budget_ok):
            return False
        if self.require_zero_ulp and not zero_ulp_ok:
            return False
        if worst_shape_speedup_x + 1e-6 < self.min_worst_shape_x:
            return False
        if self.domain not in ("embedded",) and shape_count > 0 and shape_count < min(3, self.gate_cfg.production_shapes_count):
            return False
        return True

    def _connect_db(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _seed_baseline_across_all_islands(self, footprint_bytes: int = 0, ipc: float = 0.0, shapes: dict[str, float] | None = None) -> None:
        base_sha = canonicalize_code_fingerprint(self.full_baseline_code)
        self.seen_fingerprints.setdefault(base_sha, 0)
        cell_k = self.archive.make_cell_key(footprint_bytes, self.baseline_fn_code)
        for idx in range(self.archive.num_islands):
            self.archive.insert(
                EliteRecord(
                    eval_id=0,
                    code_sha256=base_sha,
                    island_idx=idx,
                    cell_key=cell_k,
                    generation=0,
                    operator="baseline_seed",
                    geomean_speedup_x=1.0,
                    worst_shape_speedup_x=1.0,
                    footprint_bytes=footprint_bytes,
                    ipc=ipc,
                    code=self.baseline_fn_code,
                    shape_speedups=dict(shapes or {}),
                    forensics_summary="baseline=1.0000x across all production shapes",
                )
            )

    def _init_db_and_reload(self) -> None:
        with self._connect_db() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS evaluations (
                    eval_id INTEGER PRIMARY KEY,
                    ts REAL NOT NULL,
                    code_sha256 TEXT NOT NULL,
                    island_idx INTEGER NOT NULL,
                    generation INTEGER NOT NULL,
                    operator TEXT NOT NULL,
                    compile_ok INTEGER NOT NULL,
                    canary_ok INTEGER NOT NULL,
                    zero_ulp_ok INTEGER NOT NULL,
                    budget_ok INTEGER NOT NULL,
                    verified_fast INTEGER NOT NULL,
                    geomean_speedup_x REAL NOT NULL,
                    worst_shape_speedup_x REAL NOT NULL,
                    footprint_bytes INTEGER NOT NULL,
                    ipc REAL NOT NULL,
                    cell_key TEXT NOT NULL,
                    shape_speedups_json TEXT NOT NULL,
                    forensics_summary TEXT NOT NULL,
                    error TEXT,
                    code TEXT NOT NULL
                )
                """
            )
            rows = conn.execute(
                "SELECT eval_id, code_sha256, island_idx, generation, operator, compile_ok, canary_ok, zero_ulp_ok, "
                "budget_ok, verified_fast, geomean_speedup_x, worst_shape_speedup_x, footprint_bytes, ipc, cell_key, "
                "shape_speedups_json, forensics_summary, error, code FROM evaluations ORDER BY eval_id ASC"
            ).fetchall()

        if rows:
            self._seed_baseline_across_all_islands()

        for r in rows:
            eid = int(r[0])
            sha = str(r[1])
            isl = int(r[2]) % self.archive.num_islands
            self.seen_fingerprints[sha] = eid
            if eid >= 1:
                self.next_eval_id = max(self.next_eval_id, eid + 1)
            shapes = json.loads(str(r[15]) or "{}")
            if eid == 0:
                self._seed_baseline_across_all_islands(int(r[12]), float(r[13]), shapes)
                continue
            if self._is_archive_eligible(
                compile_ok=bool(r[5]),
                canary_ok=bool(r[6]),
                zero_ulp_ok=bool(r[7]),
                budget_ok=bool(r[8]),
                worst_shape_speedup_x=float(r[11]),
                shape_count=len(shapes),
            ):
                self.archive.insert(
                    EliteRecord(
                        eval_id=eid,
                        code_sha256=sha,
                        island_idx=isl,
                        cell_key=str(r[14]),
                        generation=int(r[3]),
                        operator=str(r[4]),
                        geomean_speedup_x=float(r[10]),
                        worst_shape_speedup_x=float(r[11]),
                        footprint_bytes=int(r[12]),
                        ipc=float(r[13]),
                        code=str(r[18]),
                        shape_speedups=shapes,
                        forensics_summary=str(r[16]),
                    )
                )
            elif r[17]:
                self._remember_failure(isl, str(r[4]), str(r[17]))

    def _remember_failure(self, island_idx: int, operator: str, err: str) -> None:
        bucket = self.island_recent_failures[island_idx % self.archive.num_islands]
        short = (err or "failed").splitlines()[0][:140]
        bucket.append(f"{operator}: {short}")
        if len(bucket) > 3:
            del bucket[:-3]

    def _record_evaluation(
        self,
        *,
        eval_id_override: int | None = None,
        fn_code: str,
        code_sha: str,
        island_idx: int,
        generation: int,
        operator: str,
        res: CandidateEvalResult,
    ) -> int:
        if eval_id_override is not None:
            eid = eval_id_override
        else:
            eid = self.next_eval_id
            self.next_eval_id += 1
        self.seen_fingerprints[code_sha] = eid
        cell_key = self.archive.make_cell_key(res.footprint_bytes, fn_code)
        now = time.time()

        with self._connect_db() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO evaluations (
                    eval_id, ts, code_sha256, island_idx, generation, operator,
                    compile_ok, canary_ok, zero_ulp_ok, budget_ok, verified_fast,
                    geomean_speedup_x, worst_shape_speedup_x, footprint_bytes, ipc,
                    cell_key, shape_speedups_json, forensics_summary, error, code
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    eid, now, code_sha, island_idx, generation, operator,
                    int(res.compile_ok), int(res.canary_ok), int(res.zero_ulp_ok), int(res.budget_ok), int(res.verified_fast),
                    res.geomean_speedup_x, res.worst_shape_speedup_x, res.footprint_bytes, res.ipc,
                    cell_key, json.dumps(res.shape_speedups, sort_keys=True), res.forensics_summary, res.error, fn_code,
                ),
            )

        jrow = {
            "eval_id": eid,
            "ts": now,
            "code_sha256": code_sha,
            "island_idx": island_idx,
            "generation": generation,
            "operator": operator,
            "cell_key": cell_key,
            **asdict(res),
        }
        with self.jsonl_path.open("a", encoding="utf-8") as jf:
            jf.write(json.dumps(jrow, sort_keys=True) + "\n")
            jf.flush()
            os.fsync(jf.fileno())

        if eid >= 1:
            if self._is_archive_eligible(
                compile_ok=res.compile_ok,
                canary_ok=res.canary_ok,
                zero_ulp_ok=res.zero_ulp_ok,
                budget_ok=res.budget_ok,
                worst_shape_speedup_x=res.worst_shape_speedup_x,
                shape_count=len(res.shape_speedups),
            ):
                self.archive.insert(
                    EliteRecord(
                        eval_id=eid,
                        code_sha256=code_sha,
                        island_idx=island_idx,
                        cell_key=cell_key,
                        generation=generation,
                        operator=operator,
                        geomean_speedup_x=res.geomean_speedup_x,
                        worst_shape_speedup_x=res.worst_shape_speedup_x,
                        footprint_bytes=res.footprint_bytes,
                        ipc=res.ipc,
                        code=fn_code,
                        shape_speedups=dict(res.shape_speedups),
                        forensics_summary=res.forensics_summary,
                    )
                )
            elif res.error:
                self._remember_failure(island_idx, operator, res.error)
        return eid

    def _build_mutation_messages(
        self, island_idx: int, parent: EliteRecord | None, *, dup_streak: int = 0
    ) -> tuple[list[dict[str, str]], str]:
        iprof = ISLAND_PROFILES[island_idx % len(ISLAND_PROFILES)]
        sys_msg = (
            f"You are an autonomous X-Ray evolutionary performance engineer (`domain={self.domain}`). "
            f"You are operating on Island `{iprof['id']}` ({iprof['name']}): {iprof['directive']} "
            "Preserve 100% bit-exact parity across all prime/odd tail lengths and unaligned pointers, "
            f"and never regress large/streaming shapes (`worst_shape_speedup_x >= {self.min_worst_shape_x:.2f}x`). "
            f"Emit ONE self-contained ```{self.code_fence_lang} fenced code block defining `{self.function_name}`."
        )

        neg_ledger = ""
        recent_f = self.island_recent_failures[island_idx % self.archive.num_islands]
        if recent_f:
            neg_ledger = "Avoid repeating recent failed directions on this island:\n" + "\n".join(f"- {x}" for x in recent_f) + "\n"
        if dup_streak >= 2:
            neg_ledger += (
                f"NOVELTY MANDATE (`dup_streak={dup_streak}`): Your last {dup_streak} drafts duplicated already-tested code! "
                "Explore a genuinely different algorithmic structure (different vector width, unroll factor, LUT/SWAR decomposition, or memory schedule).\n"
            )

        file_ctx = ""
        if self.file_prefix.strip():
            file_ctx = f"Read-only surrounding file header/context (do NOT duplicate unchanged outer functions):\n```{self.code_fence_lang}\n{self.file_prefix.strip()[:2400]}\n```\n\n"

        pair = self.archive.sample_crossover_pair(island_idx)
        use_crossover = pair is not None and (
            (island_idx % len(ISLAND_PROFILES) == 3) or (self.rng.random() < 0.25)
        )
        if use_crossover and pair is not None:
            p1, p2 = pair
            user_msg = (
                f"Synthesize a faster offspring for `{self.function_name}` by crossing two verified MAP-Elites parents:\n\n"
                f"{self.extra_task_context}\n{file_ctx}{neg_ledger}\n"
                f"--- Parent A (`{p1.cell_key}`, `{p1.geomean_speedup_x:.4f}x` geomean, `{p1.forensics_summary}`) ---\n"
                f"```{self.code_fence_lang}\n{p1.code.strip()}\n```\n\n"
                f"--- Parent B (`{p2.cell_key}`, `{p2.geomean_speedup_x:.4f}x` geomean, `{p2.forensics_summary}`) ---\n"
                f"```{self.code_fence_lang}\n{p2.code.strip()}\n```\n\n"
                "Combine their strongest orthogonal mechanisms to beat BOTH parents across every shape."
            )
            return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}], "crossover_2parent"

        base_ref = parent.code if parent is not None else self.baseline_fn_code
        forensics_line = (
            f"Current parent telemetry (`{parent.cell_key}`): `{parent.forensics_summary}`\n"
            f"Per-shape speedups: `{json.dumps(parent.shape_speedups)}`\n"
            if parent is not None
            else "Starting from unoptimized baseline (`1.0000x`).\n"
        )
        user_msg = (
            f"Mutate and accelerate `{self.function_name}` on `{iprof['name']}`.\n"
            f"{self.extra_task_context}\n{file_ctx}{forensics_line}{neg_ledger}\n"
            f"Target directive: {iprof['directive']}\n"
            "Attack the slowest shape shown in telemetry while keeping all fast shapes fast!\n\n"
            f"Parent implementation:\n```{self.code_fence_lang}\n{base_ref.strip()}\n```"
        )
        op_name = f"mutate_{iprof['id']}" if parent is not None else f"seed_{iprof['id']}"
        return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}], op_name

    def _build_repair_messages(
        self, base_msgs: list[dict[str, str]], draft_code: str, res: CandidateEvalResult
    ) -> list[dict[str, str]]:
        repair_user = (
            f"Your candidate for `{self.function_name}` failed at stage `{res.stage_reached}`:\n"
            f"- compile_ok: `{res.compile_ok}`\n"
            f"- canary_ok: `{res.canary_ok}`\n"
            f"- zero_ulp_ok: `{res.zero_ulp_ok}` (require_zero_ulp=`{self.require_zero_ulp}`)\n"
            f"- budget_ok: `{res.budget_ok}`\n"
            f"- diagnostic: `{res.error}`\n\n"
            f"Fix the exact issue without reverting your optimization strategy, and emit ONE corrected ```{self.code_fence_lang} fenced block."
        )
        return [
            *base_msgs,
            {"role": "assistant", "content": f"```{self.code_fence_lang}\n{draft_code.strip()[:20000]}\n```"},
            {"role": "user", "content": repair_user},
        ]

    def run(self, *, max_evals: int = 32, budget_hours: float = 8.0) -> dict[str, Any]:
        gate_rep = verify_five_pre_optimization_gates(self.gate_cfg)
        self.require_zero_ulp = gate_rep.require_zero_ulp
        self.gate_cfg.require_zero_ulp = gate_rep.require_zero_ulp
        (self.work_dir / "gate0_report.json").write_text(json.dumps(asdict(gate_rep), indent=2) + "\n", encoding="utf-8")
        if not gate_rep.passed:
            return {
                "ok": False,
                "status": "blocked_by_pre_optimization_gate",
                "gate_report": asdict(gate_rep),
            }

        t_start = time.time()
        deadline = t_start + max(1.0, budget_hours * 3600.0)

        # Seed baseline at `eval_id = 0` (pinned to 1.0x across ALL islands) so `max_evals` counts 100% real candidate evaluations!
        base_sha = canonicalize_code_fingerprint(self.full_baseline_code)
        if 0 not in self.seen_fingerprints.values():
            base_res = self.evaluator(self.full_baseline_code)
            pinned_shapes = {k: 1.0 for k in (base_res.shape_speedups or {"baseline": 1.0})}
            pinned_base = CandidateEvalResult(
                compile_ok=base_res.compile_ok,
                canary_ok=base_res.canary_ok,
                zero_ulp_ok=base_res.zero_ulp_ok,
                budget_ok=base_res.budget_ok,
                verified_fast=True,
                geomean_speedup_x=1.0,
                worst_shape_speedup_x=1.0,
                shape_speedups=pinned_shapes,
                max_ulp=0,
                footprint_bytes=base_res.footprint_bytes,
                ipc=base_res.ipc,
                forensics_summary="baseline=1.0000x across all production shapes",
                stage_reached="abba",
            )
            self._record_evaluation(
                eval_id_override=0,
                fn_code=self.baseline_fn_code,
                code_sha=base_sha,
                island_idx=0,
                generation=0,
                operator="baseline_seed",
                res=pinned_base,
            )
            self._seed_baseline_across_all_islands(base_res.footprint_bytes, base_res.ipc, pinned_shapes)

        temps = (0.20, 0.40, 0.60, 0.80)
        migrations_total = 0
        completed_before = self.next_eval_id - 1
        next_migrate_at = ((completed_before // self.migrate_every) + 1) * self.migrate_every

        attempt_idx = completed_before
        consecutive_dup_misses = 0
        consecutive_proposer_errors = 0
        max_dup_misses = max(12, 3 * self.archive.num_islands)
        run_status = "completed"

        while (self.next_eval_id - 1) < max_evals and time.time() < deadline:
            island_idx = attempt_idx % self.archive.num_islands
            generation = attempt_idx // self.archive.num_islands + 1
            temp = temps[attempt_idx % len(temps)]
            attempt_idx += 1

            parent = self.archive.sample_parent(island_idx)
            msgs, op_name = self._build_mutation_messages(island_idx, parent, dup_streak=consecutive_dup_misses)

            try:
                cand_fn = self.proposer(msgs, temp)
                consecutive_proposer_errors = 0
            except PermissionError:
                raise
            except Exception as exc:
                consecutive_proposer_errors += 1
                self._remember_failure(island_idx, op_name, f"proposer_error: {exc}")
                if consecutive_proposer_errors >= 6:
                    run_status = "stopped_proposer_unreachable"
                    break
                continue

            full_cand = self._assemble_full_candidate(cand_fn)
            cand_sha = canonicalize_code_fingerprint(full_cand) if full_cand else ""
            if not cand_fn.strip() or cand_sha in self.seen_fingerprints:
                self.dedup_hits += 1
                try:
                    cand_fn = self.proposer(msgs, min(0.95, temp + 0.25))
                except PermissionError:
                    raise
                except Exception:
                    cand_fn = ""
                full_cand = self._assemble_full_candidate(cand_fn)
                cand_sha = canonicalize_code_fingerprint(full_cand) if full_cand else ""
                if not cand_fn.strip() or cand_sha in self.seen_fingerprints:
                    self.dedup_hits += 1
                    consecutive_dup_misses += 1
                    if consecutive_dup_misses >= max_dup_misses:
                        run_status = "converged_duplicate_saturation"
                        break
                    continue

            consecutive_dup_misses = 0
            res = self.evaluator(full_cand)
            self._record_evaluation(
                fn_code=cand_fn,
                code_sha=cand_sha,
                island_idx=island_idx,
                generation=generation,
                operator=op_name,
                res=res,
            )

            zero_ok = res.zero_ulp_ok if self.require_zero_ulp else True
            needs_repair = not (res.compile_ok and res.canary_ok and res.budget_ok and zero_ok)
            if (
                self.enable_turn2_repair
                and needs_repair
                and len(cand_fn) <= 20000
                and (self.next_eval_id - 1) < max_evals
                and time.time() < deadline
            ):
                rep_msgs = self._build_repair_messages(msgs, cand_fn, res)
                try:
                    rep_fn = self.proposer(rep_msgs, 0.15)
                except PermissionError:
                    raise
                except Exception:
                    rep_fn = ""
                full_rep = self._assemble_full_candidate(rep_fn)
                rep_sha = canonicalize_code_fingerprint(full_rep) if full_rep else ""
                if rep_fn.strip() and rep_sha not in self.seen_fingerprints:
                    rep_res = self.evaluator(full_rep)
                    self._record_evaluation(
                        fn_code=rep_fn,
                        code_sha=rep_sha,
                        island_idx=island_idx,
                        generation=generation,
                        operator=f"{op_name}_turn2_repair",
                        res=rep_res,
                    )

            while (self.next_eval_id - 1) >= next_migrate_at:
                migrations_total += self.archive.migrate_ring()
                next_migrate_at += self.migrate_every

        return self._emit_artifacts(
            gate_rep=gate_rep,
            wall_sec=time.time() - t_start,
            migrations_total=migrations_total,
            run_status=run_status,
        )

    def _emit_artifacts(
        self, *, gate_rep: GateCheckReport, wall_sec: float, migrations_total: int, run_status: str = "completed"
    ) -> dict[str, Any]:
        elites = self.archive.all_unique_elites()
        champ = self.archive.best_overall
        champ_fn = champ.code if champ is not None else self.baseline_fn_code
        champ_full = self._assemble_full_candidate(champ_fn) if champ is not None else self.full_baseline_code
        champ_sp = champ.geomean_speedup_x if champ is not None else 1.0

        if self.baseline_file_path is not None:
            ext = self.baseline_file_path.suffix.lstrip(".") or ("metal" if self.domain == "metal" else "c")
            rel_name = self.baseline_file_path.name
        else:
            ext = "metal" if self.domain == "metal" else "c"
            rel_name = f"{self.function_name}.{ext}"

        champ_file = self.work_dir / f"champion.{ext}"
        champ_file.write_text(champ_full.rstrip() + "\n", encoding="utf-8")

        diff_lines = list(
            difflib.unified_diff(
                (self.full_baseline_code.rstrip() + "\n").splitlines(keepends=True),
                (champ_full.rstrip() + "\n").splitlines(keepends=True),
                fromfile=f"a/{rel_name}",
                tofile=f"b/{rel_name}",
            )
        )
        patch_file = self.work_dir / "champion.patch"
        patch_file.write_text("".join(diff_lines), encoding="utf-8")

        frontier = [
            {
                "eval_id": e.eval_id,
                "cell_key": e.cell_key,
                "island_idx": e.island_idx,
                "generation": e.generation,
                "operator": e.operator,
                "geomean_speedup_x": e.geomean_speedup_x,
                "worst_shape_speedup_x": e.worst_shape_speedup_x,
                "footprint_bytes": e.footprint_bytes,
                "ipc": e.ipc,
                "shape_speedups": e.shape_speedups,
                "forensics_summary": e.forensics_summary,
            }
            for e in elites
        ]
        frontier_p = self.work_dir / "pareto_frontier.json"
        frontier_p.write_text(json.dumps(frontier, indent=2) + "\n", encoding="utf-8")

        host_hw = f"{platform.system()} {platform.machine()} ({platform.processor() or 'Apple Silicon'})"
        est_e2e_x = 1.0 / max((1.0 - gate_rep.amdahl_share) + gate_rep.amdahl_share / max(champ_sp, 1e-6), 1e-6)
        evals_done = self.next_eval_id - 1

        md_lines = [
            f"# Overnight `xray-evolve` Report — `{self.function_name}`",
            "",
            f"- **Status:** `{run_status}`",
            f"- **Inference Engine & Model:** `{self.engine_name}` — `{self.model_label}` (`$0.00` local)",
            f"- **Target Domain & Timing Hardware:** `{self.domain}` measured on `{host_hw}`",
            f"- **Candidate Evaluations Completed:** `{evals_done}` (`dedup_hits={self.dedup_hits}`, `ring_migrations={migrations_total}`, `wall_sec={wall_sec:.1f}s`)",
            f"- **Champion Multi-Shape Geomean Speedup:** **`{champ_sp:.4f}x`** (worst shape: `{(champ.worst_shape_speedup_x if champ else 1.0):.4f}x`)",
            f"- **Projected End-to-End Speedup (Amdahl share `{gate_rep.amdahl_share * 100:.2f}%`):** **`{est_e2e_x:.4f}x`** (theoretical max ceiling `{gate_rep.theoretical_max_e2e_speedup_x:.4f}x`)",
            f"- **Ready-to-Apply Patch:** `{patch_file}`",
            "",
            "## MAP-Elites Archive Frontier",
            "",
            "| Eval # | MAP-Elites Cell | Island | Operator | Geomean Speedup | Worst-Shape Speedup | Footprint | IPC |",
            "|---:|---|---:|---|---:|---:|---:|---:|",
        ]
        for f_row in frontier[:12]:
            md_lines.append(
                f"| {f_row['eval_id']} | `{f_row['cell_key']}` | {f_row['island_idx']} | `{f_row['operator']}` | "
                f"**{f_row['geomean_speedup_x']:.4f}x** | {f_row['worst_shape_speedup_x']:.4f}x | {f_row['footprint_bytes']} B | {f_row['ipc']:.2f} |"
            )
        report_md_p = self.work_dir / "MORNING_REPORT.md"
        report_md_p.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

        summary = {
            "ok": True,
            "status": run_status,
            "function_name": self.function_name,
            "engine": self.engine_name,
            "model": self.model_label,
            "domain": self.domain,
            "timing_hardware": host_hw,
            "evaluations_completed": evals_done,
            "dedup_hits": self.dedup_hits,
            "ring_migrations": migrations_total,
            "wall_sec": round(wall_sec, 2),
            "champion_geomean_speedup_x": round(champ_sp, 4),
            "champion_worst_shape_speedup_x": round(champ.worst_shape_speedup_x if champ else 1.0, 4),
            "champion_shape_speedups": champ.shape_speedups if champ else {},
            "projected_e2e_speedup_x": round(est_e2e_x, 4),
            "archive_unique_elites": len(elites),
            "champion_file": str(champ_file),
            "patch_file": str(patch_file),
            "morning_report_md": str(report_md_p),
            "pareto_frontier_json": str(frontier_p),
        }
        (self.work_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return summary
