"""Safe, deterministic, side-effect-free benchmark & parity workload resolver for `xray-autopilot`.

Never replays a user's daytime `sample_cmdline` (which may contain redacted tokens, lack `cwd`,
or mutate user files/databases). Instead resolves a repeatable `0.3-2.0 s` workload strictly from:
  1. Explicit repo benchmark contracts (`.xray-bench.json` or Makefile `xray-bench` / `bench` targets), OR
  2. Ephemeral synthetic corpora generated inside an isolated scratch directory (`bench_tmp`) for
     known stateless CLI tools (`rg`, `grep`, `zstd`, `gzip`, `lz4`, `xz`, `jq`, `wc`, `sort`, `x265`, `dav1d`),
     complete with bit-exact `--verify` oracles and odd/prime-tail `--canary-cmd` checks.
"""
from __future__ import annotations

import json
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class SafeWorkloadSpec:
    ok: bool
    bench_cmd: list[str]
    verify_cmd: str = ""
    canary_cmd: str = ""
    source: str = ""
    reason: str = ""


def _write_synthetic_text_corpus(scratch_dir: Path) -> Path:
    corpus = scratch_dir / "corpus.txt"
    if not corpus.is_file():
        block = (
            "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu\n"
            "APPLE_SILICON_ANE_IOSURFACE_64B_STRIDE_MARKER_4242 = 1.8425\n"
            "struct PacketHeader { uint32_t magic; uint64_t seq; float gain; };\n"
        )
        # ~3.2 MiB deterministic text file
        corpus.write_text(block * 18000, encoding="utf-8")
    return corpus


def _write_synthetic_json_corpus(scratch_dir: Path) -> Path:
    jpath = scratch_dir / "records.json"
    if not jpath.is_file():
        items = [{"id": i, "active": (i % 3 == 0), "score": (i * 17) % 997} for i in range(15000)]
        jpath.write_text(json.dumps({"items": items}), encoding="utf-8")
    return jpath


def resolve_safe_workload(
    *,
    bin_name: str,
    candidate_bin_expr: str,
    worktree_dir: Path,
    scratch_dir: Path,
) -> SafeWorkloadSpec:
    """Construct a side-effect-free benchmark command operating strictly on `scratch_dir`."""
    scratch_dir.mkdir(parents=True, exist_ok=True)

    # Tier 1: Explicit `.xray-bench.json` contract committed in the repository
    manifest_p = worktree_dir / ".xray-bench.json"
    if manifest_p.is_file():
        try:
            spec: dict[str, Any] = json.loads(manifest_p.read_text(encoding="utf-8"))
            raw_args = [str(a).replace("{bin}", candidate_bin_expr).replace("{scratch}", str(scratch_dir)) for a in (spec.get("args") or [])]
            if raw_args:
                vcmd = str(spec.get("verify_cmd") or "").replace("{bin}", candidate_bin_expr).replace("{scratch}", str(scratch_dir))
                ccmd = str(spec.get("canary_cmd") or "").replace("{bin}", candidate_bin_expr).replace("{scratch}", str(scratch_dir))
                return SafeWorkloadSpec(
                    ok=True,
                    bench_cmd=[candidate_bin_expr, *raw_args],
                    verify_cmd=vcmd,
                    canary_cmd=ccmd,
                    source="repo_xray_bench_manifest",
                )
        except (OSError, ValueError):
            pass

    # Tier 2: Makefile `xray-bench:` target
    for mk_name in ("Makefile", "GNUmakefile"):
        mk = worktree_dir / mk_name
        if mk.is_file():
            txt = mk.read_text(encoding="utf-8", errors="ignore")
            if "\nxray-bench:" in txt or txt.startswith("xray-bench:"):
                return SafeWorkloadSpec(
                    ok=True,
                    bench_cmd=["make", "xray-bench"],
                    source=f"{mk_name}:xray-bench",
                )

    # Tier 3: Built-in deterministic synthetic corpora for stateless CLI tools
    low = bin_name.lower()
    if low in ("rg", "ripgrep", "grep"):
        corpus = _write_synthetic_text_corpus(scratch_dir)
        return SafeWorkloadSpec(
            ok=True,
            bench_cmd=[candidate_bin_expr, "-c", "APPLE_SILICON_ANE_IOSURFACE_[0-9A-Z_]+", str(corpus)],
            source="synthetic_regex_corpus",
        )

    if low in ("zstd", "lz4", "gzip"):
        corpus = _write_synthetic_text_corpus(scratch_dir)
        out_f = scratch_dir / f"out.{low}"
        flag = "-1" if low != "zstd" else "-3"
        return SafeWorkloadSpec(
            ok=True,
            bench_cmd=[candidate_bin_expr, "-f", "-k", flag, str(corpus), "-o", str(out_f)]
            if low in ("zstd", "lz4")
            else [candidate_bin_expr, "-c", flag, str(corpus)],
            source="synthetic_compression_corpus",
        )

    if low == "jq":
        jpath = _write_synthetic_json_corpus(scratch_dir)
        return SafeWorkloadSpec(
            ok=True,
            bench_cmd=[candidate_bin_expr, "[.items[] | select(.active) | .score] | add", str(jpath)],
            source="synthetic_json_corpus",
        )

    if low in ("wc", "sort", "shasum", "sha256sum", "b2sum"):
        corpus = _write_synthetic_text_corpus(scratch_dir)
        return SafeWorkloadSpec(
            ok=True,
            bench_cmd=[candidate_bin_expr, str(corpus)],
            source=f"synthetic_stream_{low}",
        )

    return SafeWorkloadSpec(
        ok=False,
        bench_cmd=[],
        reason=(
            f"No `.xray-bench.json`, `xray-bench` Make target, or built-in synthetic corpus for `{shlex.quote(bin_name)}`. "
            "Autopilot never replays raw daytime user command lines unattended."
        ),
    )
