#!/usr/bin/env python3
"""Gate-5 Upstream PR Collision Check & Exact Source Extraction for `Sushi` `ThreadGroupTooLarge`
(`sushi_m5_gdp_step1` / `sushi_m5_gdp_step_trace_fused` on `Apple7/8` `M1/M2`)."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
from typing import Any


def inspect_sushi_gdp_bug(out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    srepo = Path.home() / "experiments/sushi"
    fetch = subprocess.run(
        ["git", "-C", str(srepo), "fetch", "origin", "--prune"],
        capture_output=True, text=True, timeout=60,
    )
    head_log = subprocess.run(
        ["git", "-C", str(srepo), "log", "origin/main", "-n", "12", "--oneline"],
        capture_output=True, text=True, check=True, timeout=20,
    ).stdout.strip().splitlines()

    gh_prs: list[Any] = []
    gh_err = ""
    gh_cp = subprocess.run(
        ["gh", "pr", "list", "--repo", "beamivalice/sushi", "--state", "open", "--limit", "30", "--json", "number,title,headRefName,author"],
        capture_output=True, text=True, timeout=30,
    )
    if gh_cp.returncode == 0:
        gh_prs = json.loads(gh_cp.stdout)
    else:
        gh_err = gh_cp.stderr.strip()

    hits = subprocess.run(
        ["git", "-C", str(srepo), "grep", "-n", "sushi_m5_gdp_step", "origin/main"],
        capture_output=True, text=True, timeout=30,
    ).stdout.strip().splitlines()

    files_seen: list[str] = []
    for h in hits:
        # format: origin/main:path/to/file:line:content
        parts = h.split(":", 3)
        if len(parts) >= 3:
            fp = parts[1]
            if fp not in files_seen:
                files_seen.append(fp)

    extracted: dict[str, str] = {}
    for fp in files_seen[:8]:
        content = subprocess.run(
            ["git", "-C", str(srepo), "show", f"origin/main:{fp}"],
            capture_output=True, text=True, check=True, timeout=20,
        ).stdout
        dst = out_dir / fp.replace("/", "__")
        dst.write_text(content, encoding="utf-8")
        extracted[fp] = str(dst)

    # Also grep for ThreadGroupTooLarge in origin/main to see where Cooler/MLX/Sushi throws/catches it!
    tg_hits = subprocess.run(
        ["git", "-C", str(srepo), "grep", "-n", "ThreadGroupTooLarge", "origin/main"],
        capture_output=True, text=True, timeout=30,
    ).stdout.strip().splitlines()
    for h in tg_hits[:6]:
        parts = h.split(":", 3)
        if len(parts) >= 3:
            fp = parts[1]
            if fp not in extracted:
                content = subprocess.run(
                    ["git", "-C", str(srepo), "show", f"origin/main:{fp}"],
                    capture_output=True, text=True, check=True, timeout=20,
                ).stdout
                dst = out_dir / fp.replace("/", "__")
                dst.write_text(content, encoding="utf-8")
                extracted[fp] = str(dst)

    rep = {
        "ok": True,
        "fetch_rc": fetch.returncode,
        "origin_main_recent": head_log,
        "open_prs_count": len(gh_prs),
        "open_prs_matching_gdp_or_m5": [
            pr for pr in gh_prs
            if any(w in (str(pr.get("title", "")) + " " + str(pr.get("headRefName", ""))).lower()
                   for w in ("gdp", "mistral", "threadgroup", "m5_", "apple7", "apple8", "m2", "m1"))
        ],
        "open_prs_sample": gh_prs[:12],
        "gh_error": gh_err,
        "gdp_grep_hits": hits,
        "threadgroup_too_large_hits": tg_hits,
        "extracted_files": extracted,
    }
    (out_dir / "audit_summary.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    return rep
