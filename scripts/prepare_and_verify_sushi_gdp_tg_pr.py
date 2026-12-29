#!/usr/bin/env python3
"""Isolated worktree setup, TDD Red->Green verification, live HTTP serving verification
on `64 GB Apple M2 Max` (`Apple8`) + cross-chip `128 GB Apple M5 Max` (`Apple10`) GPU test,
and PR submission helper for fixing `ThreadGroupTooLarge` on `Sushi` (`beamivalice/sushi`)."""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path
import plistlib
import shutil
import subprocess
import time
from typing import Any
import urllib.request


def _metal_env() -> dict[str, str]:
    env = os.environ.copy()
    env["DEVELOPER_DIR"] = "/Applications/Xcode.app/Contents/Developer"
    subprocess.run(
        ["xcrun", "-sdk", "macosx", "metal", "--version"],
        env=env, capture_output=True, text=True, check=False, timeout=30,
    )
    plists = sorted(
        glob.glob(
            "/private/var/run/com.apple.security.cryptexd/mnt/com.apple.MobileAsset.MetalToolchain-*/Metal.xctoolchain/ToolchainInfo.plist"
        )
    )
    if plists:
        tc_id = plistlib.loads(Path(plists[-1]).read_bytes()).get("Identifier", "")
        if tc_id:
            env["TOOLCHAINS"] = f"{tc_id} com.apple.dt.toolchain.XcodeDefault"
    return env


def _pick_zig(wt_dir: Path, srepo: Path) -> str:
    tc_src = srepo / ".zig-toolchain"
    tc_dst = wt_dir / ".zig-toolchain"
    if tc_src.exists() and not tc_dst.exists():
        os.symlink(str(tc_src), str(tc_dst))
    tc_zig = wt_dir / ".zig-toolchain/zig"
    if tc_zig.is_file() and os.access(str(tc_zig), os.X_OK):
        return str(tc_zig)
    return shutil.which("zig") or "/opt/homebrew/bin/zig"


def _find_local_mistral5_pack() -> str:
    candidates = [
        Path.home() / ".sushi/models/beamster--NemoChonk-Nano-95B-A7B-Preview-Sushi",
        Path.home() / ".sushi/models/NemoChonk-Nano-95B-A7B-Preview-Sushi",
        Path.home() / ".cache/huggingface/hub/models--beamster--NemoChonk-Nano-95B-A7B-Preview-Sushi",
    ]
    sushi_models = Path.home() / ".sushi/models"
    if sushi_models.is_dir():
        for child in sorted(sushi_models.iterdir()):
            if "nemochonk-nano" in child.name.lower() or "mistral5" in child.name.lower():
                if (child / "params.json").is_file() or any(child.glob("*/params.json")):
                    candidates.insert(0, child)
    for c in candidates:
        if (c / "params.json").is_file():
            return str(c)
        snaps = sorted(c.glob("snapshots/*/params.json"))
        if snaps:
            return str(snaps[-1].parent)
    for p in Path.home().glob(".sushi/**/params.json"):
        if "nano" in str(p).lower():
            return str(p.parent)
    return ""


def run_step(step: str, scratch_dir: Path, m5_host: str) -> dict[str, Any]:
    srepo = Path.home() / "experiments/sushi"
    wt_dir = scratch_dir / "sushi_pr_worktree"
    out_dir = scratch_dir / "sushi_gdp_fix"
    out_dir.mkdir(parents=True, exist_ok=True)
    menv = _metal_env()

    if step == "setup":
        remotes = subprocess.run(
            ["git", "-C", str(srepo), "remote", "-v"],
            capture_output=True, text=True, check=True, timeout=15,
        ).stdout.strip().splitlines()
        subprocess.run(
            ["git", "-C", str(srepo), "fetch", "origin", "main"],
            capture_output=True, text=True, check=True, timeout=60,
        )
        origin_head = subprocess.run(
            ["git", "-C", str(srepo), "rev-parse", "origin/main"],
            capture_output=True, text=True, check=True, timeout=15,
        ).stdout.strip()
        if wt_dir.exists():
            subprocess.run(
                ["git", "-C", str(srepo), "worktree", "remove", "--force", str(wt_dir)],
                capture_output=True, text=True, check=False, timeout=30,
            )
            if wt_dir.exists():
                shutil.rmtree(wt_dir, ignore_errors=True)
        subprocess.run(
            ["git", "-C", str(srepo), "worktree", "prune"],
            capture_output=True, text=True, check=False, timeout=15,
        )
        subprocess.run(
            [
                "git", "-C", str(srepo), "worktree", "add",
                "-B", "fix/mistral5-gdp-tg-cap",
                str(wt_dir),
                "origin/main",
            ],
            capture_output=True, text=True, check=True, timeout=60,
        )
        zig_bin = _pick_zig(wt_dir, srepo)
        zig_ver = subprocess.run(
            [zig_bin, "version"],
            capture_output=True, text=True, check=False, timeout=15,
        ).stdout.strip()
        rep = {
            "ok": True,
            "step": "setup",
            "origin_main_sha": origin_head,
            "worktree": str(wt_dir),
            "remotes": remotes,
            "zig_bin": zig_bin,
            "zig_version": zig_ver,
            "toolchains": menv.get("TOOLCHAINS", ""),
        }
        (out_dir / "worktree_setup.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        return rep

    if step == "test-red":
        zig_bin = _pick_zig(wt_dir, srepo)
        red_cp = subprocess.run(
            [
                zig_bin, "build", "test",
                "-Doptimize=ReleaseFast",
                "-Dmodel=mistral5",
                "-Dtest-step=test-mistral5",
                "-Dtest-filter=clamp to pipeline maxThreads without refusal",
                "-Dtest-cache=false",
            ],
            cwd=str(wt_dir),
            env=menv,
            capture_output=True, text=True, timeout=600,
        )
        err_lines = (red_cp.stderr or "").strip().splitlines()
        assertion_hit = any("expectEqual" in ln or "expected 0, found 1024" in ln for ln in err_lines)
        rep = {
            "ok": red_cp.returncode != 0 and assertion_hit,
            "step": "test-red",
            "red_exit_code": red_cp.returncode,
            "assertion_hit": assertion_hit,
            "toolchains": menv.get("TOOLCHAINS", ""),
            "red_stderr_tail": err_lines[-30:],
        }
        (out_dir / "tdd_red_result.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        return rep

    if step == "test":
        import hashlib
        zig_bin = _pick_zig(wt_dir, srepo)
        diff_patch = subprocess.run(
            ["git", "-C", str(wt_dir), "diff"],
            capture_output=True, text=True, check=True, timeout=15,
        ).stdout
        diff_sha = hashlib.sha256(diff_patch.encode("utf-8")).hexdigest()
        prev_rep: dict[str, Any] = {}
        vr_p = out_dir / "verify_results.json"
        if vr_p.is_file():
            try:
                prev_rep = json.loads(vr_p.read_text(encoding="utf-8"))
            except Exception:
                prev_rep = {}
        same_diff = prev_rep.get("diff_sha256") == diff_sha
        prev_gates = prev_rep.get("gates") or {}

        touched = subprocess.run(
            ["git", "-C", str(wt_dir), "diff", "--name-only"],
            capture_output=True, text=True, check=True, timeout=15,
        ).stdout.strip().splitlines()
        zig_touched = [f for f in touched if f.endswith(".zig")]

        def _gate(name: str, cmd: list[str], timeout_s: int) -> subprocess.CompletedProcess[str]:
            if same_diff and prev_gates.get(name) == 0:
                return subprocess.CompletedProcess(cmd, 0, "", "")
            return subprocess.run(cmd, cwd=str(wt_dir), env=menv, capture_output=True, text=True, timeout=timeout_s)

        # 1. Format + Lint + Guards + Units-Check
        fmt_cp = _gate("zig_fmt", [zig_bin, "fmt", "--check", *zig_touched] if zig_touched else ["true"], 30)
        lint_cp = _gate("zig_lint", [zig_bin, "build", "lint"], 180)
        doc_links_cp = _gate("test_doc_links", ["bash", "tests/test_doc_links.sh"], 60)
        no_local_cp = _gate("test_no_local_paths", ["bash", "tests/test_no_local_paths.sh"], 60)
        suite_guards_cp = _gate("suite_guards", ["python3", "tests/suite_guards.py"], 60)
        units_check_cp = _gate("units_check", [zig_bin, "build", "units-check"], 420)
        test_units_check_cp = _gate("test_units_check", [zig_bin, "build", "test-units-check"], 420)
        host_abi_cp = _gate(
            "test_host_cooler_call_abi",
            [zig_bin, "build", "test-host", "-Doptimize=ReleaseSafe", "-Dtest-filter=cooler_call: 1-to-1", "-Dtest-cache=false"],
            300,
        )

        # 2. Full ReleaseFast binary build + full test-mistral5 step on 64 GB Apple M2 Max (Apple8)
        sushi_exe = wt_dir / "zig-out/bin/sushi"
        if same_diff and prev_gates.get("build_release_fast") == 0 and sushi_exe.is_file():
            build_rf_cp = subprocess.CompletedProcess([zig_bin, "build", "-Doptimize=ReleaseFast"], 0, "", "")
        else:
            build_rf_cp = subprocess.run(
                [zig_bin, "build", "-Doptimize=ReleaseFast"],
                cwd=str(wt_dir), env=menv, capture_output=True, text=True, timeout=600,
            )
        test_m5_cp = subprocess.run(
            [
                zig_bin, "build", "test",
                "-Doptimize=ReleaseFast",
                "-Dmodel=mistral5",
                "-Dtest-step=test-mistral5",
                "-Dtest-filter=GDP",
                "-Dtest-filter=gdp trace",
                "-Dtest-filter=mistral5_gdp",
                "-Dtest-cache=false",
            ],
            cwd=str(wt_dir), env=menv, capture_output=True, text=True, timeout=600,
        )
        m5_stdout_bytes = len((test_m5_cp.stdout or "").encode("utf-8"))
        m5_stderr_bytes = len((test_m5_cp.stderr or "").encode("utf-8"))

        # 3. Live HTTP serving test on 64 GB Apple M2 Max (`CONTRIBUTING.md`: "Serve it, hit it with a client, repeat")
        pack_path = _find_local_mistral5_pack()
        prev_live = prev_rep.get("live_m2_max_http_serve") or {}
        if (
            same_diff
            and prev_live.get("ran")
            and prev_live.get("requests_succeeded") == 3
            and prev_live.get("gdp_threadgroup_too_large_log_lines") == 0
        ):
            live_serve = prev_live
        elif build_rf_cp.returncode == 0 and sushi_exe.is_file() and pack_path:
            port = 18941
            srv_log_p = out_dir / "live_m2_max_serve.log"
            if srv_log_p.exists():
                srv_log_p.unlink()
            home_log_p = Path.home() / f".sushi/logs/sushi-{port}.log"
            if home_log_p.exists():
                home_log_p.unlink()
            lf = srv_log_p.open("w", encoding="utf-8")
            proc = subprocess.Popen(
                [
                    str(sushi_exe), "--serve",
                    "--model", pack_path,
                    "--host", "127.0.0.1",
                    "--port", str(port),
                    "--no-vision",
                    "--ctx-size", "4096",
                    "--max-concurrent", "1",
                    "--weight-budget-gb", "24",
                    "--prefill-chunk-max", "512",
                    "--prefix-cache-disk", "off",
                ],
                stdout=lf,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                ready = False
                served_model_id = Path(pack_path).name
                t0 = time.time()
                while time.time() - t0 < 120.0:
                    if proc.poll() is not None:
                        break
                    try:
                        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2.0) as resp:
                            if resp.status == 200:
                                mbody = json.loads(resp.read().decode("utf-8"))
                                mdata = mbody.get("data") or []
                                if mdata and isinstance(mdata[0], dict) and mdata[0].get("id"):
                                    served_model_id = str(mdata[0]["id"])
                                ready = True
                                break
                    except Exception:
                        time.sleep(0.5)
                replies: list[dict[str, Any]] = []
                if ready:
                    prompts = [
                        "Write a two-sentence summary of depthwise separable convolutions.",
                        "Compute 17 * 23 and state only the integer and one check equation.",
                        "Give a 4-line C function clamping an int to [256, 1024].",
                    ]
                    for pr in prompts:
                        payload = json.dumps({
                            "model": served_model_id,
                            "messages": [{"role": "user", "content": pr}],
                            "max_tokens": 96,
                            "temperature": 0.0,
                        }).encode("utf-8")
                        req = urllib.request.Request(
                            f"http://127.0.0.1:{port}/v1/chat/completions",
                            data=payload,
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        with urllib.request.urlopen(req, timeout=180.0) as resp:
                            body = json.loads(resp.read().decode("utf-8"))
                            choice = (body.get("choices") or [{}])[0]
                            msg = choice.get("message") or {}
                            txt = (msg.get("content") or "") + (msg.get("reasoning_content") or "")
                            replies.append({
                                "status": resp.status,
                                "completion_tokens": (body.get("usage") or {}).get("completion_tokens", 0),
                                "preview": txt.strip()[:140],
                            })
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
                lf.close()

            combined_logs = srv_log_p.read_text(encoding="utf-8", errors="replace")
            if home_log_p.is_file():
                combined_logs += "\n" + home_log_p.read_text(encoding="utf-8", errors="replace")
            tg_log_hits = [ln for ln in combined_logs.splitlines() if "ThreadGroupTooLarge" in ln]
            gdp_tg_log_hits = [ln for ln in tg_log_hits if "gdp" in ln or "mistral5" in ln or "m5_" in ln]
            live_serve = {
                "pack_path": pack_path,
                "ran": True,
                "ready": ready,
                "requests_succeeded": len(replies),
                "replies": replies,
                "gdp_threadgroup_too_large_log_lines": len(gdp_tg_log_hits),
                "all_threadgroup_too_large_log_lines": len(tg_log_hits),
                "tg_log_samples": tg_log_hits[:5],
            }
        else:
            live_serve = {"pack_path": pack_path, "ran": False}

        # 4. Cross-generation GPU test on 128 GB Apple M5 Max (Apple10)
        diff_patch = subprocess.run(
            ["git", "-C", str(wt_dir), "diff"],
            capture_output=True, text=True, check=True, timeout=15,
        ).stdout
        (out_dir / "candidate.patch").write_text(diff_patch, encoding="utf-8")

        m5_py = r"""
import glob, json, os, plistlib, shutil, subprocess, sys
from pathlib import Path
patch_text = sys.stdin.read()
srepo = Path.home() / "experiments/sushi"
wt = Path("/tmp/sushi_gdp_tg_m5_verify")
menv = os.environ.copy()
menv["DEVELOPER_DIR"] = "/Applications/Xcode.app/Contents/Developer"
subprocess.run(["xcrun", "-sdk", "macosx", "metal", "--version"], env=menv, capture_output=True)
plists = sorted(glob.glob("/private/var/run/com.apple.security.cryptexd/mnt/com.apple.MobileAsset.MetalToolchain-*/Metal.xctoolchain/ToolchainInfo.plist"))
if plists:
    tc_id = plistlib.loads(Path(plists[-1]).read_bytes()).get("Identifier", "")
    if tc_id:
        menv["TOOLCHAINS"] = f"{tc_id} com.apple.dt.toolchain.XcodeDefault"

subprocess.run(["git", "-C", str(srepo), "fetch", "origin", "main"], capture_output=True, text=True, check=True, timeout=60)
if wt.exists():
    subprocess.run(["git", "-C", str(srepo), "worktree", "remove", "--force", str(wt)], capture_output=True, text=True)
    if wt.exists():
        shutil.rmtree(wt, ignore_errors=True)
subprocess.run(["git", "-C", str(srepo), "worktree", "prune"], capture_output=True, text=True)
subprocess.run(["git", "-C", str(srepo), "worktree", "add", "--detach", str(wt), "origin/main"], capture_output=True, text=True, check=True, timeout=60)
try:
    tc_src = srepo / ".zig-toolchain"
    if tc_src.exists() and not (wt / ".zig-toolchain").exists():
        os.symlink(str(tc_src), str(wt / ".zig-toolchain"))
    if patch_text.strip():
        subprocess.run(["git", "-C", str(wt), "apply", "-"], input=patch_text, text=True, check=True, capture_output=True, timeout=15)
    zig_bin = str(wt / ".zig-toolchain/zig") if (wt / ".zig-toolchain/zig").is_file() else (shutil.which("zig") or "/opt/homebrew/bin/zig")
    r1 = subprocess.run(
        [
            zig_bin, "build", "test",
            "-Doptimize=ReleaseFast",
            "-Dmodel=mistral5",
            "-Dtest-step=test-mistral5",
            "-Dtest-filter=clamp to pipeline maxThreads without refusal",
            "-Dtest-cache=false",
        ],
        cwd=str(wt), env=menv, capture_output=True, text=True, timeout=600,
    )
    print(json.dumps({
        "m5_rc": r1.returncode,
        "m5_stdout_bytes": len((r1.stdout or "").encode("utf-8")),
        "m5_stderr_bytes": len((r1.stderr or "").encode("utf-8")),
        "m5_stderr_tail": (r1.stderr or "").strip().splitlines()[-15:],
    }))
finally:
    subprocess.run(["git", "-C", str(srepo), "worktree", "remove", "--force", str(wt)], capture_output=True, text=True)
"""
        import base64
        m5_b64 = base64.b64encode(m5_py.encode("utf-8")).decode("ascii")
        m5_cp = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", m5_host, f"python3 -c 'import base64; exec(base64.b64decode(\"{m5_b64}\").decode())'"],
            input=diff_patch,
            capture_output=True, text=True, timeout=660,
        )
        m5_res: dict[str, Any] = {"ssh_rc": m5_cp.returncode}
        if m5_cp.returncode == 0 and m5_cp.stdout.strip():
            m5_res.update(json.loads(m5_cp.stdout.strip().splitlines()[-1]))
        else:
            m5_res["stderr"] = (m5_cp.stderr or "")[-1200:]

        ok = (
            fmt_cp.returncode == 0
            and lint_cp.returncode == 0
            and doc_links_cp.returncode == 0
            and no_local_cp.returncode == 0
            and suite_guards_cp.returncode == 0
            and units_check_cp.returncode == 0
            and test_units_check_cp.returncode == 0
            and host_abi_cp.returncode == 0
            and build_rf_cp.returncode == 0
            and test_m5_cp.returncode == 0
            and m5_stdout_bytes == 0
            and m5_stderr_bytes == 0
            and (not live_serve.get("ran") or (live_serve.get("requests_succeeded") == 3 and live_serve.get("gdp_threadgroup_too_large_log_lines") == 0))
            and m5_res.get("m5_rc") == 0
            and m5_res.get("m5_stderr_bytes") == 0
        )
        rep = {
            "ok": ok,
            "step": "test",
            "diff_sha256": diff_sha,
            "touched_files": touched,
            "gates": {
                "zig_fmt": fmt_cp.returncode,
                "zig_lint": lint_cp.returncode,
                "test_doc_links": doc_links_cp.returncode,
                "test_no_local_paths": no_local_cp.returncode,
                "suite_guards": suite_guards_cp.returncode,
                "units_check": units_check_cp.returncode,
                "test_units_check": test_units_check_cp.returncode,
                "test_host_cooler_call_abi": host_abi_cp.returncode,
                "build_release_fast": build_rf_cp.returncode,
                "test_mistral5_release_fast": test_m5_cp.returncode,
                "test_mistral5_stdout_bytes": m5_stdout_bytes,
                "test_mistral5_stderr_bytes": m5_stderr_bytes,
            },
            "gate_errors": {
                k: v for k, v in {
                    "zig_fmt": fmt_cp.stderr[-600:],
                    "zig_lint": lint_cp.stderr[-800:],
                    "doc_links": (doc_links_cp.stdout + doc_links_cp.stderr)[-600:] if doc_links_cp.returncode else "",
                    "no_local": (no_local_cp.stdout + no_local_cp.stderr)[-600:] if no_local_cp.returncode else "",
                    "suite_guards": (suite_guards_cp.stdout + suite_guards_cp.stderr)[-600:] if suite_guards_cp.returncode else "",
                    "units_check": units_check_cp.stderr[-800:],
                    "test_units_check": test_units_check_cp.stderr[-800:],
                    "host_abi": host_abi_cp.stderr[-800:],
                    "build_rf": build_rf_cp.stderr[-1000:],
                    "test_m5": test_m5_cp.stderr[:3000],
                }.items() if v.strip()
            },
            "live_m2_max_http_serve": live_serve,
            "m5_max_apple10_gpu_test": m5_res,
        }
        (out_dir / "verify_results.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        return rep

    if step == "submit":
        tc_dst = wt_dir / ".zig-toolchain"
        if tc_dst.is_symlink():
            tc_dst.unlink()
        meta_p = out_dir / "pr_submission_spec.json"
        spec = json.loads(meta_p.read_text(encoding="utf-8"))
        title = spec["title"]
        body_p = out_dir / "pr_body.md"
        body_p.write_text(spec["body"], encoding="utf-8")
        commit_msg = spec["commit_message"]
        fork_remote = spec.get("fork_remote", "fork")
        branch = "fix/mistral5-gdp-tg-cap"

        st = subprocess.run(
            ["git", "-C", str(wt_dir), "status", "--porcelain"],
            capture_output=True, text=True, check=True, timeout=15,
        ).stdout.strip()
        if st:
            subprocess.run(
                ["git", "-C", str(wt_dir), "add", "-u"],
                capture_output=True, text=True, check=True, timeout=15,
            )
            subprocess.run(
                ["git", "-C", str(wt_dir), "commit", "-m", commit_msg],
                capture_output=True, text=True, check=True, timeout=30,
            )
        commit_sha = subprocess.run(
            ["git", "-C", str(wt_dir), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True, timeout=15,
        ).stdout.strip()
        merge_tree_cp = subprocess.run(
            ["git", "-C", str(wt_dir), "merge-tree", "--write-tree", "origin/main", "HEAD"],
            capture_output=True, text=True, check=True, timeout=20,
        )
        subprocess.run(
            ["git", "-C", str(wt_dir), "push", "--force-with-lease", fork_remote, f"HEAD:refs/heads/{branch}"],
            capture_output=True, text=True, check=True, timeout=60,
        )
        fork_owner = spec.get("fork_owner", "jasontitus")
        pr_cp = subprocess.run(
            [
                "gh", "pr", "create",
                "--repo", "beamivalice/sushi",
                "--base", "main",
                "--head", f"{fork_owner}:{branch}",
                "--title", title,
                "--body-file", str(body_p),
            ],
            cwd=str(wt_dir),
            capture_output=True, text=True, check=True, timeout=60,
        )
        pr_url = pr_cp.stdout.strip().splitlines()[-1]
        rep = {
            "ok": True,
            "step": "submit",
            "commit_sha": commit_sha,
            "merge_tree_oid": merge_tree_cp.stdout.strip(),
            "branch": branch,
            "pr_url": pr_url,
        }
        (out_dir / "pr_submitted.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        return rep

    raise ValueError(f"Unknown step: {step}")
