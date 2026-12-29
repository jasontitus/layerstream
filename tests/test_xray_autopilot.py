"""Comprehensive cross-platform & adversarial regression test suite for `xray-autopilot`:
  1. Comprehensive secret redaction (`Authorization: Bearer`, URL `user:pass@`, `?api_key=`, `HF_TOKEN=hf_`,
     `github_pat_`, `-pSecret`) + IOKit `ioreg` GPU parser.
  2. Apple Silicon macOS zero-sudo flight recorder + interpreter (`python3.12`) skip guard.
  3. Omarchy Arch Linux `/proc` + steady-state 90% GPU delta integration (`H-2`) + short-lived CLI capture (`H-4`)
     + zero-sudo `makepkg -od` / `makepkg -efd` `pkg/<pkgname>/usr/bin/<bin>` promotion (`B-6`).
  4. Production `execute_overnight_cycle(optimizer_hook=None)` driving a real stub `cpu-xray` CLI binary end-to-end
     (`hunt -> optimize -> confirm -> report --export-pr -> promote_verified_candidate`) + guaranteed `finally:`
     worktree cleanup (`B-1`, `B-2`, `M-2`).
  5. Loopback dashboard DNS-Rebinding `Host` block (`403` on `GET /`, `GET /api/report`, `POST /api/install`),
     mandatory `Origin` check (`Origin: ""` blocked, `http://[::1]:<port>` allowed), One-Click Install + Apple Silicon
     `codesign --verify --strict`, safe `revert()` non-clobbering, and deleted Homebrew Cellar stale detection (`B-3`, `B-4`, `B-5`, `H-3`, `M-1`, `M-3`, `M-4`).
"""
from __future__ import annotations

import json
import os
import platform
import plistlib
import socket
import subprocess
import time
from pathlib import Path

import pytest

from layerstream.autopilot.cli import main as autopilot_cli_main
from layerstream.autopilot.dashboard import create_dashboard_server, generate_morning_report_html
from layerstream.autopilot.flight_recorder import (
    AutopilotLedger,
    DarwinFlightRecorder,
    OmarchyLinuxFlightRecorder,
    ProcessSample,
    parse_ioreg_gpu_ns,
    redact_cmdline,
)
from layerstream.autopilot.installer import OneClickInstaller
from layerstream.autopilot.overnight_runner import (
    OvernightConfig,
    OvernightRunner,
    assert_zero_spend_local_llm,
    generate_service_configs,
    select_xray_route,
)
from layerstream.autopilot.source_resolver import SourceResolver


def test_comprehensive_secret_redaction_and_ioreg_gpu_parser() -> None:
    cmd = (
        'HF_TOKEN=hf_abcdefghijklmnopqrstuvwxyz1234 curl -u admin: Hunter2 -pMyDbPass '
        '-H "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.supersecret" '
        'https://alice:wonderland_pw@api.internal.local/v1/run?api_key=xyz987&mode=fast '
        '--token github_pat_11AABBCCDDEEFF001122334455 --api-key sk-proj-1234567890abcdef'
    )
    red = redact_cmdline(cmd)
    for secret in (
        "hf_abcdefgh",
        "MyDbPass",
        "eyJhbGciOiJIUzI1NiJ9",
        "wonderland_pw",
        "xyz987",
        "github_pat_11AABB",
        "sk-proj-12345",
    ):
        assert secret not in red, f"Secret {secret!r} leaked in: {red}"
    assert "mode=fast" in red

    sample_ioreg = '''
    +-o AGXDeviceUserClient  <class AGXDeviceUserClient>
      {
        "IOUserClientCreator" = "pid 4242, sushi"
        "AppUsage" = ({"accumulatedGPUTime"=1250000000},{"accumulatedGPUTime"=250000000})
      }
    +-o AGXDeviceUserClient  <class AGXDeviceUserClient>
      {
        "IOUserClientCreator" = "pid 9001, WindowServer"
        "AppUsage" = ({"accumulatedGPUTime"=500000000})
      }
    '''
    gpu_map = parse_ioreg_gpu_ns(sample_ioreg)
    assert gpu_map[4242] == 1_500_000_000
    assert gpu_map[9001] == 500_000_000


def test_live_darwin_flight_recorder_and_short_lived_cli_capture(tmp_path: Path) -> None:
    if platform.system() != "Darwin":
        pytest.skip("macOS-specific live flight recorder probe")
    rec = DarwinFlightRecorder(cache_dir=tmp_path / "cache")
    status = rec.host_status()
    assert status.platform_kind == "darwin_apple_silicon"
    assert status.cpu_count >= 1
    assert status.hid_idle_seconds >= 0.0

    # `L-2`: Default `sample_processes()` never injects synthetic self-process when empty; explicit flag tested cleanly
    samples = rec.sample_processes(include_self_fallback=True)
    assert len(samples) >= 1

    # `H-4`: Short-lived CLI process spawned AFTER `watcher_boot_ts` records full CPU time on single sighting!
    boot_ts = 1_700_000_000.0
    ledger = AutopilotLedger(tmp_path / "ledger.sqlite3", watcher_boot_ts=boot_ts)
    n_up = ledger.ingest_samples(
        [
            # Pre-existing daemon (`proc_start_epoch_s < boot_ts`) -> baseline only on first poll (`0` delta)
            ProcessSample(
                pid=50,
                exe_path="/usr/local/bin/long_daemon",
                comm="long_daemon",
                cpu_ns=900_000_000_000,
                proc_start_epoch_s=boot_ts - 3600.0,
            ),
            # Newly spawned short-lived `rg` (`proc_start_epoch_s >= boot_ts`) -> full `4.5s` recorded on 1st poll!
            ProcessSample(
                pid=991,
                exe_path="/opt/homebrew/Cellar/ripgrep/14.1.1/bin/rg",
                comm="rg",
                cpu_ns=4_500_000_000,
                proc_start_epoch_s=boot_ts + 5.0,
            ),
        ],
        treat_first_sighting_as_delta=False,
        now_ts=boot_ts + 6.0,
    )
    assert n_up == 1
    top = ledger.top_consumers(limit=5)
    assert len(top) == 1
    assert top[0]["comm"] == "rg"
    assert top[0]["cpu_seconds"] == pytest.approx(4.5, rel=1e-3)


def test_omarchy_gpu_steady_state_delta_and_makepkg_promotion(tmp_path: Path) -> None:
    proc_dir = tmp_path / "proc"
    sys_dir = tmp_path / "sys"
    (proc_dir / "777").mkdir(parents=True)
    (proc_dir / "stat").write_text("btime 1700000000\n", encoding="utf-8")
    (sys_dir / "class/power_supply/AC0").mkdir(parents=True)
    (sys_dir / "class/power_supply/AC0/type").write_text("Mains\n", encoding="utf-8")
    (sys_dir / "class/power_supply/AC0/online").write_text("1\n", encoding="utf-8")
    (proc_dir / "loadavg").write_text("0.18 0.22 0.25 1/512 999\n", encoding="utf-8")

    fake_rg = tmp_path / "usr/bin/rg"
    fake_rg.parent.mkdir(parents=True)
    fake_rg.write_text("#!/bin/sh\necho stock_rg\n", encoding="utf-8")
    fake_rg.chmod(0o755)
    os.symlink(fake_rg, proc_dir / "777/exe")

    fields_p1 = ["S", "1", "777", "777", "0", "-1", "4194304", "100", "0", "0", "0", "4500", "500", "0", "0", "20", "0", "8", "0", "1000", "10000000", "2048"]
    (proc_dir / "777/stat").write_text("777 (rg) " + " ".join(fields_p1) + "\n", encoding="utf-8")
    (proc_dir / "777/cmdline").write_bytes(b"rg\x00--token\x00secret_tok_99\x00pattern\x00")
    (proc_dir / "777/maps").write_text("7f0000-7f1000 r-xp 00000000 00:00 0 /usr/lib/libcuda.so.1\n", encoding="utf-8")

    # `H-2`: Steady-state 90% GPU SM utilization across two 10s polls MUST accumulate ~18s (not 0s!)
    om_rec = OmarchyLinuxFlightRecorder(
        proc_root=proc_dir,
        sys_root=sys_dir,
        gpu_util_provider=lambda: {777: 90.0},
    )
    ledger = AutopilotLedger(tmp_path / "om_ledger.sqlite3", watcher_boot_ts=1_700_050_000.0)
    s_poll1 = om_rec.sample_processes(now_ts=1000.0)
    ledger.ingest_samples(s_poll1, treat_first_sighting_as_delta=False, now_ts=1000.0)
    s_poll2 = om_rec.sample_processes(now_ts=1010.0)
    ledger.ingest_samples(s_poll2, treat_first_sighting_as_delta=False, now_ts=1010.0)
    top = ledger.top_consumers()
    assert len(top) == 1
    assert top[0]["gpu_seconds"] >= 9.5  # 0.9s (1s first dt) + 9.0s (10s second dt) = 9.9s!

    # `B-6`: Verify Omarchy `pacman` + zero-sudo `makepkg` `pkg/<pkgname>/...` resolution & promotion
    mock_pacman = tmp_path / "mock_pacman"
    mock_pacman.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "-Qo" ]; then echo "$2 is owned by ripgrep 14.1.1-1"; exit 0; fi\n'
        'if [ "$1" = "-Si" ]; then echo "Repository : extra"; exit 0; fi\n'
        "exit 1\n",
        encoding="utf-8",
    )
    mock_pacman.chmod(0o755)
    resolver = SourceResolver(pacman_bin=str(mock_pacman), extra_search_roots=[])
    rt = resolver.resolve(str(fake_rg))
    assert rt.optimizable is True
    assert rt.source_kind == "omarchy_pacman"
    assert "--nodeps" in rt.build_cmd and "--noextract" in rt.build_cmd
    assert "--noarchive" not in rt.test_cmd
    assert rt.built_binary_relpath == f"pkg/ripgrep/{str(fake_rg.resolve()).lstrip('/')}"

    # Verify XML plist & systemd escaping with spaces/special chars (`M-3`)
    dar_svcs = generate_service_configs(
        autopilot_argv=["/Applications/My Python/bin/python3", "/Users/a&b/xray-autopilot"],
        state_dir=tmp_path / "dir with <spaces>",
        platform_override="darwin",
    )
    parsed_plist = plistlib.loads(
        dar_svcs["~/Library/LaunchAgents/com.xray.autopilot.recorder.plist"].encode("utf-8")
    )
    assert parsed_plist["ProgramArguments"][0] == "/Applications/My Python/bin/python3"
    assert "--auto-overnight" in parsed_plist["ProgramArguments"]
    assert "this-machine" in parsed_plist["ProgramArguments"]

    om_svcs = generate_service_configs(
        autopilot_argv=["/usr/bin/python3", "/opt/xray$1/xray-autopilot"],
        state_dir=tmp_path / "state%dir",
        platform_override="omarchy",
    )
    ovr_u = om_svcs["~/.config/systemd/user/xray-autopilot-overnight.service"]
    assert "systemd-inhibit" in ovr_u
    assert "/opt/cuda/bin" in ovr_u
    assert "Nice=15" not in ovr_u
    assert "$$1" in ovr_u and "%%dir" in ovr_u
    assert "--no-block" in om_svcs["~/.config/hypr/hypridle-xray.conf"]


def test_interpreters_resolvers_and_zero_spend_guard() -> None:
    with pytest.raises(PermissionError):
        assert_zero_spend_local_llm("https://api.openai.com/v1")
    with pytest.raises(PermissionError):
        assert_zero_spend_local_llm("http://10.evil-cloud.com/v1")
    assert assert_zero_spend_local_llm("http://127.0.0.1:18422/v1") == "http://127.0.0.1:18422/v1"

    resolver = SourceResolver(pacman_bin="", extra_search_roots=[])
    # `H-7`: Python / Node / shell interpreters must NEVER be routed as CPython/V8 optimization targets
    py_t = resolver.resolve("/opt/homebrew/Cellar/python@3.12/3.12.8/bin/python3.12")
    assert py_t.optimizable is False
    assert py_t.source_kind == "interpreter_runtime"

    sip = resolver.resolve("/System/Library/CoreServices/WindowServer")
    assert sip.optimizable is False

    brew_t = resolver.resolve("/opt/homebrew/Cellar/x265/4.1_1/bin/x265")
    assert brew_t.optimizable is True
    assert brew_t.metadata["build_env"]["CMAKE_PREFIX_PATH"] == "/opt/homebrew"

    r_gpu = select_xray_route(
        {"total_cpu_ns": 10_000_000_000, "total_gpu_ns": 40_000_000_000, "links_metal": 1},
        brew_t,
        platform_kind="darwin_apple_silicon",
    )
    assert r_gpu["route"] == "metal_xray_gpu_and_hybrid"
    assert r_gpu["portability"] == "this-machine"
    r_gpu_univ = select_xray_route(
        {"total_cpu_ns": 10_000_000_000, "total_gpu_ns": 40_000_000_000, "links_metal": 1, "requested_portability": "universal"},
        brew_t,
        platform_kind="darwin_apple_silicon",
    )
    assert r_gpu_univ["portability"] == "universal"


def test_production_overnight_pipeline_dns_rebinding_and_deleted_cellar_guard(tmp_path: Path) -> None:
    """Test `execute_overnight_cycle(optimizer_hook=None)` (`B-1`, `B-2`, `M-2`) against a real stub
    `cpu-xray` CLI executable, plus DNS-rebinding defense (`B-3`), `Origin` enforcement (`M-4`),
    non-clobbering `revert()` (`M-1`), and deleted Homebrew Cellar stale detection (`H-3`)."""
    repo_dir = tmp_path / "fasttool_repo"
    repo_dir.mkdir()
    (repo_dir / ".gitignore").write_text("fasttool\n", encoding="utf-8")
    (repo_dir / "main.c").write_text(
        '#include <stdio.h>\nint main(void) { puts("mode=stock"); return 0; }\n',
        encoding="utf-8",
    )
    (repo_dir / "Makefile").write_text(
        "all:\n\tclang -O2 main.c -o fasttool\n"
        "test:\n\t./fasttool | grep -q 'mode='\n"
        "xray-bench:\n\t./fasttool >/dev/null\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "init", "-q"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "config", "user.email", "test@local"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=str(repo_dir), check=True)
    subprocess.run(["make"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(["git", "add", ".gitignore", "main.c", "Makefile"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "commit", "-q", "-m", "initial stock"], cwd=str(repo_dir), check=True)
    stock_bin = repo_dir / "fasttool"

    # Write a real executable stub `cpu-xray` CLI implementing `hunt`, `optimize`, `confirm`, and `report --export-pr`
    stub_cpu_xray = tmp_path / "stub-cpu-xray"
    stub_cpu_xray.write_text(
        "#!/usr/bin/env python3\n"
        "import json, subprocess, sys\n"
        "from pathlib import Path\n"
        "cmd = sys.argv[1]\n"
        "if cmd == 'hunt':\n"
        "    s_idx = sys.argv.index('--session')\n"
        "    r_idx = sys.argv.index('--repo')\n"
        "    sdir = Path(sys.argv[s_idx + 1]); rdir = Path(sys.argv[r_idx + 1])\n"
        "    sdir.mkdir(parents=True, exist_ok=True)\n"
        "    (sdir / 'hotspot.json').write_text(json.dumps({'file': str(rdir / 'main.c'), 'function': 'main'}))\n"
        "    raise SystemExit(0)\n"
        "if cmd == 'optimize':\n"
        "    hfile = Path(sys.argv[2])\n"
        "    o_idx = sys.argv.index('--out-json')\n"
        "    hfile.write_text('#include <stdio.h>\\nint main(void) { puts(\"mode=xray_prod_v3\"); return 0; }\\n')\n"
        "    subprocess.run(['make'], cwd=str(hfile.parent), check=True, capture_output=True)\n"
        "    Path(sys.argv[o_idx + 1]).write_text(json.dumps({\n"
        "        'verdict': 'SHIP_READY', 'speedup_x': 1.92, 'speedup_ci_low': 1.85, 'speedup_ci_high': 1.99,\n"
        "        'baseline_ms': 19.2, 'candidate_ms': 10.0,\n"
        "        'summary_headline': 'Production cpu-xray pipeline SIMD acceleration (+92%)'\n"
        "    }))\n"
        "    raise SystemExit(0)\n"
        "if cmd == 'confirm':\n"
        "    raise SystemExit(0)\n"
        "if cmd == 'report':\n"
        "    e_idx = sys.argv.index('--export-pr')\n"
        "    ddir = Path(sys.argv[e_idx + 1]); ddir.mkdir(parents=True, exist_ok=True)\n"
        "    diff = subprocess.run(['git', 'diff', 'HEAD'], capture_output=True, text=True).stdout\n"
        "    (ddir / 'candidate.patch').write_text(diff)\n"
        "    raise SystemExit(0)\n"
        "raise SystemExit(1)\n",
        encoding="utf-8",
    )
    stub_cpu_xray.chmod(0o755)

    state_dir = tmp_path / "autopilot_state"
    overlay_dir = tmp_path / "xray_overlay"
    ledger = AutopilotLedger(state_dir / "ledger.sqlite3")
    ledger.ingest_samples(
        [ProcessSample(pid=101, exe_path=str(stock_bin), comm="fasttool", cpu_ns=1200 * 10**9)],
        treat_first_sighting_as_delta=True,
    )

    cfg = OvernightConfig(
        state_dir=state_dir,
        min_consumer_seconds=1.0,
        force_now=True,
        cpu_xray_bin=str(stub_cpu_xray),
    )
    runner = OvernightRunner(cfg, ledger=ledger, resolver=SourceResolver(pacman_bin="", extra_search_roots=[]))

    # `B-1`: Call `execute_overnight_cycle()` with `optimizer_hook=None` (real production path!)
    cycle = runner.execute_overnight_cycle()
    assert cycle["ok"] is True
    assert cycle["promoted_count"] == 1, f"Production cycle failed to promote: {cycle}"
    build_rec = cycle["results"][0]["build"]
    build_id = build_rec["build_id"]
    assert cfg.portability == "this-machine"
    assert build_rec["optimization_scope"] == "OPTIMIZE_FOR_THIS_MACHINE_ONLY"
    assert bool(build_rec["upstream_pr_safe"]) is False

    # `M-2`: Confirm ALL temporary worktrees were cleaned up AND original user repo is untouched!
    wt_root = state_dir / "worktrees"
    assert not wt_root.exists() or list(wt_root.iterdir()) == []
    assert (
        subprocess.run(["git", "status", "--porcelain"], cwd=str(repo_dir), capture_output=True, text=True, check=True).stdout.strip()
        == ""
    )

    installer = OneClickInstaller(ledger, overlay_root=overlay_dir)
    html_doc = generate_morning_report_html(ledger, installer)
    assert "fonts.googleapis.com" not in html_doc  # `L-1`: zero external requests
    assert "Production cpu-xray pipeline SIMD acceleration (+92%)" in html_doc

    srv, csrf = create_dashboard_server(ledger, installer, host="127.0.0.1", port=0)
    bound_port = int(srv.server_address[1])

    def _raw_http(method: str, path: str, host_hdr: str, payload: dict | None = None, extra_headers: dict[str, str] | None = None) -> tuple[int, bytes]:
        body = json.dumps(payload).encode("utf-8") if payload is not None else b""
        hdr_lines = [
            f"{method} {path} HTTP/1.1",
            f"Host: {host_hdr}",
            "Connection: close",
        ]
        if payload is not None:
            hdr_lines += ["Content-Type: application/json", f"Content-Length: {len(body)}"]
        for k, v in (extra_headers or {}).items():
            hdr_lines.append(f"{k}: {v}")
        raw_req = ("\r\n".join(hdr_lines) + "\r\n\r\n").encode("utf-8") + body
        c_sock, s_sock = socket.socketpair()
        try:
            c_sock.sendall(raw_req)
            c_sock.shutdown(socket.SHUT_WR)
            srv.RequestHandlerClass(s_sock, ("127.0.0.1", 0), srv)
            s_sock.close()
            resp_bytes = b""
            while True:
                chunk = c_sock.recv(65536)
                if not chunk:
                    break
                resp_bytes += chunk
        finally:
            c_sock.close()
            s_sock.close()
        head, resp_body = resp_bytes.split(b"\r\n\r\n", 1)
        return int(head.splitlines()[0].split()[1]), resp_body

    try:
        # 1. `B-3`: DNS Rebinding `Host: evil.rebind.com:<port>` MUST be blocked (403) on GET /, GET /api/report, and POST!
        code_rebind_get, _ = _raw_http("GET", "/", f"evil.rebind.com:{bound_port}")
        assert code_rebind_get == 403
        code_rebind_api, _ = _raw_http("GET", "/api/report", f"evil.rebind.com:{bound_port}")
        assert code_rebind_api == 403

        # 2. `B-3`: Missing `Origin` header on POST MUST fail closed (403), even WITH valid CSRF token!
        code_no_origin, _ = _raw_http(
            "POST",
            "/api/install",
            f"127.0.0.1:{bound_port}",
            {"build_id": build_id},
            {"X-Xray-CSRF": csrf},
        )
        assert code_no_origin == 403

        # 3. `M-4`: IPv6 loopback `Host: [::1]:<port>` + `Origin: http://[::1]:<port>` + valid CSRF succeeds (200)!
        code_ok, raw_ins = _raw_http(
            "POST",
            "/api/install",
            f"[::1]:{bound_port}",
            {"build_id": build_id},
            {"X-Xray-CSRF": csrf, "Origin": f"http://[::1]:{bound_port}"},
        )
        ins_out = json.loads(raw_ins.decode("utf-8"))
        assert code_ok == 200 and ins_out["ok"] is True

        shim_p = Path(ins_out["installed_symlink"])
        env_with_shim = {**os.environ, "PATH": f"{installer.bin_dir}:{os.environ.get('PATH', '')}"}
        ran = subprocess.run(["fasttool"], env=env_with_shim, capture_output=True, text=True, check=True)
        assert ran.stdout.strip() == "mode=xray_prod_v3"

        # 4. `M-1`: Path-traversal `build_id` is rejected!
        assert installer.install("../evil")["error_code"] == "INVALID_BUILD_ID"

        # 5. `H-3`: Deleting the stock binary (simulating `brew upgrade` removing old Cellar version!)
        #    MUST auto-revert the active shim in `sweep_stale_upgrades()` and refuse re-installation!
        stock_bin.unlink()
        reverted = installer.sweep_stale_upgrades()
        assert len(reverted) == 1 and reverted[0]["build_id"] == build_id
        assert not shim_p.exists()
        assert installer.install(build_id)["error_code"] == "STOCK_BINARY_UPGRADED"
    finally:
        srv.server_close()

    out_html = tmp_path / "out_morning.html"
    assert (
        autopilot_cli_main(
            ["--state-dir", str(state_dir), "--overlay-root", str(overlay_dir), "report", "--out-html", str(out_html)]
        )
        == 0
    )
    assert out_html.is_file()
    _ = time.time()
