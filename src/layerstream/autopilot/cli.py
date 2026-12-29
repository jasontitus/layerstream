"""CLI entrypoint for `xray-autopilot` (Apple Silicon macOS + Omarchy Arch Linux + Hyprland)."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from .dashboard import build_report_payload, generate_morning_report_html, serve_dashboard
from .flight_recorder import AutopilotLedger, create_host_recorder
from .installer import OneClickInstaller, default_overlay_root
from .overnight_runner import OvernightConfig, OvernightRunner, generate_service_configs
from .source_resolver import SourceResolver


def _default_state_dir() -> Path:
    return Path(os.environ.get("XRAY_AUTOPILOT_DIR", Path.home() / ".xray-autopilot")).expanduser()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="xray-autopilot",
        description=(
            "Track top CPU/GPU consumers with zero sudo, resolve rebuildable sources (local git, Homebrew, "
            "Cargo, Omarchy pacman/AUR), run cpu-xray / metal-xray overnight while idle, and serve a "
            "one-click install & revert Morning PR Dossier."
        ),
    )
    p.add_argument("--state-dir", type=Path, default=_default_state_dir(), help="State/ledger root (~/.xray-autopilot)")
    p.add_argument(
        "--overlay-root",
        type=Path,
        default=default_overlay_root(),
        help="One-click overlay shim root (default: $XRAY_OPTIMIZED_ROOT or ~/.local/xray-optimized)",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    pw = sub.add_parser("watch", help="Run zero-sudo daytime CPU + GPU process flight recorder")
    pw.add_argument("--interval", type=float, default=3.0, help="Seconds between snapshots (default: 3.0)")
    pw.add_argument("--iterations", type=int, default=0, help="Stop after N snapshots (0 = continuous daemon)")
    pw.add_argument("--bootstrap-current", action="store_true", help="Seed ledger with cumulative usage of already-running processes on first sample")
    pw.add_argument("--auto-overnight", action="store_true", help="Automatically trigger one overnight optimization cycle per 18h once AC-powered HID idle >= 20m")
    pw.add_argument(
        "--mode",
        choices=("this-machine", "universal"),
        default="this-machine",
        help="Optimization mode (default: 'this-machine' for max local native performance; pass 'universal' for multi-tier upstream-PR-safe patches)",
    )

    pt = sub.add_parser("top", help="List top recorded CPU & GPU consumers with source resolution and X-Ray routing")
    pt.add_argument("--limit", type=int, default=15)
    pt.add_argument("--min-seconds", type=float, default=0.0)
    pt.add_argument("--snapshot-now", action="store_true", help="Take an immediate snapshot before listing")
    pt.add_argument("--json", action="store_true")

    pr = sub.add_parser("resolve", help="Resolve an executable path back to its rebuildable source repo/package")
    pr.add_argument("exe_path")

    po = sub.add_parser("run-overnight", help="Check idle/AC gate and run overnight X-Ray optimization plan")
    po.add_argument("--now", action="store_true", help="Bypass 20-minute HID idle wait for an immediate run/dry-run")
    po.add_argument("--dry-run", action="store_true", help="Emit ranked overnight plan JSON without compiling")
    po.add_argument("--llm-api-base", default="http://127.0.0.1:18422/v1", help="Local Sushi / vLLM / llama.cpp URL ($0.00 guard)")
    po.add_argument("--llm-model", default="local")
    po.add_argument("--allow-paid-cloud", action="store_true", help="Explicitly permit paid external API (disabled by default)")
    po.add_argument("--max-targets", type=int, default=3)
    po.add_argument("--min-idle-seconds", type=float, default=1200.0)
    po.add_argument(
        "--mode",
        choices=("this-machine", "universal"),
        default="this-machine",
        help="Optimization mode (default: 'this-machine' for max local 1-click speed; pass 'universal' for multi-tier upstream-PR-safe patches)",
    )

    prep = sub.add_parser("report", help="Write static Morning PR Report HTML (or JSON) from the ledger")
    prep.add_argument("--out-html", type=Path, default=None, help="Output HTML path (default: <state-dir>/morning_report.html)")
    prep.add_argument("--json", action="store_true")

    psrv = sub.add_parser("serve", help="Serve interactive Morning PR Report with One-Click Install & Revert on 127.0.0.1")
    psrv.add_argument("--host", default="127.0.0.1")
    psrv.add_argument("--port", type=int, default=8780)

    pins = sub.add_parser("install", help="Atomically install a verified optimization build into ~/.local/xray-optimized/bin")
    pins.add_argument("build_id")

    prev = sub.add_parser("revert", help="Atomically revert an installed optimization back to stock in <10 ms")
    prev.add_argument("build_id")

    psvc = sub.add_parser("install-service", help="Generate launchd (macOS) or systemd+hypridle (Omarchy) background configs")
    psvc.add_argument("--platform", choices=("auto", "darwin", "omarchy"), default="auto")
    psvc.add_argument(
        "--mode",
        choices=("this-machine", "universal"),
        default="this-machine",
        help="Default overnight optimization mode for generated background service (default: 'this-machine')",
    )
    psvc.add_argument("--write", action="store_true", help="Write service files into ~/Library/LaunchAgents or ~/.config/")

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    state_dir = Path(args.state_dir).expanduser()
    overlay_root = Path(args.overlay_root).expanduser()
    ledger = AutopilotLedger(state_dir / "ledger.sqlite3")
    installer = OneClickInstaller(ledger, overlay_root=overlay_root)

    if args.cmd == "watch":
        rec = create_host_recorder(state_dir)
        it = 0
        while True:
            if it % 60 == 0:
                installer.sweep_stale_upgrades()
            samples = rec.sample_processes()
            n_up = ledger.ingest_samples(
                samples,
                treat_first_sighting_as_delta=bool(args.bootstrap_current and it == 0),
            )
            it += 1
            print(f"[{time.strftime('%H:%M:%S')}] sampled={len(samples)} updated_binaries={n_up}", flush=True)

            if args.auto_overnight and it % 20 == 0:
                last_ovr = float(ledger.get_meta("last_overnight_ts", "0") or 0.0)
                if (time.time() - last_ovr) >= 18.0 * 3600.0:
                    runner = OvernightRunner(
                        OvernightConfig(state_dir=state_dir, portability=args.mode),
                        ledger=ledger,
                    )
                    ready, _ = runner.check_overnight_ready()
                    if ready:
                        cycle = runner.execute_overnight_cycle()
                        (state_dir / "morning_report.html").write_text(
                            generate_morning_report_html(ledger, installer), encoding="utf-8"
                        )
                        print(f"[{time.strftime('%H:%M:%S')}] auto-overnight finished: promoted={cycle.get('promoted_count')}", flush=True)

            if args.iterations > 0 and it >= args.iterations:
                break
            time.sleep(max(0.2, args.interval))
        return 0

    if args.cmd == "top":
        installer.sweep_stale_upgrades()
        if args.snapshot_now:
            rec = create_host_recorder(state_dir)
            ledger.ingest_samples(rec.sample_processes(), treat_first_sighting_as_delta=True)
        cfg = OvernightConfig(
            state_dir=state_dir,
            min_consumer_seconds=args.min_seconds,
            max_targets_per_night=args.limit,
        )
        runner = OvernightRunner(cfg, ledger=ledger)
        plan = runner.discover_ranked_plan(limit=args.limit)
        if args.json:
            print(json.dumps(plan, indent=2))
        else:
            print(f"Host: {plan['host']['platform_kind']} ({plan['host']['arch']}) | Ready: {plan['overnight_ready']} ({plan['overnight_ready_reason']})")
            print("\nTop Optimizable Consumers:")
            for item in plan["optimizable_targets"]:
                u, t, r = item["usage"], item["target"], item["route"]
                print(
                    f"  - {t['bin_name']:20s} CPU={u['cpu_seconds']:7.1f}s  GPU={u['gpu_seconds']:6.1f}s  "
                    f"[{t['source_kind']}:{t['package_or_repo']}] -> {r['tool']} ({r['route']})"
                )
            if plan["closed_source_consumers"]:
                print(f"\nSkipped Non-Optimizable / Closed-Source Consumers ({len(plan['closed_source_consumers'])}):")
                for item in plan["closed_source_consumers"][:5]:
                    u, t = item["usage"], item["target"]
                    print(f"  - {t['bin_name']:20s} CPU={u['cpu_seconds']:7.1f}s  GPU={u['gpu_seconds']:6.1f}s  ({t['reason']})")
        return 0

    if args.cmd == "resolve":
        rt = SourceResolver().resolve(args.exe_path)
        print(json.dumps(rt.to_dict(), indent=2))
        return 0 if rt.optimizable else 1

    if args.cmd == "run-overnight":
        installer.sweep_stale_upgrades()
        cfg = OvernightConfig(
            state_dir=state_dir,
            llm_api_base=args.llm_api_base,
            llm_model=args.llm_model,
            allow_paid_cloud=args.allow_paid_cloud,
            min_idle_seconds=args.min_idle_seconds,
            max_targets_per_night=args.max_targets,
            portability=args.mode,
            force_now=args.now,
        )
        runner = OvernightRunner(cfg, ledger=ledger)
        plan = runner.discover_ranked_plan(limit=max(15, args.max_targets * 3))
        if not plan["overnight_ready"]:
            print(json.dumps({"ok": False, "skipped": True, "reason": plan["overnight_ready_reason"]}, indent=2))
            return 0
        if args.dry_run:
            print(json.dumps({"ok": True, "dry_run": True, "plan": plan}, indent=2))
            return 0
        cycle = runner.execute_overnight_cycle()
        report_html_p = state_dir / "morning_report.html"
        report_html_p.write_text(generate_morning_report_html(ledger, installer), encoding="utf-8")
        cycle["morning_report_html"] = str(report_html_p)
        print(json.dumps(cycle, indent=2))
        return 0

    if args.cmd == "report":
        installer.sweep_stale_upgrades()
        if args.json:
            print(json.dumps(build_report_payload(ledger, installer), indent=2))
            return 0
        out_p = Path(args.out_html) if args.out_html else (state_dir / "morning_report.html")
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(generate_morning_report_html(ledger, installer), encoding="utf-8")
        print(str(out_p))
        return 0

    if args.cmd == "serve":
        serve_dashboard(ledger, installer, host=args.host, port=args.port)
        return 0

    if args.cmd == "install":
        res = installer.install(args.build_id)
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 2

    if args.cmd == "revert":
        res = installer.revert(args.build_id)
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 2

    if args.cmd == "install-service":
        plat = None if args.platform == "auto" else args.platform
        script_p = Path(__file__).resolve().parents[3] / "scripts/xray-autopilot"
        argv_cmd = (
            [sys.executable, str(script_p)]
            if script_p.is_file()
            else [sys.executable, "-m", "layerstream.autopilot.cli"]
        )
        cfgs = generate_service_configs(
            autopilot_argv=argv_cmd,
            state_dir=state_dir,
            platform_override=plat,
            mode=args.mode,
        )
        if args.write:
            written = []
            for rel, content in cfgs.items():
                dst = Path(rel).expanduser()
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_text(content, encoding="utf-8")
                written.append(str(dst))
            print(json.dumps({"ok": True, "written": written}, indent=2))
        else:
            print(json.dumps({"ok": True, "dry_run": True, "files": cfgs}, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
