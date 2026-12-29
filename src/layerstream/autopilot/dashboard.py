"""Morning PR Report & Loopback-Secured One-Click Install / Revert Web Dashboard (`127.0.0.1:8780`).

Security Hardening (`B-3`, `M-4`, `L-1`):
  - Binds strictly to loopback (`127.0.0.1`, `::1`, or `localhost`).
  - Validates the HTTP `Host` header on EVERY `GET` and `POST` request against the exact bound port
    allowlist (`127.0.0.1:<port>`, `localhost:<port>`, `[::1]:<port>`), defeating DNS Rebinding attacks.
  - Requires a non-empty matching loopback `Origin` header + per-boot `X-Xray-CSRF` token on `POST`
    and rejects `Sec-Fetch-Site: cross-site`.
  - Pure read-only `GET` handlers (zero filesystem/DB mutation on `GET`) and zero external CDN/font requests.
"""
from __future__ import annotations

import html
import json
import platform
import secrets
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .flight_recorder import AutopilotLedger
from .installer import OneClickInstaller
from .source_resolver import SourceResolver


def _fmt_duration(seconds: float) -> str:
    if seconds >= 3600:
        return f"{seconds / 3600.0:.1f}h"
    if seconds >= 60:
        return f"{seconds / 60.0:.1f}m"
    return f"{seconds:.1f}s"


def build_report_payload(
    ledger: AutopilotLedger,
    installer: OneClickInstaller,
    resolver: SourceResolver | None = None,
) -> dict[str, Any]:
    """Assemble full structured payload for static HTML export and live dashboard (pure read-only, `B-3`)."""
    res = resolver or SourceResolver()
    builds = ledger.list_builds()
    consumers = ledger.top_consumers(limit=25)
    usage_by_exe = {c["exe_path"]: c for c in consumers}

    enriched_builds: list[dict[str, Any]] = []
    est_daily_saved_s = 0.0
    for b in builds:
        patch_txt = ""
        pp = Path(str(b.get("patch_path") or ""))
        if pp.is_file():
            patch_txt = pp.read_text(encoding="utf-8", errors="replace")[:24000]
        pr_txt = ""
        prp = Path(str(b.get("pr_summary_path") or ""))
        if prp.is_file():
            pr_txt = prp.read_text(encoding="utf-8", errors="replace")[:12000]

        u = usage_by_exe.get(b["exe_path"]) or {}
        observed_s = float(u.get("combined_seconds") or 0.0)
        sp = max(1.0, float(b.get("speedup_x") or 1.0))
        saved_s = observed_s * (1.0 - 1.0 / sp) if sp > 1.0 else 0.0
        est_daily_saved_s += saved_s
        enriched_builds.append(
            {
                **b,
                "observed_runtime_s": round(observed_s, 2),
                "estimated_saved_s": round(saved_s, 2),
                "patch_preview": patch_txt,
                "pr_markdown": pr_txt,
            }
        )

    optimizable_rows: list[dict[str, Any]] = []
    closed_rows: list[dict[str, Any]] = []
    for c in consumers:
        rt = res.resolve(c["exe_path"])
        entry = {**c, "resolved": rt.to_dict()}
        if rt.optimizable:
            optimizable_rows.append(entry)
        else:
            closed_rows.append(entry)

    host_label = (
        f"Apple Silicon macOS ({platform.machine()})"
        if platform.system() == "Darwin"
        else f"Omarchy Linux ({platform.machine()})"
    )
    return {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "host_label": host_label,
        "path_snippet": installer.path_export_snippet(),
        "total_verified_prs": len(enriched_builds),
        "installed_count": sum(1 for b in enriched_builds if b.get("installed")),
        "estimated_daily_saved_s": round(est_daily_saved_s, 2),
        "builds": enriched_builds,
        "optimizable_consumers": optimizable_rows,
        "closed_source_consumers": closed_rows,
    }


def generate_morning_report_html(
    ledger: AutopilotLedger,
    installer: OneClickInstaller,
    *,
    csrf_token: str = "",
    live_server: bool = False,
) -> str:
    """Render the zero-external-request Morning PR Report & One-Click Install HTML (`L-1`)."""
    payload = build_report_payload(ledger, installer)
    data_json = json.dumps(payload).replace("</", "<\\/")
    esc = html.escape

    cards_html: list[str] = []
    for idx, b in enumerate(payload["builds"]):
        is_univ = b["optimization_scope"].startswith("UNIVERSAL")
        scope_cls = "badge-universal" if is_univ else "badge-local"
        scope_lbl = "UNIVERSAL · UPSTREAM PR READY" if is_univ else "THIS MACHINE ONLY · LOCAL TURBO"
        inst = bool(b.get("installed"))
        sp = float(b["speedup_x"])
        pct = (sp - 1.0) * 100.0
        bid = esc(str(b["build_id"]))
        saved_lbl = _fmt_duration(float(b["estimated_saved_s"])) if b["estimated_saved_s"] > 0 else "—"
        btn_html = (
            f'<button class="action-btn btn-revert" data-action="revert" data-id="{bid}">'
            f'INSTALLED · CLICK TO REVERT TO STOCK</button>'
            if inst
            else f'<button class="action-btn btn-install" data-action="install" data-id="{bid}">'
            f'ONE-CLICK INSTALL ({esc(b["bin_name"])})</button>'
        )
        if not live_server:
            cli_cmd = f"xray-autopilot revert {bid}" if inst else f"xray-autopilot install {bid}"
            btn_html = f'<code class="cli-pill">{esc(cli_cmd)}</code>'

        cards_html.append(
            f"""
            <article class="pr-card" style="animation-delay:{idx * 70}ms" id="card-{bid}">
              <div class="pr-card-top">
                <div>
                  <div class="badge-row">
                    <span class="tool-tag">{esc(b["xray_tool"])}</span>
                    <span class="scope-badge {scope_cls}">{scope_lbl}</span>
                    <span class="parity-tag">{esc(b["parity_verdict"])} · TESTS PASS</span>
                  </div>
                  <h3 class="pr-title">{esc(b["bin_name"])} <span class="pkg-sub">({esc(b["package_or_repo"])})</span></h3>
                  <p class="pr-headline">{esc(b["summary_headline"])}</p>
                </div>
                <div class="speedup-dial">
                  <div class="sp-value">{sp:.2f}<span>x</span></div>
                  <div class="sp-sub">+{pct:.1f}% · 95% CI [{b["speedup_ci_low"]:.2f}x, {b["speedup_ci_high"]:.2f}x]</div>
                  <div class="sp-ms">{b["baseline_ms"]:.2f} ms &rarr; {b["candidate_ms"]:.2f} ms</div>
                </div>
              </div>
              <div class="pr-meta-strip">
                <div><span class="k">STOCK PATH</span> <code>{esc(b["exe_path"])}</code></div>
                <div><span class="k">EST. DAILY SAVED</span> <strong>{esc(saved_lbl)}</strong></div>
                <div class="action-slot">{btn_html}</div>
              </div>
              <details class="dossier-drawer">
                <summary>Inspect Local PR Dossier &amp; Unified Diff (Prepared Locally — Not Submitted)</summary>
                <div class="drawer-grid">
                  <pre class="code-pane">{esc(b["pr_markdown"] or "No PR markdown recorded.")}</pre>
                  <pre class="code-pane diff-pane">{esc(b["patch_preview"] or "No git diff recorded.")}</pre>
                </div>
              </details>
            </article>
            """
        )

    empty_builds = (
        '<div class="empty-panel">No verified optimization builds recorded yet. '
        "Leave <code>xray-autopilot watch</code> running today and let <code>run-overnight</code> "
        "synthesize &amp; ABBA-verify candidates tonight.</div>"
    )

    opt_rows_html = "".join(
        f"<tr>"
        f"<td><strong>{esc(r['comm'])}</strong><div class='dim-path'>{esc(r['exe_path'])}</div></td>"
        f"<td><code>{esc(r['resolved']['source_kind'])}</code> · {esc(r['resolved']['package_or_repo'])}</td>"
        f"<td class='num'>{_fmt_duration(r['cpu_seconds'])}</td>"
        f"<td class='num'>{_fmt_duration(r['gpu_seconds'])}</td>"
        f"</tr>"
        for r in payload["optimizable_consumers"]
    ) or "<tr><td colspan='4' class='dim-path'>No optimizable consumers sampled yet.</td></tr>"

    closed_rows_html = "".join(
        f"<tr>"
        f"<td>{esc(r['comm'])}<div class='dim-path'>{esc(r['exe_path'])}</div></td>"
        f"<td class='dim-path'>{esc(r['resolved']['reason'])}</td>"
        f"<td class='num'>{_fmt_duration(r['cpu_seconds'])}</td>"
        f"<td class='num'>{_fmt_duration(r['gpu_seconds'])}</td>"
        f"</tr>"
        for r in payload["closed_source_consumers"][:10]
    ) or "<tr><td colspan='4' class='dim-path'>None sampled.</td></tr>"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>X-Ray Autopilot · Morning Hardware Dossier</title>
<style>
  :root {{
    --bg-deep: #090C10;
    --bg-panel: #10151D;
    --bg-elev: #161D28;
    --line: #232E3F;
    --line-bright: #35465F;
    --ink: #ECF1F8;
    --ink-muted: #8E9CB2;
    --amber: #E8A838;
    --amber-soft: rgba(232, 168, 56, 0.14);
    --emerald: #27D17F;
    --emerald-soft: rgba(39, 209, 127, 0.14);
    --crimson: #F0645A;
    --serif: 'Iowan Old Style', 'Palatino Linotype', 'Book Antiqua', 'Georgia', serif;
    --body: 'Charter', 'Iowan Old Style', 'Georgia', serif;
    --mono: 'IBM Plex Mono', 'JetBrains Mono', 'SFMono-Regular', 'Menlo', ui-monospace, monospace;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background-color: var(--bg-deep);
    background-image:
      linear-gradient(to right, rgba(53, 70, 95, 0.14) 1px, transparent 1px),
      linear-gradient(to bottom, rgba(53, 70, 95, 0.14) 1px, transparent 1px),
      radial-gradient(circle at 84% 8%, rgba(232, 168, 56, 0.11), transparent 42%),
      radial-gradient(circle at 12% 20%, rgba(39, 209, 127, 0.08), transparent 38%);
    background-size: 36px 36px, 36px 36px, 100% 100%, 100% 100%;
    color: var(--ink);
    font-family: var(--mono);
    font-size: 13px;
    line-height: 1.55;
  }}
  .shell {{ max-width: 1220px; margin: 0 auto; padding: 36px 28px 72px; }}
  header.masthead {{
    display: grid;
    grid-template-columns: 1.5fr 1fr;
    gap: 24px;
    padding-bottom: 26px;
    border-bottom: 1px solid var(--line-bright);
    margin-bottom: 30px;
  }}
  .eyebrow {{
    color: var(--amber);
    letter-spacing: 0.14em;
    font-size: 11px;
    text-transform: uppercase;
    margin-bottom: 8px;
  }}
  h1 {{
    font-family: var(--serif);
    font-size: 36px;
    font-weight: 700;
    line-height: 1.1;
    margin: 0 0 10px;
    letter-spacing: -0.02em;
  }}
  .lede {{
    font-family: var(--body);
    font-size: 17px;
    color: var(--ink-muted);
    margin: 0;
  }}
  .kpi-cluster {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 12px;
    align-self: center;
  }}
  .kpi {{
    background: var(--bg-panel);
    border: 1px solid var(--line);
    padding: 14px 16px;
    position: relative;
  }}
  .kpi::before {{
    content: "";
    position: absolute;
    top: 0; left: 0; right: 0; height: 2px;
    background: var(--emerald);
  }}
  .kpi.amber::before {{ background: var(--amber); }}
  .kpi-val {{ font-size: 24px; font-weight: 600; color: var(--ink); }}
  .kpi-lbl {{ font-size: 10px; letter-spacing: 0.1em; color: var(--ink-muted); text-transform: uppercase; }}
  .path-bar {{
    background: var(--bg-panel);
    border: 1px solid var(--line);
    padding: 10px 16px;
    margin-bottom: 28px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
  }}
  .path-bar code {{ color: var(--amber); }}
  h2.sec-head {{
    font-family: var(--serif);
    font-size: 21px;
    margin: 34px 0 14px;
    display: flex;
    align-items: baseline;
    gap: 12px;
  }}
  h2.sec-head span {{ font-family: var(--mono); font-size: 11px; color: var(--ink-muted); font-weight: 400; }}
  @keyframes riseIn {{
    from {{ opacity: 0; transform: translateY(10px); }}
    to {{ opacity: 1; transform: translateY(0); }}
  }}
  .pr-card {{
    background: var(--bg-panel);
    border: 1px solid var(--line-bright);
    margin-bottom: 18px;
    padding: 20px 22px;
    animation: riseIn 0.38s ease-out both;
    box-shadow: 0 14px 34px rgba(0, 0, 0, 0.38);
  }}
  .pr-card-top {{
    display: grid;
    grid-template-columns: 1fr auto;
    gap: 20px;
    align-items: start;
  }}
  .badge-row {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 10px; }}
  .tool-tag {{
    background: var(--bg-elev);
    border: 1px solid var(--line-bright);
    padding: 2px 9px;
    font-size: 11px;
    color: var(--ink);
  }}
  .scope-badge {{ padding: 2px 9px; font-size: 11px; font-weight: 600; }}
  .badge-universal {{ background: var(--emerald-soft); color: var(--emerald); border: 1px solid rgba(39, 209, 127, 0.4); }}
  .badge-local {{ background: var(--amber-soft); color: var(--amber); border: 1px solid rgba(232, 168, 56, 0.45); }}
  .parity-tag {{ color: var(--ink-muted); font-size: 11px; padding: 2px 6px; }}
  .pr-title {{ font-family: var(--serif); font-size: 23px; margin: 0 0 6px; }}
  .pkg-sub {{ font-family: var(--mono); font-size: 13px; color: var(--ink-muted); font-weight: 400; }}
  .pr-headline {{ font-family: var(--body); font-size: 16px; color: #C8D3E3; margin: 0; }}
  .speedup-dial {{
    text-align: right;
    background: var(--bg-elev);
    border: 1px solid var(--line);
    padding: 12px 16px;
    min-width: 215px;
  }}
  .sp-value {{ font-size: 32px; font-weight: 600; color: var(--emerald); line-height: 1; }}
  .sp-value span {{ font-size: 18px; color: var(--ink-muted); }}
  .sp-sub {{ font-size: 11px; color: var(--ink-muted); margin-top: 6px; }}
  .sp-ms {{ font-size: 11px; color: var(--amber); margin-top: 2px; }}
  .pr-meta-strip {{
    margin-top: 16px;
    padding-top: 14px;
    border-top: 1px solid var(--line);
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 14px;
  }}
  .pr-meta-strip .k {{ color: var(--ink-muted); font-size: 10px; letter-spacing: 0.08em; margin-right: 6px; }}
  .action-btn {{
    font-family: var(--mono);
    font-size: 12px;
    font-weight: 600;
    padding: 9px 16px;
    cursor: pointer;
    border: 1px solid transparent;
    transition: transform 0.12s ease, filter 0.12s ease;
  }}
  .action-btn:hover {{ transform: translateY(-1px); filter: brightness(1.08); }}
  .btn-install {{ background: var(--emerald); color: #04130B; }}
  .btn-revert {{ background: transparent; color: var(--amber); border-color: var(--amber); }}
  .cli-pill {{ background: var(--bg-elev); padding: 6px 10px; border: 1px solid var(--line); color: var(--emerald); }}
  details.dossier-drawer {{ margin-top: 14px; }}
  details.dossier-drawer summary {{
    cursor: pointer;
    color: var(--ink-muted);
    font-size: 12px;
    user-select: none;
  }}
  .drawer-grid {{
    display: grid;
    grid-template-columns: 1fr 1.3fr;
    gap: 12px;
    margin-top: 10px;
  }}
  .code-pane {{
    background: #07090D;
    border: 1px solid var(--line);
    padding: 12px;
    overflow-x: auto;
    max-height: 320px;
    font-size: 11.5px;
    margin: 0;
    color: #C7D3E3;
  }}
  table.ledger-tbl {{
    width: 100%;
    border-collapse: collapse;
    background: var(--bg-panel);
    border: 1px solid var(--line);
  }}
  table.ledger-tbl th, table.ledger-tbl td {{
    padding: 10px 14px;
    border-bottom: 1px solid var(--line);
    text-align: left;
    vertical-align: top;
  }}
  table.ledger-tbl th {{
    font-size: 10px;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--ink-muted);
    background: var(--bg-elev);
  }}
  table.ledger-tbl td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .dim-path {{ color: var(--ink-muted); font-size: 11px; word-break: break-all; }}
  .empty-panel {{
    background: var(--bg-panel);
    border: 1px dashed var(--line-bright);
    padding: 24px;
    color: var(--ink-muted);
  }}
  .two-col {{ display: grid; grid-template-columns: 1.2fr 1fr; gap: 20px; }}
  @media (max-width: 900px) {{
    header.masthead, .pr-card-top, .drawer-grid, .two-col {{ grid-template-columns: 1fr; }}
    .speedup-dial {{ text-align: left; }}
  }}
</style>
</head>
<body>
<div class="shell">
  <header class="masthead">
    <div>
      <div class="eyebrow">X-RAY AUTOPILOT · {esc(payload["host_label"])} · $0.00 LOCAL</div>
      <h1>Morning Optimization Dossier</h1>
      <p class="lede">Hardware-verified PRs synthesized overnight from your machine’s top CPU &amp; GPU consumers. One-click overlay install preserves stock packages and reverts in &lt;10 ms.</p>
    </div>
    <div class="kpi-cluster">
      <div class="kpi">
        <div class="kpi-val">{payload["total_verified_prs"]}</div>
        <div class="kpi-lbl">Verified PRs</div>
      </div>
      <div class="kpi">
        <div class="kpi-val" id="kpi-installed">{payload["installed_count"]}</div>
        <div class="kpi-lbl">Installed Live</div>
      </div>
      <div class="kpi amber">
        <div class="kpi-val">{esc(_fmt_duration(payload["estimated_daily_saved_s"]))}</div>
        <div class="kpi-lbl">Est. Saved / Day</div>
      </div>
    </div>
  </header>

  <div class="path-bar">
    <span>Overlay PATH shim (prepend once in <code>~/.zshrc</code> or <code>~/.bashrc</code>): <code>{esc(payload["path_snippet"])}</code></span>
    <span class="dim-path">Generated {esc(payload["generated_at"])}</span>
  </div>

  <h2 class="sec-head">Verified Overnight PRs <span>Palindromic ABBA + Full Test Suite Passed</span></h2>
  {"".join(cards_html) if cards_html else empty_builds}

  <div class="two-col">
    <section>
      <h2 class="sec-head">Tracked Optimizable Consumers <span>Source-Resolved</span></h2>
      <table class="ledger-tbl">
        <thead><tr><th>Binary</th><th>Resolved Source</th><th>CPU</th><th>GPU</th></tr></thead>
        <tbody>{opt_rows_html}</tbody>
      </table>
    </section>
    <section>
      <h2 class="sec-head">Non-Optimizable &amp; Closed-Source Consumers <span>Skipped Safely</span></h2>
      <table class="ledger-tbl">
        <thead><tr><th>Binary</th><th>Why Skipped</th><th>CPU</th><th>GPU</th></tr></thead>
        <tbody>{closed_rows_html}</tbody>
      </table>
    </section>
  </div>
</div>
<script>
window.__XRAY_REPORT__ = {data_json};
const CSRF = {json.dumps(csrf_token)};
document.querySelectorAll('.action-btn').forEach(btn => {{
  btn.addEventListener('click', async () => {{
    const action = btn.dataset.action;
    const buildId = btn.dataset.id;
    btn.disabled = true;
    const prev = btn.textContent;
    btn.textContent = action === 'install' ? 'INSTALLING & SIGNING...' : 'REVERTING...';
    try {{
      const res = await fetch('/api/' + action, {{
        method: 'POST',
        headers: {{ 'Content-Type': 'application/json', 'X-Xray-CSRF': CSRF }},
        body: JSON.stringify({{ build_id: buildId }})
      }});
      const out = await res.json();
      if (!out.ok) {{
        alert('X-Ray Installer refused: ' + (out.error || out.error_code));
        btn.textContent = prev;
        btn.disabled = false;
        return;
      }}
      window.location.reload();
    }} catch (err) {{
      alert('Request failed: ' + err);
      btn.textContent = prev;
      btn.disabled = false;
    }}
  }});
}});
</script>
</body>
</html>
"""


_CSP_HEADER = (
    "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
    "connect-src 'self'; img-src 'self' data:; frame-ancestors 'none'"
)


def create_dashboard_server(
    ledger: AutopilotLedger,
    installer: OneClickInstaller,
    *,
    host: str = "127.0.0.1",
    port: int = 8780,
) -> tuple[ThreadingHTTPServer, str]:
    """Create a loopback-only HTTP server with DNS-rebinding `Host` defense + mandatory `Origin` + CSRF (`B-3`, `M-4`)."""
    if host not in ("127.0.0.1", "::1", "localhost"):
        raise ValueError(
            f"Security guard: dashboard exposes one-click binary install and must bind loopback, got {host!r}"
        )
    installer.sweep_stale_upgrades()
    csrf_token = secrets.token_urlsafe(24)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            _ = (fmt, args)

        def _allowed_hosts_and_origins(self) -> tuple[set[str], set[str]]:
            bound_port = int(self.server.server_address[1])
            hosts = {
                f"127.0.0.1:{bound_port}",
                f"localhost:{bound_port}",
                f"[::1]:{bound_port}",
            }
            if bound_port == 80:
                hosts |= {"127.0.0.1", "localhost", "[::1]"}
            origins = {f"http://{h}" for h in hosts}
            return hosts, origins

        def _send_security_headers(self) -> None:
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", _CSP_HEADER)

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self._send_security_headers()
            self.end_headers()
            self.wfile.write(raw)

        def _verify_host_against_dns_rebinding(self) -> bool:
            allowed_hosts, _ = self._allowed_hosts_and_origins()
            got_host = (self.headers.get("Host") or "").strip().lower()
            if got_host not in allowed_hosts:
                self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "host_rebinding_blocked"})
                return False
            return True

        def do_GET(self) -> None:  # noqa: N802
            if not self._verify_host_against_dns_rebinding():
                return
            if self.path in ("/", "/index.html"):
                body = generate_morning_report_html(
                    ledger, installer, csrf_token=csrf_token, live_server=True
                ).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self._send_security_headers()
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/api/report":
                self._send_json(HTTPStatus.OK, build_report_payload(ledger, installer))
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "not_found"})

        def do_POST(self) -> None:  # noqa: N802
            if not self._verify_host_against_dns_rebinding():
                return
            if self.path not in ("/api/install", "/api/revert"):
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "not_found"})
                return

            got_csrf = self.headers.get("X-Xray-CSRF", "")
            if not secrets.compare_digest(got_csrf, csrf_token):
                self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "invalid_csrf_token"})
                return

            # `B-3` & `M-4`: Mandatory non-empty loopback `Origin` + `Sec-Fetch-Site` check
            _, allowed_origins = self._allowed_hosts_and_origins()
            origin = (self.headers.get("Origin") or "").strip().lower()
            sec_site = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
            if not origin or origin not in allowed_origins or sec_site == "cross-site":
                self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "cross_origin_blocked"})
                return

            nbytes = int(self.headers.get("Content-Length") or 0)
            if nbytes <= 0 or nbytes > 16384:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "invalid_payload_length"})
                return
            try:
                req = json.loads(self.rfile.read(nbytes).decode("utf-8"))
                build_id = str(req.get("build_id") or "").strip()
            except (ValueError, UnicodeDecodeError):
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "invalid_json"})
                return

            res = installer.install(build_id) if self.path == "/api/install" else installer.revert(build_id)
            self._send_json(HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST, res)

    srv = ThreadingHTTPServer((host, port), Handler)
    return srv, csrf_token


def serve_dashboard(
    ledger: AutopilotLedger,
    installer: OneClickInstaller,
    *,
    host: str = "127.0.0.1",
    port: int = 8780,
) -> None:
    srv, _ = create_dashboard_server(ledger, installer, host=host, port=port)
    actual_port = srv.server_address[1]
    print(f"X-Ray Autopilot Morning Dashboard serving at http://{host}:{actual_port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
