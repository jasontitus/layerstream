#!/usr/bin/env python3
"""Generate publication-grade 2x Retina editorial charts (SVG + PNG via rsvg-convert -z 2.0)
for Looped DeepSeek-V4.1-Flash-1214 (Uniform 64K Cloud Native-FP8 + Local Mac 2.7-Bit STQ).

Follows the editorial dark-slate design system of:
  - loopedqwen/scripts/generate_release_charts.py
  - loopedqwen-next-local/scripts/generate_issue3_tweet_chart.py

Outputs into `docs/blog/assets/`:
  1. 01_hero_dsv41_1214_benchmark.{svg,png}           (1400x880 -> 2800x1760)
  2. 02_recurrence_lift_and_token_efficiency.{svg,png} (1400x780 -> 2800x1560)
  3. tweet_card_01_dsv41_1214_hero.{svg,png}           (1200x675 -> 2400x1350)
  4. tweet_card_02_same_adapter_ablation.{svg,png}     (1200x675 -> 2400x1350)
"""
from __future__ import annotations

import html
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "blog" / "assets"
OUT.mkdir(parents=True, exist_ok=True)

# ── Editorial Dark-Slate Research Palette ───────────────────────────────────
BG = "#090E1C"
PANEL = "#11182C"
PANEL_ALT = "#162038"
PANEL_HI = "#0E1F36"
BORDER = "#243154"
GRID = "#1E2B4A"
TRACK = "#18233E"

TEXT = "#F8FAFC"
LIGHT = "#E2E8F0"
MUTED = "#94A3B8"
SUBTLE = "#64748B"

C_STOCK = "#94A3B8"
C_STOCK_FILL = "#475569"
C_ADP = "#FBBF24"       # Unlooped T=1 w/ Same Adapter (Control)
C_CYAN = "#38BDF8"      # Looped T=2 + Phase-Gate (Hero)
C_VIOLET = "#A78BFA"    # Recurrent Core / T=3
C_GREEN = "#34D399"     # Positive lift / token reduction
C_CORAL = "#FB7185"     # Honest negative delta / trade-off

FONT_SANS = "SF Pro Display, -apple-system, Helvetica Neue, Arial, sans-serif"
FONT_MONO = "SF Mono, Menlo, monospace"


def esc(s: str) -> str:
    return html.escape(s, quote=True)


def render_svg_to_png(svg_text: str, stem: str, zoom: float = 2.0) -> Path:
    svg_path = OUT / f"{stem}.svg"
    png_path = OUT / f"{stem}.png"
    svg_path.write_text(svg_text, encoding="utf-8")
    subprocess.run(
        ["rsvg-convert", "-z", str(zoom), str(svg_path), "-o", str(png_path)],
        check=True,
    )
    print(f"Rendered {png_path} ({png_path.stat().st_size // 1024} KB)")
    return png_path


def common_defs() -> str:
    return f"""  <defs>
    <linearGradient id="bgGrad" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#080D1A"/>
      <stop offset="55%" stop-color="#0D1528"/>
      <stop offset="100%" stop-color="#090F1E"/>
    </linearGradient>
    <radialGradient id="topGlow" cx="18%" cy="0%" r="58%">
      <stop offset="0%" stop-color="#38BDF8" stop-opacity="0.14"/>
      <stop offset="100%" stop-color="#38BDF8" stop-opacity="0"/>
    </radialGradient>
    <radialGradient id="rightGlow" cx="88%" cy="18%" r="50%">
      <stop offset="0%" stop-color="#A78BFA" stop-opacity="0.10"/>
      <stop offset="100%" stop-color="#A78BFA" stop-opacity="0"/>
    </radialGradient>
    <linearGradient id="cyanGrad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#0284C7"/>
      <stop offset="100%" stop-color="#38BDF8"/>
    </linearGradient>
    <linearGradient id="amberGrad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#B45309"/>
      <stop offset="100%" stop-color="#F59E0B"/>
    </linearGradient>
    <linearGradient id="greenGrad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#059669"/>
      <stop offset="100%" stop-color="#34D399"/>
    </linearGradient>
    <linearGradient id="greenLeftGrad" x1="1" y1="0" x2="0" y2="0">
      <stop offset="0%" stop-color="#059669"/>
      <stop offset="100%" stop-color="#34D399"/>
    </linearGradient>
    <linearGradient id="violetGrad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#6D28D9"/>
      <stop offset="100%" stop-color="#A78BFA"/>
    </linearGradient>
    <linearGradient id="coralGrad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#BE123C"/>
      <stop offset="100%" stop-color="#FB7185"/>
    </linearGradient>
    <marker id="arrowCyan" viewBox="0 0 10 10" refX="8" refY="5" markerUnits="userSpaceOnUse" markerWidth="11" markerHeight="11" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.8 5 L 0 8.5 z" fill="{C_CYAN}"/>
    </marker>
    <marker id="arrowViolet" viewBox="0 0 10 10" refX="8" refY="5" markerUnits="userSpaceOnUse" markerWidth="11" markerHeight="11" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.8 5 L 0 8.5 z" fill="{C_VIOLET}"/>
    </marker>
    <marker id="arrowGreen" viewBox="0 0 10 10" refX="8" refY="5" markerUnits="userSpaceOnUse" markerWidth="11" markerHeight="11" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.8 5 L 0 8.5 z" fill="{C_GREEN}"/>
    </marker>
    <marker id="arrowAmber" viewBox="0 0 10 10" refX="8" refY="5" markerUnits="userSpaceOnUse" markerWidth="11" markerHeight="11" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.8 5 L 0 8.5 z" fill="{C_ADP}"/>
    </marker>
  </defs>"""


def editorial_shell(
    w: int,
    h: int,
    kicker: str,
    title: str,
    subtitle: str,
    body: str,
    footer_left: str,
    footer_right: str = "github.com/jasontitus/layerstream",
    title_size: float = 28.5,
) -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">
{common_defs()}
  <rect width="{w}" height="{h}" fill="url(#bgGrad)"/>
  <rect width="{w}" height="{h}" fill="url(#topGlow)"/>
  <rect width="{w}" height="{h}" fill="url(#rightGlow)"/>

  <!-- Editorial Header -->
  <rect x="40" y="27" width="10" height="10" rx="2.5" fill="{C_CYAN}"/>
  <text x="58" y="36" font-family="{FONT_MONO}" font-size="12.5" font-weight="700" letter-spacing="1.4" fill="{C_CYAN}">{esc(kicker)}</text>
  <text x="40" y="71" font-family="{FONT_SANS}" font-size="{title_size}" font-weight="700" fill="{TEXT}" letter-spacing="-0.4">{esc(title)}</text>
  <text x="40" y="97" font-family="{FONT_SANS}" font-size="15" font-weight="400" fill="{MUTED}">{esc(subtitle)}</text>
  <line x1="40" y1="112" x2="{w - 40}" y2="112" stroke="{BORDER}" stroke-width="1"/>

  {body}

  <!-- Editorial Footer -->
  <line x1="40" y1="{h - 38}" x2="{w - 40}" y2="{h - 38}" stroke="{BORDER}" stroke-width="1"/>
  <text x="40" y="{h - 16}" font-family="{FONT_MONO}" font-size="11.5" fill="{SUBTLE}">{esc(footer_left)}</text>
  <text x="{w - 40}" y="{h - 16}" text-anchor="end" font-family="{FONT_MONO}" font-size="11.5" fill="{MUTED}">{esc(footer_right)}</text>
</svg>
"""


# ════════════════════════════════════════════════════════════════════════════
# CHART 1: 01_hero_dsv41_1214_benchmark.png (1400x880 -> 2800x1760)
# ════════════════════════════════════════════════════════════════════════════
def chart_01_hero_benchmark() -> None:
    W, H = 1400, 960
    parts: list[str] = []

    # Legend Strip (y = 114 .. 144)
    ly = 133
    parts.append(f'<rect x="40" y="{ly - 9}" width="14" height="11" rx="2.5" fill="{C_STOCK_FILL}" stroke="{C_STOCK}" stroke-width="1"/>')
    parts.append(f'<text x="60" y="{ly}" font-family="{FONT_SANS}" font-size="13.2" font-weight="500" fill="{LIGHT}">Stock 1214 (T=1 · Base)</text>')

    parts.append(f'<rect x="248" y="{ly - 9}" width="14" height="11" rx="2.5" fill="url(#amberGrad)"/>')
    parts.append(f'<text x="268" y="{ly}" font-family="{FONT_SANS}" font-size="13.2" font-weight="600" fill="{C_ADP}">Unlooped T=1 w/ Same Adapter (Control)</text>')

    parts.append(f'<rect x="556" y="{ly - 9}" width="14" height="11" rx="2.5" fill="url(#cyanGrad)"/>')
    parts.append(f'<text x="576" y="{ly}" font-family="{FONT_SANS}" font-size="13.2" font-weight="700" fill="{C_CYAN}">Looped T=2 + Phase-Gate (Sidecar)</text>')

    parts.append(f'<text x="{W - 40}" y="{ly}" text-anchor="end" font-family="{FONT_MONO}" font-size="11.2" fill="{SUBTLE}">Greedy Paired Eval · % Accuracy + Total Tokens</text>')

    # Horizontal geometry shared across Zone A and Zone B
    panel_x, panel_w = 40, 1320
    label_x = 58
    bar_x = 376
    bar_w = 198  # x = 376 .. 574
    badge_x = 880
    badge_w = 462  # x = 880 .. 1342

    def map_bar(val: float, vmin: float, vmax: float) -> float:
        frac = max(0.02, min(1.0, (val - vmin) / (vmax - vmin)))
        return frac * bar_w

    # ── ZONE A: Cloud Native-FP8 Suites @ Uniform 64K (Zoomed 72% - 100%) ──
    za_y, za_h = 146, 562
    parts.append(f'<rect x="{panel_x}" y="{za_y}" width="{panel_w}" height="{za_h}" rx="13" fill="{PANEL}" stroke="{BORDER}" stroke-width="1.1"/>')
    parts.append(f'<text x="{label_x}" y="{za_y + 22}" font-family="{FONT_MONO}" font-size="11.5" font-weight="700" letter-spacing="1.0" fill="{C_CYAN}">CLOUD NATIVE-FP8 EVALUATION @ UNIFORM 64K · ZOOMED AXIS (72% – 100%)</text>')
    parts.append(f'<text x="{badge_x}" y="{za_y + 22}" font-family="{FONT_MONO}" font-size="11.5" font-weight="700" letter-spacing="1.0" fill="{C_GREEN}">PAIRED LIFT (% / pp) &amp; TOKEN COUNT DELTA</text>')
    parts.append(f'<line x1="{panel_x + 16}" y1="{za_y + 30}" x2="{panel_x + panel_w - 16}" y2="{za_y + 30}" stroke="{BORDER}" stroke-width="1"/>')

    za_min, za_max = 72.0, 100.0
    for tick in (72, 79, 86, 93, 100):
        gx = bar_x + (tick - za_min) / (za_max - za_min) * bar_w
        parts.append(f'<line x1="{gx:.1f}" y1="{za_y + 34}" x2="{gx:.1f}" y2="{za_y + za_h - 22}" stroke="{GRID}" stroke-width="1" stroke-dasharray="3,4"/>')
        parts.append(f'<text x="{gx:.1f}" y="{za_y + za_h - 7}" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.5" fill="{SUBTLE}">{tick}%</text>')

    zone_a_rows = [
        {
            "title": "All 6 Cloud FP8 Suites Combined",
            "sub1": "n=383 @ 64K · Complete FP8 Matrix",
            "sub2": "Aggregate headline across all 6 cloud suites",
            "highlight": True,
            "positive": True,
            "bars": [
                (91.9, "91.9%  (352/383, 2.20M tok)"),
                (89.3, "89.3%  (342/383, 2.58M tok)"),
                (92.7, "92.7%  (355/383, 2.17M tok)"),
            ],
            "badge1": "+3.4 pp (+3.8% rel) & -15.7% tok vs T=1-Adapter",
            "badge2": "+0.8 pp (+1.6 pp strict) & -1.1% tok vs Stock",
        },
        {
            "title": "Public 4-Suite Battery (333 Tasks)",
            "sub1": "n=333 @ 64K · GPQA + LCB53 + Olympiad + Agentic19",
            "sub2": "Standard 4-suite public reasoning & coding battery",
            "highlight": True,
            "positive": True,
            "bars": [
                (92.5, "92.5%  (308/333, 1.85M tok)"),
                (90.1, "90.1%  (300/333, 2.24M tok)"),
                (93.4, "93.4%  (311/333, 1.82M tok)"),
            ],
            "badge1": "+3.3 pp (+11 tasks, -33% err) & -18.5% tok vs T=1-Adapter",
            "badge2": "+0.9 pp (+3 tasks) & -1.5% tok vs Stock",
        },
        {
            "title": "Agentic19 Multi-Turn Repo Fixes",
            "sub1": "n=19 · Multi-turn repo bug-fixing",
            "sub2": "100% pass rate w/ one-third fewer tokens",
            "highlight": False,
            "positive": True,
            "bars": [
                (78.9, "78.9%  (15/19, 195.3K tok)"),
                (78.9, "78.9%  (15/19, 245.5K tok)"),
                (100.0, "100.0% (19/19, 162.6K tok)"),
            ],
            "badge1": "+21.1 pp (+26.7% rel) · -33.8% tok vs T=1-Adp",
            "badge2": "+21.1 pp (+4/19 tasks) & -16.8% tok vs Stock",
        },
        {
            "title": "GPQA Diamond Graduate Science",
            "sub1": "n=198 @ 64K · PhD science reasoning",
            "sub2": "Stock 1214 scores 181/198 (91.4%) @ 32K",
            "highlight": False,
            "positive": True,
            "bars": [
                (91.9, "91.9%  (182/198, 820.0K tok; 181/198 @ 32K)"),
                (89.4, "89.4%  (177/198, 1,028.3K tok)"),
                (92.4, "92.4%  (183/198, 844.1K tok)"),
            ],
            "badge1": "+3.0 pp (+6 tasks) & -17.9% tok vs T=1-Adp",
            "badge2": "+0.5 pp (+1.0 pp vs 32K) vs Stock",
        },
        {
            "title": "LiveCodeBench 53 Hard Coding",
            "sub1": "n=53 @ 64K · Competitive code",
            "sub2": "Eliminates +37% T=1-Adapter token bloat",
            "highlight": False,
            "positive": True,
            "bars": [
                (92.5, "92.5%  (49/53, 441.5K tok)"),
                (88.7, "88.7%  (47/53, 604.7K tok)"),
                (92.5, "92.5%  (49/53, 439.2K tok)"),
            ],
            "badge1": "+3.8 pp (+2 tasks) & -27.4% tok vs T=1-Adp",
            "badge2": "Tied (-0.5% tok) vs 64K Stock",
        },
        {
            "title": "Dev panel26 + Unseen blind_lcb24",
            "sub1": "n=50 @ 64K · Dev 24/26 + OOD 20/24",
            "sub2": "Evaluated w/ adaptive L35 T=3 + Halt gate",
            "highlight": False,
            "positive": True,
            "bars": [
                (88.0, "88.0%  (44/50, 345.2K tok)"),
                (84.0, "84.0%  (42/50, 339.3K tok)"),
                (88.0, "88.0%  (44/50, 316.3K tok w/ T=3+Halt)"),
            ],
            "badge1": "+4.0 pp (+2 tasks) & -6.8% tok vs T=1-Adp",
            "badge2": "-8.4% tok vs 64K Stock · +7.7 pp & -20.6% tok @ 16K",
        },
        {
            "title": "Olympiad Math 63 (Trade-Off Row)",
            "sub1": "n=63 @ 64K · AIME 25 + HMMT Feb 26",
            "sub2": "Higher strict finish (60 vs 58–59), -1 fair",
            "highlight": False,
            "positive": False,
            "bars": [
                (98.4, "98.4% fair (62/63; 59/63 strict, 395.3K tok)"),
                (96.8, "96.8% fair (61/63; 58/63 strict, 360.1K tok)"),
                (95.2, "95.2%  (60/63 fair & strict, 378.0K tok)"),
            ],
            "badge1": "-1.6 pp fair (+3.2 pp strict) vs T=1-Adp",
            "badge2": "-4.4% tok vs Stock (-3.2 pp fair / +1.6 pp strict)",
        },
    ]

    row_pitch = 72
    for idx, row in enumerate(zone_a_rows):
        ry = za_y + 34 + idx * row_pitch
        if row["highlight"]:
            parts.append(
                f'<rect x="{panel_x + 10}" y="{ry + 2}" width="{panel_w - 20}" height="{row_pitch - 5}" rx="8" fill="{PANEL_HI}" opacity="0.85"/>'
            )
        if idx > 0:
            parts.append(
                f'<line x1="{panel_x + 16}" y1="{ry}" x2="{panel_x + panel_w - 16}" y2="{ry}" stroke="{GRID}" stroke-width="1"/>'
            )

        # Left column suite labels
        title_col = C_CYAN if row["highlight"] else TEXT
        parts.append(f'<text x="{label_x}" y="{ry + 22}" font-family="{FONT_SANS}" font-size="14.5" font-weight="700" fill="{title_col}">{esc(row["title"])}</text>')
        parts.append(f'<text x="{label_x}" y="{ry + 39}" font-family="{FONT_MONO}" font-size="10.4" fill="{MUTED}">{esc(row["sub1"])}</text>')
        parts.append(f'<text x="{label_x}" y="{ry + 54}" font-family="{FONT_SANS}" font-size="11.0" fill="{SUBTLE}">{esc(row["sub2"])}</text>')

        # 3 horizontal bars (always consistent: Grey = Stock, Amber = T=1 Same Adapter, Cyan = Looped)
        bar_styles = [
            (C_STOCK_FILL, C_STOCK, "500", 14.5),
            ("url(#amberGrad)", C_ADP, "600", 14.5),
            ("url(#cyanGrad)", C_CYAN, "700", 16.0),
        ]
        by_offsets = [7, 26, 45]
        for bi, ((val, lbl), (fill, tcol, fw, bh), dy_off) in enumerate(zip(row["bars"], bar_styles, by_offsets)):
            by = ry + dy_off
            bw = map_bar(val, za_min, za_max)
            parts.append(f'<rect x="{bar_x}" y="{by}" width="{bar_w}" height="{bh}" rx="3.5" fill="{TRACK}" opacity="0.65"/>')
            stroke = f' stroke="#E0F2FE" stroke-width="1.0"' if bi == 2 and row["positive"] else ""
            parts.append(f'<rect x="{bar_x}" y="{by}" width="{bw:.1f}" height="{bh}" rx="3.5" fill="{fill}"{stroke}/>')
            parts.append(
                f'<text x="{bar_x + bw + 8:.1f}" y="{by + bh - 3.5:.1f}" font-family="{FONT_MONO}" font-size="10.7" font-weight="{fw}" fill="{tcol}">{esc(lbl)}</text>'
            )

        # Right delta badge pill
        pill_bg = "#0A2233" if row["positive"] else "#261321"
        pill_stroke = "#0EA5E9" if row["positive"] else C_CORAL
        b1_col = C_GREEN if row["positive"] else C_CORAL
        parts.append(
            f'<rect x="{badge_x}" y="{ry + 10}" width="{badge_w}" height="50" rx="9" fill="{pill_bg}" stroke="{pill_stroke}" stroke-opacity="0.6" stroke-width="1.1"/>'
        )
        parts.append(
            f'<text x="{badge_x + 14}" y="{ry + 30}" font-family="{FONT_MONO}" font-size="11.2" font-weight="700" fill="{b1_col}">{esc(row["badge1"])}</text>'
        )
        parts.append(
            f'<text x="{badge_x + 14}" y="{ry + 48}" font-family="{FONT_MONO}" font-size="10.8" font-weight="500" fill="{LIGHT}">{esc(row["badge2"])}</text>'
        )

    # ── ZONE B: Local Mac 2.7-Bit STQ (Full 0% - 100% Axis, Explicit Per-Bar Arm Labels + Inline Legend) ──
    zb_y, zb_h = 716, 196
    parts.append(f'<rect x="{panel_x}" y="{zb_y}" width="{panel_w}" height="{zb_h}" rx="13" fill="{PANEL}" stroke="{C_CYAN}" stroke-opacity="0.50" stroke-width="1.2"/>')
    parts.append(f'<text x="{label_x}" y="{zb_y + 21}" font-family="{FONT_MONO}" font-size="11.5" font-weight="700" letter-spacing="1.0" fill="{C_CYAN}">LOCAL MAC 2.7-BIT STQ · FULL AXIS (0% – 100%)</text>')

    # Inline color key right inside Zone B header so the reader never has to look back up
    k_y = zb_y + 21
    parts.append(f'<rect x="446" y="{k_y - 9}" width="11" height="9" rx="2" fill="{C_STOCK_FILL}" stroke="{C_STOCK}" stroke-width="0.8"/>')
    parts.append(f'<text x="462" y="{k_y}" font-family="{FONT_SANS}" font-size="11.5" fill="{LIGHT}">Stock T=1</text>')
    parts.append(f'<rect x="544" y="{k_y - 9}" width="11" height="9" rx="2" fill="url(#amberGrad)"/>')
    parts.append(f'<text x="560" y="{k_y}" font-family="{FONT_SANS}" font-size="11.5" font-weight="600" fill="{C_ADP}">T=1 Same Adapter</text>')
    parts.append(f'<rect x="690" y="{k_y - 9}" width="11" height="9" rx="2" fill="url(#cyanGrad)"/>')
    parts.append(f'<text x="706" y="{k_y}" font-family="{FONT_SANS}" font-size="11.5" font-weight="700" fill="{C_CYAN}">Looped T=2+PG</text>')

    parts.append(f'<text x="{badge_x}" y="{zb_y + 21}" font-family="{FONT_MONO}" font-size="11.5" font-weight="700" letter-spacing="1.0" fill="{C_GREEN}">LOW-BIT ACCURACY LIFT &amp; TOKEN SAVINGS</text>')
    parts.append(f'<line x1="{panel_x + 16}" y1="{zb_y + 29}" x2="{panel_x + panel_w - 16}" y2="{zb_y + 29}" stroke="{BORDER}" stroke-width="1"/>')

    for tick in (0, 25, 50, 75, 100):
        gx = bar_x + (tick / 100.0) * bar_w
        parts.append(f'<line x1="{gx:.1f}" y1="{zb_y + 33}" x2="{gx:.1f}" y2="{zb_y + zb_h - 19}" stroke="{GRID}" stroke-width="1" stroke-dasharray="3,4"/>')
        parts.append(f'<text x="{gx:.1f}" y="{zb_y + zb_h - 6}" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.2" fill="{SUBTLE}">{tick}%</text>')

    stq_rows = [
        {
            "title": "2.7-Bit STQ · Full Dev (panel26)",
            "sub1": "n=26 · Code + Agentic + Anti-Stall",
            "sub2": "128 GB M5 Max MacBook Pro",
            "bars": [
                (73.1, "73.1% · Stock T=1 (19/26, 144.3K tok)", C_STOCK_FILL, C_STOCK, "500", 14.5),
                (76.9, "76.9% · T=1 Same Adapter (20/26, 141.5K tok)", "url(#amberGrad)", C_ADP, "600", 14.5),
                (88.5, "88.5% · Looped T=2+PG (23/26, 111.7K tok)", "url(#cyanGrad)", C_CYAN, "700", 16.0),
            ],
            "b1": "+11.5 pp (+15.0% rel) & -21.1% tok vs T=1-Adp",
            "b2": "+15.4 pp (+21.1% rel) & -22.6% tok vs Stock",
        },
        {
            "title": "2.7-Bit STQ · Hardest Split (disc6)",
            "sub1": "n=6 · Hardest Diagnostic Tasks",
            "sub2": "5× Stock pass rate in 36% fewer tokens",
            "bars": [
                (16.7, "16.7% · Stock T=1 (1/6, 65.7K tok)", C_STOCK_FILL, C_STOCK, "500", 14.5),
                (50.0, "50.0% · T=1 Same Adapter (3/6, 60.8K tok)", "url(#amberGrad)", C_ADP, "600", 14.5),
                (83.3, "83.3% · Looped T=2+PG (5/6, 42.1K tok)", "url(#cyanGrad)", C_CYAN, "700", 16.0),
            ],
            "b1": "+33.3 pp (+66.7% rel) & -30.6% tok vs T=1-Adp",
            "b2": "+66.7 pp (5× pass rate) & -35.8% tok vs Stock",
        },
    ]

    for sidx, srow in enumerate(stq_rows):
        ry_b = zb_y + 33 + sidx * 73
        if sidx > 0:
            parts.append(f'<line x1="{panel_x + 16}" y1="{ry_b - 2}" x2="{panel_x + panel_w - 16}" y2="{ry_b - 2}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{label_x}" y="{ry_b + 20}" font-family="{FONT_SANS}" font-size="14.2" font-weight="700" fill="{TEXT}">{esc(srow["title"])}</text>')
        parts.append(f'<text x="{label_x}" y="{ry_b + 37}" font-family="{FONT_MONO}" font-size="10.3" fill="{MUTED}">{esc(srow["sub1"])}</text>')
        parts.append(f'<text x="{label_x}" y="{ry_b + 52}" font-family="{FONT_SANS}" font-size="10.8" fill="{SUBTLE}">{esc(srow["sub2"])}</text>')

        for bi, (val, lbl, fill, tcol, fw, bh) in enumerate(srow["bars"]):
            by = ry_b + [4, 23, 42][bi]
            bw = map_bar(val, 0.0, 100.0)
            parts.append(f'<rect x="{bar_x}" y="{by}" width="{bar_w}" height="{bh}" rx="3.5" fill="{TRACK}" opacity="0.65"/>')
            stroke = f' stroke="#E0F2FE" stroke-width="1.0"' if bi == 2 else ""
            parts.append(f'<rect x="{bar_x}" y="{by}" width="{bw:.1f}" height="{bh}" rx="3.5" fill="{fill}"{stroke}/>')
            parts.append(
                f'<text x="{bar_x + bw + 8:.1f}" y="{by + bh - 3.5:.1f}" font-family="{FONT_MONO}" font-size="10.5" font-weight="{fw}" fill="{tcol}">{esc(lbl)}</text>'
            )

        parts.append(
            f'<rect x="{badge_x}" y="{ry_b + 7}" width="{badge_w}" height="50" rx="9" fill="#0A2233" stroke="#0EA5E9" stroke-opacity="0.65" stroke-width="1.1"/>'
        )
        parts.append(
            f'<text x="{badge_x + 14}" y="{ry_b + 27}" font-family="{FONT_MONO}" font-size="11.2" font-weight="700" fill="{C_GREEN}">{esc(srow["b1"])}</text>'
        )
        parts.append(
            f'<text x="{badge_x + 14}" y="{ry_b + 45}" font-family="{FONT_MONO}" font-size="10.8" font-weight="500" fill="{LIGHT}">{esc(srow["b2"])}</text>'
        )

    svg = editorial_shell(
        W,
        H,
        kicker="LOOPED DEEPSEEK-V4.1-FLASH-1214 · UNIFORM 64K EVALUATION & SAME-ADAPTER CONTROL",
        title="Looped DeepSeek-V4.1-Flash-1214 Beats Both Stock & Unlooped Same-Adapter T=1",
        subtitle="Trained locally in 5.5 hours on one M5 Max Mac · Tested across 383 cloud tasks at a uniform 64K limit + 2.7-bit local Mac STQ",
        body="\n  ".join(parts),
        footer_left="All Cloud FP8 suites evaluated at uniform 64K max_tokens · Same-Adapter T=1 runs the exact same fine-tuned adapter with looping disabled",
        title_size=28.0,
    )
    render_svg_to_png(svg, "01_hero_dsv41_1214_benchmark")


# ════════════════════════════════════════════════════════════════════════════
# CHART 2: 02_recurrence_lift_and_token_efficiency.png (1400x780 -> 2800x1560)
# ════════════════════════════════════════════════════════════════════════════
def chart_02_recurrence_and_efficiency() -> None:
    W, H = 1400, 780
    parts: list[str] = []

    # ── LEFT PANEL: Why "It's Just the LoRA" Fails ──
    lx, ly, lw, lh = 40, 126, 648, 602
    parts.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="14" fill="{PANEL}" stroke="{BORDER}" stroke-width="1.1"/>')
    parts.append(f'<text x="{lx + 22}" y="{ly + 26}" font-family="{FONT_MONO}" font-size="11.5" font-weight="700" letter-spacing="0.9" fill="{C_CYAN}">1. WHY &quot;IT&apos;S JUST THE LORA&quot; FAILS · LOOPED T=2+PG VS. T=1 (SAME ADAPTER)</text>')
    parts.append(f'<text x="{lx + 22}" y="{ly + 48}" font-family="{FONT_SANS}" font-size="17.5" font-weight="700" fill="{TEXT}">Enabling Pass 2 Simultaneously Lifts Accuracy &amp; Cuts Tokens</text>')
    parts.append(f'<line x1="{lx + 18}" y1="{ly + 60}" x2="{lx + lw - 18}" y2="{ly + 60}" stroke="{BORDER}" stroke-width="1"/>')

    # Column sub-headers for butterfly chart
    spine_l = 434
    spine_r = 440
    parts.append(f'<text x="{lx + 22}" y="{ly + 80}" font-family="{FONT_MONO}" font-size="10.5" font-weight="700" fill="{SUBTLE}">BENCHMARK SUITE</text>')
    parts.append(f'<text x="{spine_l - 6}" y="{ly + 80}" text-anchor="end" font-family="{FONT_MONO}" font-size="10.5" font-weight="700" fill="{C_GREEN}">← FEWER TOKENS (% SAVED)</text>')
    parts.append(f'<text x="{spine_r + 6}" y="{ly + 80}" font-family="{FONT_MONO}" font-size="10.5" font-weight="700" fill="{C_CYAN}">RELATIVE ACCURACY LIFT →</text>')

    paired_rows = [
        ("Agentic19 (n=19)", "15/19 → 19/19", -33.8, "245.5K→162.6K", 26.7, "+26.7% (+21.1 pp)", False),
        ("LCB53 Coding (53)", "47/53 → 49/53", -27.4, "604.7K→439.2K", 4.3, "+4.3% (+3.8 pp)", False),
        ("GPQA Diamond (198)", "177 → 183/198", -17.9, "1.03M→844.1K", 3.4, "+3.4% (+3.0 pp)", False),
        ("panel26 + blind24", "42/50 → 44/50", -6.8, "339.3K→316.3K", 4.8, "+4.8% (+4.0 pp)", False),
        ("4-Suite Total (333)", "300 → 311/333", -18.5, "2.24M→1.82M", 3.7, "+3.7% (+3.3 pp)", True),
        ("Mac 2.7-Bit STQ", "3/6 → 5/6 (disc6)", -30.6, "60.8K→42.1K", 66.7, "+66.7% (+33.3 pp)", False),
    ]

    # Butterfly spine & gridlines
    bf_top = ly + 90
    bf_row_h = 56
    bf_bot = bf_top + len(paired_rows) * bf_row_h - 6
    parts.append(f'<line x1="{spine_l}" y1="{bf_top}" x2="{spine_l}" y2="{bf_bot}" stroke="{BORDER}" stroke-width="1.4"/>')
    parts.append(f'<line x1="{spine_r}" y1="{bf_top}" x2="{spine_r}" y2="{bf_bot}" stroke="{BORDER}" stroke-width="1.4"/>')

    for idx, (sname, ssub, tok_pct, tok_abs, rel_pct, acc_lbl, is_hi) in enumerate(paired_rows):
        ry = bf_top + idx * bf_row_h
        if is_hi:
            parts.append(f'<rect x="{lx + 12}" y="{ry + 1}" width="{lw - 24}" height="{bf_row_h - 4}" rx="8" fill="{PANEL_HI}" stroke="#0EA5E9" stroke-opacity="0.4" stroke-width="1"/>')
        elif idx > 0:
            parts.append(f'<line x1="{lx + 18}" y1="{ry}" x2="{lx + lw - 18}" y2="{ry}" stroke="{GRID}" stroke-width="1"/>')

        name_col = C_CYAN if is_hi else TEXT
        parts.append(f'<text x="{lx + 22}" y="{ry + 23}" font-family="{FONT_SANS}" font-size="13.8" font-weight="700" fill="{name_col}">{esc(sname)}</text>')
        parts.append(f'<text x="{lx + 22}" y="{ry + 41}" font-family="{FONT_MONO}" font-size="10.6" fill="{MUTED}">{esc(ssub)}</text>')

        # Left green bar: token reduction (max -33.8% -> 96 px)
        w_tok = max(14.0, abs(tok_pct) * 2.75)
        bx_tok = spine_l - w_tok
        parts.append(f'<rect x="{bx_tok:.1f}" y="{ry + 11}" width="{w_tok:.1f}" height="18" rx="4" fill="url(#greenLeftGrad)"/>')
        parts.append(f'<text x="{bx_tok - 7:.1f}" y="{ry + 24}" text-anchor="end" font-family="{FONT_MONO}" font-size="11.5" font-weight="700" fill="{C_GREEN}">{tok_pct:.1f}%</text>')
        parts.append(f'<text x="{spine_l - 6:.1f}" y="{ry + 43}" text-anchor="end" font-family="{FONT_MONO}" font-size="10.0" fill="{SUBTLE}">{esc(tok_abs)} tok</text>')

        # Right cyan/violet bar: relative accuracy gain (non-linear visual boost for small % + true proportional cap at 66.7% -> 94 px)
        w_acc = max(14.0, min(94.0, 10.0 + rel_pct * 1.26))
        parts.append(f'<rect x="{spine_r}" y="{ry + 11}" width="{w_acc:.1f}" height="18" rx="4" fill="url(#cyanGrad)"/>')
        parts.append(f'<text x="{spine_r + w_acc + 7:.1f}" y="{ry + 24}" font-family="{FONT_MONO}" font-size="11.0" font-weight="700" fill="{C_CYAN}">{esc(acc_lbl)}</text>')
        if is_hi:
            parts.append(f'<text x="{spine_r + 6}" y="{ry + 43}" font-family="{FONT_MONO}" font-size="10.0" fill="{C_GREEN}">+11 tasks (-33% errors)</text>')

    # Visual Mechanism Explainer Card at bottom of Left Panel (y = 562 .. 714)
    mx, my, mw, mh = lx + 18, ly + 434, lw - 36, 152
    parts.append(f'<rect x="{mx}" y="{my}" width="{mw}" height="{mh}" rx="11" fill="{PANEL_ALT}" stroke="{BORDER}" stroke-width="1.1"/>')
    parts.append(f'<text x="{mx + 16}" y="{my + 22}" font-family="{FONT_MONO}" font-size="10.8" font-weight="700" letter-spacing="0.8" fill="{C_ADP}">MECHANISM · WHY T=1 WITH RECURRENT LORAS DEGRADES REPRESENTATIONS (333 PUBLIC TASKS)</text>')

    # 3 stage cards inside mx..mx+mw (width 612)
    nodes = [
        (mx + 14, 170, PANEL, C_STOCK, "1. Stock Base (T=1)", "308 / 333 (92.5%)", "1.85M tok · Unadapted", LIGHT),
        (mx + 216, 180, "#241A10", C_ADP, "2. Half-Rotated (T=1)", "300 / 333 (90.1%)", "2.24M tok (+21% churn)", C_ADP),
        (mx + 428, 170, "#09252A", C_GREEN, "3. Pass 2 + LoopCD", "311 / 333 (93.4%)", "1.82M tok (-18.5% tok!)", C_GREEN),
    ]
    for nx, nw, nfill, nstroke, ntitle, nscore, nsub, scol in nodes:
        ny, nh = my + 34, 82
        parts.append(f'<rect x="{nx}" y="{ny}" width="{nw}" height="{nh}" rx="9" fill="{nfill}" stroke="{nstroke}" stroke-width="1.3"/>')
        parts.append(f'<text x="{nx + nw / 2:.1f}" y="{ny + 22}" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.8" font-weight="700" fill="{nstroke}">{esc(ntitle)}</text>')
        parts.append(f'<text x="{nx + nw / 2:.1f}" y="{ny + 47}" text-anchor="middle" font-family="{FONT_SANS}" font-size="15.5" font-weight="700" fill="{scol}">{esc(nscore)}</text>')
        parts.append(f'<text x="{nx + nw / 2:.1f}" y="{ny + 68}" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.8" fill="{MUTED}">{esc(nsub)}</text>')

    # Arrows between mechanism nodes
    ay_mech = my + 75
    parts.append(f'<line x1="{mx + 186}" y1="{ay_mech}" x2="{mx + 212}" y2="{ay_mech}" stroke="{C_ADP}" stroke-width="2.2" marker-end="url(#arrowAmber)"/>')
    parts.append(f'<line x1="{mx + 398}" y1="{ay_mech}" x2="{mx + 424}" y2="{ay_mech}" stroke="{C_GREEN}" stroke-width="2.2" marker-end="url(#arrowGreen)"/>')
    parts.append(f'<text x="{mx + 16}" y="{my + 137}" font-family="{FONT_SANS}" font-size="11.8" fill="{LIGHT}">Recurrently trained LoRAs leave states <tspan fill="{C_ADP}" font-weight="700">half-rotated after 1 pass</tspan>; Pass 2 + LoopCD completes the refinement.</text>')

    # ── RIGHT PANEL: Speed & Local Training Breakthrough ──
    rx, ry0, rw, rh = 712, 126, 648, 602
    parts.append(f'<rect x="{rx}" y="{ry0}" width="{rw}" height="{rh}" rx="14" fill="{PANEL}" stroke="{BORDER}" stroke-width="1.1"/>')
    parts.append(f'<text x="{rx + 22}" y="{ry0 + 26}" font-family="{FONT_MONO}" font-size="11.5" font-weight="700" letter-spacing="0.9" fill="{C_VIOLET}">2. SPEED &amp; LOCAL TRAINING · &lt;THINK&gt; PHASE-GATING + SINGLE-MAC LAYERSTREAM</text>')
    parts.append(f'<text x="{rx + 22}" y="{ry0 + 48}" font-family="{FONT_SANS}" font-size="17.5" font-weight="700" fill="{TEXT}">Loop Only Inside &lt;think&gt;, Emit Answers at T=1, Train on One Mac</text>')
    parts.append(f'<line x1="{rx + 18}" y1="{ry0 + 60}" x2="{rx + rw - 18}" y2="{ry0 + 60}" stroke="{BORDER}" stroke-width="1"/>')

    # Architecture Flow Diagram Box (y = 198 .. 438)
    ax, ay, aw, ah = rx + 18, ry0 + 72, rw - 36, 238
    parts.append(f'<rect x="{ax}" y="{ay}" width="{aw}" height="{ah}" rx="11" fill="{PANEL_ALT}" stroke="{BORDER}" stroke-width="1.1"/>')
    parts.append(f'<text x="{ax + 16}" y="{ay + 22}" font-family="{FONT_MONO}" font-size="10.8" font-weight="700" letter-spacing="0.8" fill="{C_CYAN}">ARCHITECTURE FLOW · PHASE-GATED RECURRENT DEPTH (40-LAYER DEEPSEEK-V4.1-1214)</text>')

    # Stage 1: Frozen L0-23
    s1x, s1y, s1w, s1h = ax + 14, ay + 68, 128, 120
    parts.append(f'<rect x="{s1x}" y="{s1y}" width="{s1w}" height="{s1h}" rx="10" fill="{PANEL}" stroke="{C_STOCK}" stroke-width="1.4"/>')
    parts.append(f'<text x="{s1x + s1w / 2:.1f}" y="{s1y + 26}" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.8" font-weight="700" fill="{C_STOCK}">PRELUDE</text>')
    parts.append(f'<text x="{s1x + s1w / 2:.1f}" y="{s1y + 52}" text-anchor="middle" font-family="{FONT_SANS}" font-size="15.5" font-weight="700" fill="{TEXT}">Frozen L0–23</text>')
    parts.append(f'<text x="{s1x + s1w / 2:.1f}" y="{s1y + 75}" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.0" fill="{MUTED}">24 MoE layers</text>')
    parts.append(f'<text x="{s1x + s1w / 2:.1f}" y="{s1y + 94}" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.0" fill="{C_GREEN}">Pre-cached once</text>')

    # Stage 2A (Top): WorkspaceEntry + L24-35 x T inside <think>
    s2x, s2ay, s2w, s2ah = ax + 174, ay + 38, 250, 86
    parts.append(f'<rect x="{s2x}" y="{s2ay}" width="{s2w}" height="{s2ah}" rx="10" fill="#1B1438" stroke="{C_VIOLET}" stroke-width="1.5"/>')
    parts.append(f'<text x="{s2x + s2w / 2:.1f}" y="{s2ay + 21}" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.5" font-weight="700" fill="{C_VIOLET}">INSIDE &lt;think&gt; · RECURRENT × T</text>')
    parts.append(f'<text x="{s2x + s2w / 2:.1f}" y="{s2ay + 45}" text-anchor="middle" font-family="{FONT_SANS}" font-size="14.5" font-weight="700" fill="{TEXT}">WorkspaceEntry + L24–35 × T</text>')
    parts.append(f'<text x="{s2x + s2w / 2:.1f}" y="{s2ay + 67}" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.0" fill="{LIGHT}">T=2 / T=3 passes + LoopCD refinement</text>')

    # Stage 2B (Bottom): FAST_T1 after </think>
    s2by, s2bh = ay + 142, 78
    parts.append(f'<rect x="{s2x}" y="{s2by}" width="{s2w}" height="{s2bh}" rx="10" fill="#082824" stroke="{C_GREEN}" stroke-width="1.5"/>')
    parts.append(f'<text x="{s2x + s2w / 2:.1f}" y="{s2by + 21}" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.5" font-weight="700" fill="{C_GREEN}">AFTER &lt;/think&gt; · PHASE GATE</text>')
    parts.append(f'<text x="{s2x + s2w / 2:.1f}" y="{s2by + 44}" text-anchor="middle" font-family="{FONT_SANS}" font-size="14.5" font-weight="700" fill="{TEXT}">FAST_T1 Single-Pass Mode</text>')
    parts.append(f'<text x="{s2x + s2w / 2:.1f}" y="{s2by + 64}" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.0" fill="{LIGHT}">1× base cost during code/final answer</text>')

    # Stage 3: Coda L36-39 + L35 Halt Head
    s3x, s3y, s3w, s3h = ax + 456, ay + 64, 142, 128
    parts.append(f'<rect x="{s3x}" y="{s3y}" width="{s3w}" height="{s3h}" rx="10" fill="#0B2338" stroke="{C_CYAN}" stroke-width="1.5"/>')
    parts.append(f'<text x="{s3x + s3w / 2:.1f}" y="{s3y + 24}" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.5" font-weight="700" fill="{C_CYAN}">EXIT &amp; HALT</text>')
    parts.append(f'<text x="{s3x + s3w / 2:.1f}" y="{s3y + 50}" text-anchor="middle" font-family="{FONT_SANS}" font-size="15.0" font-weight="700" fill="{TEXT}">Coda L36–39</text>')
    parts.append(f'<text x="{s3x + s3w / 2:.1f}" y="{s3y + 72}" text-anchor="middle" font-family="{FONT_SANS}" font-size="13.5" font-weight="700" fill="{C_CYAN}">+ L35 Halt Head</text>')
    parts.append(f'<text x="{s3x + s3w / 2:.1f}" y="{s3y + 96}" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.8" fill="{MUTED}">Adaptive early exit</text>')
    parts.append(f'<text x="{s3x + s3w / 2:.1f}" y="{s3y + 113}" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.8" fill="{MUTED}">to LM Head logits</text>')

    # Fork & Merge Connector Paths
    parts.append(f'<path d="M {s1x + s1w},{s1y + 46} C {s1x + s1w + 16},{s1y + 46} {s2x - 16},{s2ay + 43} {s2x - 3},{s2ay + 43}" fill="none" stroke="{C_VIOLET}" stroke-width="2.2" marker-end="url(#arrowViolet)"/>')
    parts.append(f'<path d="M {s1x + s1w},{s1y + 74} C {s1x + s1w + 16},{s1y + 74} {s2x - 16},{s2by + 39} {s2x - 3},{s2by + 39}" fill="none" stroke="{C_GREEN}" stroke-width="2.2" marker-end="url(#arrowGreen)"/>')
    parts.append(f'<path d="M {s2x + s2w},{s2ay + 43} C {s2x + s2w + 16},{s2ay + 43} {s3x - 16},{s3y + 48} {s3x - 3},{s3y + 48}" fill="none" stroke="{C_CYAN}" stroke-width="2.2" marker-end="url(#arrowCyan)"/>')
    parts.append(f'<path d="M {s2x + s2w},{s2by + 39} C {s2x + s2w + 16},{s2by + 39} {s3x - 16},{s3y + 84} {s3x - 3},{s3y + 84}" fill="none" stroke="{C_CYAN}" stroke-width="2.2" marker-end="url(#arrowCyan)"/>')

    # 2x2 Engineering & Training Breakthrough Grid (y = 450 .. 714)
    cards = [
        (
            rx + 18,
            ry0 + 324,
            C_GREEN,
            "SINGLE-MAC LAYERSTREAM TRAINING",
            "5.5 Hours · $0 Cloud",
            "Trained on 1× 128 GB M5 Max MacBook Pro",
            "Frozen L0–23 cached once on local NVMe",
        ),
        (
            rx + 332,
            ry0 + 324,
            C_VIOLET,
            "MOE ROUTER STABILITY",
            "92.5% Expert Overlap",
            "Top-6 experts stay stable across passes",
            "Smooth latent refinement · zero collapse",
        ),
        (
            rx + 18,
            ry0 + 460,
            C_CYAN,
            "FUSED KERNEL COMPATIBILITY",
            "Fast 7-Site Adapter",
            "Drops slow grouped projection bottleneck",
            "Fused Tensor-Core & CUDA-Graph execution",
        ),
        (
            rx + 332,
            ry0 + 460,
            C_ADP,
            "PHASE-GATED TOKEN COMPRESSION",
            "-18.5% Fewer Tokens",
            "2.24M → 1.82M tok on 4-Suite Battery @ 64K",
            "FAST_T1 answers offset Pass-2 compute",
        ),
    ]
    for cx, cy, accent, tag, big, d1, d2 in cards:
        cw, ch = 298, 124
        parts.append(f'<rect x="{cx}" y="{cy}" width="{cw}" height="{ch}" rx="11" fill="{PANEL_ALT}" stroke="{accent}" stroke-opacity="0.65" stroke-width="1.2"/>')
        parts.append(f'<text x="{cx + 14}" y="{cy + 22}" font-family="{FONT_MONO}" font-size="10.2" font-weight="700" letter-spacing="0.5" fill="{accent}">{esc(tag)}</text>')
        parts.append(f'<text x="{cx + 14}" y="{cy + 51}" font-family="{FONT_SANS}" font-size="19.5" font-weight="700" fill="{TEXT}">{esc(big)}</text>')
        parts.append(f'<text x="{cx + 14}" y="{cy + 78}" font-family="{FONT_SANS}" font-size="11.6" fill="{LIGHT}">{esc(d1)}</text>')
        parts.append(f'<text x="{cx + 14}" y="{cy + 101}" font-family="{FONT_MONO}" font-size="10.0" fill="{MUTED}">{esc(d2)}</text>')

    svg = editorial_shell(
        W,
        H,
        kicker="PAIRED SAME-ADAPTER ABLATION & ARCHITECTURE · DEEPSEEK-V4.1-FLASH-1214",
        title="Recurrence Does the Work: Paired Same-Adapter Lift & Single-Mac Training",
        subtitle="Disabling recurrence on the exact same adapter drops the 4-suite score to 300/333; Pass 2 + Phase-Gating hits 311/333 in 18.5% fewer tokens",
        body="\n  ".join(parts),
        footer_left="Paired control: identical fine-tuned adapter evaluated at T=1 (no loop) vs T=2 + <think> Phase-Gate under a uniform 64K ceiling",
        title_size=28.0,
    )
    render_svg_to_png(svg, "02_recurrence_lift_and_token_efficiency")


# ════════════════════════════════════════════════════════════════════════════
# CHART 3: tweet_card_01_dsv41_1214_hero.png (1200x675 -> 2400x1350 16:9)
# ════════════════════════════════════════════════════════════════════════════
def chart_03_tweet_hero() -> None:
    W, H = 1200, 675
    parts: list[str] = []

    # Left Panel: 3-Way Accuracy Comparison (x = 32..752, y = 114..626)
    lx, ly, lw, lh = 32, 114, 720, 512
    parts.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="14" fill="{PANEL}" stroke="{BORDER}" stroke-width="1.2"/>')
    parts.append(f'<text x="{lx + 18}" y="{ly + 24}" font-family="{FONT_MONO}" font-size="11.2" font-weight="700" letter-spacing="0.8" fill="{C_CYAN}">3-WAY % ACCURACY · STOCK T=1 VS. T=1 SAME ADAPTER VS. LOOPED T=2+PG</text>')

    # Legend inside Left Panel
    leg_y = ly + 44
    parts.append(f'<rect x="{lx + 18}" y="{leg_y - 9}" width="12" height="10" rx="2" fill="{C_STOCK_FILL}"/>')
    parts.append(f'<text x="{lx + 35}" y="{leg_y}" font-family="{FONT_SANS}" font-size="12.0" fill="{MUTED}">Stock T=1</text>')
    parts.append(f'<rect x="{lx + 118}" y="{leg_y - 9}" width="12" height="10" rx="2" fill="url(#amberGrad)"/>')
    parts.append(f'<text x="{lx + 135}" y="{leg_y}" font-family="{FONT_SANS}" font-size="12.0" font-weight="600" fill="{C_ADP}">T=1 Same Adapter</text>')
    parts.append(f'<rect x="{lx + 266}" y="{leg_y - 9}" width="12" height="10" rx="2" fill="url(#cyanGrad)"/>')
    parts.append(f'<text x="{lx + 283}" y="{leg_y}" font-family="{FONT_SANS}" font-size="12.0" font-weight="700" fill="{C_CYAN}">Looped T=2 + Phase-Gate</text>')
    parts.append(f'<text x="{lx + lw - 18}" y="{leg_y}" text-anchor="end" font-family="{FONT_MONO}" font-size="10.2" fill="{SUBTLE}">64K FP8 (72–100%) · STQ (0–100%)</text>')
    parts.append(f'<line x1="{lx + 16}" y1="{ly + 54}" x2="{lx + lw - 16}" y2="{ly + 54}" stroke="{BORDER}" stroke-width="1"/>')

    tweet_rows = [
        ("All 383 FP8", "6 suites @ 64K", 91.9, 89.3, 92.7, "355/383", "+3.4 pp · -15.7% tok", 72.0, True),
        ("4-Suite Public", "333 public tasks", 92.5, 90.1, 93.4, "311/333", "+3.3 pp · -18.5% tok", 72.0, True),
        ("Agentic19", "Multi-turn repo", 78.9, 78.9, 100.0, "19/19", "+21.1 pp · -33.8% tok", 72.0, False),
        ("GPQA 198", "PhD science", 91.9, 89.4, 92.4, "183/198", "+3.0 pp · -17.9% tok", 72.0, False),
        ("LCB53", "Hard coding", 92.5, 88.7, 92.5, "49/53", "+3.8 pp · -27.4% tok", 72.0, False),
        ("Mac 2.7-Bit STQ", "Sushi · disc6", 16.7, 50.0, 83.3, "5/6", "+33.3 pp · 5× Stock", 0.0, False),
    ]

    t_bar_x = lx + 178  # 210
    t_bar_w = 224       # 210 .. 434
    row_h = 74
    for idx, (rname, rsub, v_st, v_adp, v_lp, frac_lp, delta_tag, vmin, hi) in enumerate(tweet_rows):
        ry = ly + 60 + idx * row_h
        if hi:
            parts.append(f'<rect x="{lx + 10}" y="{ry + 2}" width="{lw - 20}" height="{row_h - 5}" rx="8" fill="{PANEL_HI}" opacity="0.85"/>')
        if idx == 5:
            parts.append(f'<line x1="{lx + 16}" y1="{ry - 1}" x2="{lx + lw - 16}" y2="{ry - 1}" stroke="{C_VIOLET}" stroke-opacity="0.6" stroke-width="1.2" stroke-dasharray="5,4"/>')
        elif idx > 0:
            parts.append(f'<line x1="{lx + 16}" y1="{ry}" x2="{lx + lw - 16}" y2="{ry}" stroke="{GRID}" stroke-width="1"/>')

        ncol = C_VIOLET if idx == 5 else (C_CYAN if hi else TEXT)
        parts.append(f'<text x="{lx + 18}" y="{ry + 28}" font-family="{FONT_SANS}" font-size="15.5" font-weight="700" fill="{ncol}">{esc(rname)}</text>')
        parts.append(f'<text x="{lx + 18}" y="{ry + 47}" font-family="{FONT_MONO}" font-size="10.8" fill="{MUTED}">{esc(rsub)}</text>')

        series = [
            (v_st, f"{v_st:.1f}%", C_STOCK_FILL, C_STOCK, "500", 13.5),
            (v_adp, f"{v_adp:.1f}%", "url(#amberGrad)", C_ADP, "600", 13.5),
            (
                v_lp,
                f"{v_lp:.1f}% ({frac_lp})",
                "url(#cyanGrad)",
                C_CYAN,
                "700",
                15.5,
            ),
        ]
        for bi, (val, vtxt, bfill, tcol, fw, bh) in enumerate(series):
            by = ry + 8 + bi * 19
            bw = max(6.0, (val - vmin) / (100.0 - vmin) * t_bar_w)
            parts.append(f'<rect x="{t_bar_x}" y="{by}" width="{t_bar_w}" height="{bh}" rx="3" fill="{TRACK}" opacity="0.65"/>')
            parts.append(f'<rect x="{t_bar_x}" y="{by}" width="{bw:.1f}" height="{bh}" rx="3" fill="{bfill}"/>')
            parts.append(f'<text x="{t_bar_x + bw + 7:.1f}" y="{by + bh - 3.0:.1f}" font-family="{FONT_MONO}" font-size="11.2" font-weight="{fw}" fill="{tcol}">{esc(vtxt)}</text>')

        # Right delta pill per row
        p_bg = "#171332" if idx == 5 else "#072824"
        p_st = C_VIOLET if idx == 5 else C_GREEN
        parts.append(f'<rect x="{lx + lw - 166}" y="{ry + 21}" width="150" height="28" rx="14" fill="{p_bg}" stroke="{p_st}" stroke-opacity="0.6" stroke-width="1"/>')
        parts.append(f'<text x="{lx + lw - 91}" y="{ry + 39}" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.6" font-weight="700" fill="{C_GREEN}">{esc(delta_tag)}</text>')

    # Right Column: 4 Big Mobile-Friendly KPI Callout Pills (x = 770..1168, y = 114..626)
    rx, rw = 770, 398
    kpis = [
        (
            114,
            C_GREEN,
            "#082624",
            "VS. UNLOOPED T=1 SAME ADAPTER",
            "+13 Tasks & -15.7% Tokens",
            "vs T=1 Same Adapter across all 383 FP8 tasks",
            "355 vs 342/383 solved · 2.58M → 2.17M tokens",
        ),
        (
            245,
            C_CYAN,
            "#0A2036",
            "VS. UNMODIFIED STOCK 1214 @ 64K",
            "+3 to +6 Tasks vs Stock @ 64K",
            "+3 fair (355 vs 352) · +6 strict @ uniform 64K",
            "-1.1% fewer tokens than unmodified Stock",
        ),
        (
            376,
            C_VIOLET,
            "#181334",
            "MULTI-TURN REPOSITORY DEBUGGING",
            "19/19 (100%) Repo Bug Fixes",
            "Agentic19 Multi-Turn Repo Fixes (vs 78.9% Stock)",
            "-33.8% tokens vs T=1-Adapter · -16.8% vs Stock",
        ),
        (
            507,
            C_ADP,
            "#221A0E",
            "LOCAL APPLE SILICON LAYERSTREAM",
            "Trained in 5.5h on 1× M5 Max",
            "Local Apple Silicon training ($0 cloud cost)",
            "88.5% (-21.1% tok) on Mac STQ panel26 · 83.3% disc6",
        ),
    ]
    for ky, kstroke, kbg, ktag, kbig, kl1, kl2 in kpis:
        kh = 119
        parts.append(f'<rect x="{rx}" y="{ky}" width="{rw}" height="{kh}" rx="13" fill="{kbg}" stroke="{kstroke}" stroke-opacity="0.75" stroke-width="1.3"/>')
        parts.append(f'<text x="{rx + 18}" y="{ky + 23}" font-family="{FONT_MONO}" font-size="10.6" font-weight="700" letter-spacing="0.7" fill="{kstroke}">{esc(ktag)}</text>')
        parts.append(f'<text x="{rx + 18}" y="{ky + 54}" font-family="{FONT_SANS}" font-size="23.0" font-weight="800" fill="{TEXT}" letter-spacing="-0.3">{esc(kbig)}</text>')
        parts.append(f'<text x="{rx + 18}" y="{ky + 79}" font-family="{FONT_SANS}" font-size="13.0" font-weight="500" fill="{LIGHT}">{esc(kl1)}</text>')
        parts.append(f'<text x="{rx + 18}" y="{ky + 101}" font-family="{FONT_MONO}" font-size="10.8" fill="{MUTED}">{esc(kl2)}</text>')

    body = "\n  ".join(parts)
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
{common_defs()}
  <rect width="{W}" height="{H}" fill="url(#bgGrad)"/>
  <rect width="{W}" height="{H}" fill="url(#topGlow)"/>
  <rect width="{W}" height="{H}" fill="url(#rightGlow)"/>

  <rect x="32" y="20" width="10" height="10" rx="2.5" fill="{C_CYAN}"/>
  <text x="50" y="29" font-family="{FONT_MONO}" font-size="11.8" font-weight="700" letter-spacing="1.2" fill="{C_CYAN}">LOOPED DEEPSEEK-V4.1-FLASH-1214 · UNIFORM 64K FP8 + 2.7-BIT MAC STQ</text>
  <rect x="854" y="12" width="314" height="25" rx="12.5" fill="#064E3B" stroke="{C_GREEN}" stroke-width="1.2"/>
  <text x="1011" y="28.5" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.8" font-weight="700" letter-spacing="0.5" fill="{C_GREEN}">LOCAL 5.5h M5 MAX TRAIN · MIT</text>

  <text x="32" y="62" font-family="{FONT_SANS}" font-size="26.0" font-weight="800" fill="{TEXT}" letter-spacing="-0.4">Looped DeepSeek-V4.1-Flash-1214 Beats Stock &amp; Same-Adapter T=1</text>
  <text x="32" y="88" font-family="{FONT_SANS}" font-size="14.2" fill="{LIGHT}">Higher accuracy with fewer thinking tokens across 383 Native-FP8 tasks @ 64K and 2.7-bit Apple Silicon STQ</text>
  <line x1="32" y1="101" x2="1168" y2="101" stroke="{BORDER}" stroke-width="1"/>

  {body}

  <text x="32" y="655" font-family="{FONT_MONO}" font-size="11.0" fill="{MUTED}">LayerStream Local Recurrent Training · T=2 + &lt;think&gt; Phase-Gate (FAST_T1 answers) · github.com/jasontitus/layerstream</text>
</svg>
"""
    render_svg_to_png(svg, "tweet_card_01_dsv41_1214_hero")


# ════════════════════════════════════════════════════════════════════════════
# CHART 4: tweet_card_02_same_adapter_ablation.png (1200x675 -> 2400x1350 16:9)
# ════════════════════════════════════════════════════════════════════════════
def chart_04_tweet_ablation() -> None:
    W, H = 1200, 675
    parts: list[str] = []

    ablation_rows = [
        ("Agentic19", "15/19 → 19/19", 21.1, "+21.1 pp (+26.7% rel)", -33.8, "245.5K → 162.6K", False),
        ("LCB53", "47/53 → 49/53", 3.8, "+3.8 pp (+4.3% rel)", -27.4, "604.7K → 439.2K", False),
        ("GPQA 198", "177 → 183/198", 3.0, "+3.0 pp (+3.4% rel)", -17.9, "1,028K → 844K", False),
        ("All 333 Public", "300 → 311/333", 3.3, "+3.3 pp (+11 tasks)", -18.5, "2.24M → 1.82M", True),
        ("All 383 FP8", "342 → 355/383", 3.4, "+3.4 pp (+13 tasks)", -15.7, "2.58M → 2.17M", True),
        ("Mac 2.7-Bit STQ", "3/6 → 5/6 (disc6)", 33.3, "+33.3 pp (+66.7% rel)", -30.6, "60.8K → 42.1K", False),
    ]

    # ── LEFT PANEL: % Accuracy Lift (Looped minus T=1 Exact Same Adapter) ──
    lx, ly, lw, lh = 32, 114, 558, 412
    parts.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="14" fill="{PANEL}" stroke="{BORDER}" stroke-width="1.2"/>')
    parts.append(f'<text x="{lx + 18}" y="{ly + 25}" font-family="{FONT_MONO}" font-size="11.5" font-weight="700" letter-spacing="0.7" fill="{C_CYAN}">1. ACCURACY LIFT · LOOPED MINUS T=1 (SAME ADAPTER)</text>')
    parts.append(f'<text x="{lx + 18}" y="{ly + 44}" font-family="{FONT_SANS}" font-size="12.5" fill="{MUTED}">Identical fine-tuned adapter · Gain comes purely from Pass 2 + LoopCD</text>')
    parts.append(f'<line x1="{lx + 16}" y1="{ly + 55}" x2="{lx + lw - 16}" y2="{ly + 55}" stroke="{BORDER}" stroke-width="1"/>')

    acc_zero_x = lx + 170  # 202
    acc_scale = 5.2        # +33.3 pp -> 173 px (ends at 375; label +150 px -> 525 <= 574)
    for tick in (0, 10, 20, 30):
        gx = acc_zero_x + tick * acc_scale
        s_col = BORDER if tick == 0 else GRID
        dash = "" if tick == 0 else ' stroke-dasharray="3,4"'
        sw = "1.5" if tick == 0 else "1"
        parts.append(f'<line x1="{gx:.1f}" y1="{ly + 62}" x2="{gx:.1f}" y2="{ly + lh - 26}" stroke="{s_col}" stroke-width="{sw}"{dash}/>')
        lbl_t = f"+{tick} pp" if tick > 0 else "0 pp"
        parts.append(f'<text x="{gx:.1f}" y="{ly + lh - 9}" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.2" fill="{SUBTLE}">{lbl_t}</text>')

    row_h = 54
    for idx, (bname, bfrac, pp_lift, pp_lbl, _tok_d, _tok_s, is_hi) in enumerate(ablation_rows):
        ry = ly + 64 + idx * row_h
        if is_hi:
            parts.append(f'<rect x="{lx + 10}" y="{ry + 2}" width="{lw - 20}" height="{row_h - 4}" rx="8" fill="{PANEL_HI}" opacity="0.82"/>')
        elif idx > 0:
            parts.append(f'<line x1="{lx + 16}" y1="{ry}" x2="{lx + lw - 16}" y2="{ry}" stroke="{GRID}" stroke-width="1"/>')

        ncol = C_CYAN if is_hi else TEXT
        parts.append(f'<text x="{lx + 18}" y="{ry + 22}" font-family="{FONT_SANS}" font-size="14.0" font-weight="700" fill="{ncol}">{esc(bname)}</text>')
        parts.append(f'<text x="{lx + 18}" y="{ry + 40}" font-family="{FONT_MONO}" font-size="10.6" fill="{MUTED}">{esc(bfrac)}</text>')

        bw = max(14.0, pp_lift * acc_scale)
        parts.append(f'<rect x="{acc_zero_x}" y="{ry + 14}" width="{bw:.1f}" height="22" rx="4.5" fill="url(#cyanGrad)"/>')
        parts.append(f'<text x="{acc_zero_x + bw + 8:.1f}" y="{ry + 30}" font-family="{FONT_MONO}" font-size="11.4" font-weight="700" fill="{C_CYAN}">{esc(pp_lbl)}</text>')

    # ── RIGHT PANEL: % Token Reduction (Looped minus T=1 Exact Same Adapter) ──
    rx, ry0, rw, rh0 = 610, 114, 558, 412
    parts.append(f'<rect x="{rx}" y="{ry0}" width="{rw}" height="{rh0}" rx="14" fill="{PANEL}" stroke="{BORDER}" stroke-width="1.2"/>')
    parts.append(f'<text x="{rx + 18}" y="{ry0 + 25}" font-family="{FONT_MONO}" font-size="11.5" font-weight="700" letter-spacing="0.7" fill="{C_GREEN}">2. TOKEN REDUCTION · LOOPED MINUS T=1 (SAME ADAPTER)</text>')
    parts.append(f'<text x="{rx + 18}" y="{ry0 + 44}" font-family="{FONT_SANS}" font-size="12.5" fill="{MUTED}">Recurrent depth resolves reasoning faster instead of spinning in &lt;think&gt;</text>')
    parts.append(f'<line x1="{rx + 16}" y1="{ry0 + 55}" x2="{rx + rw - 16}" y2="{ry0 + 55}" stroke="{BORDER}" stroke-width="1"/>')

    # Diverging negative bars growing LEFT from 0% baseline at x = 1138
    tok_zero_x = rx + 526  # 1136
    tok_scale = 5.4        # -33.8% -> 182.5 px (953.5 .. 1136; label at 945 ends ~855, clear of x=790!)
    for tick in (0, -10, -20, -30):
        gx = tok_zero_x + tick * tok_scale
        s_col = BORDER if tick == 0 else GRID
        dash = "" if tick == 0 else ' stroke-dasharray="3,4"'
        sw = "1.5" if tick == 0 else "1"
        parts.append(f'<line x1="{gx:.1f}" y1="{ry0 + 62}" x2="{gx:.1f}" y2="{ry0 + rh0 - 26}" stroke="{s_col}" stroke-width="{sw}"{dash}/>')
        lbl_t = f"{tick}%" if tick < 0 else "0%"
        parts.append(f'<text x="{gx:.1f}" y="{ry0 + rh0 - 9}" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.2" fill="{SUBTLE}">{lbl_t}</text>')

    for idx, (bname, _bfrac, _pp_lift, _pp_lbl, tok_d, tok_s, is_hi) in enumerate(ablation_rows):
        ry = ry0 + 64 + idx * row_h
        if is_hi:
            parts.append(f'<rect x="{rx + 10}" y="{ry + 2}" width="{rw - 20}" height="{row_h - 4}" rx="8" fill="{PANEL_HI}" opacity="0.82"/>')
        elif idx > 0:
            parts.append(f'<line x1="{rx + 16}" y1="{ry}" x2="{rx + rw - 16}" y2="{ry}" stroke="{GRID}" stroke-width="1"/>')

        ncol = C_VIOLET if "STQ" in bname else (C_GREEN if is_hi else TEXT)
        parts.append(f'<text x="{rx + 18}" y="{ry + 22}" font-family="{FONT_SANS}" font-size="14.0" font-weight="700" fill="{ncol}">{esc(bname)}</text>')
        parts.append(f'<text x="{rx + 18}" y="{ry + 40}" font-family="{FONT_MONO}" font-size="10.6" fill="{MUTED}">{esc(tok_s)} tok</text>')

        bw = abs(tok_d) * tok_scale
        bx = tok_zero_x - bw
        parts.append(f'<rect x="{bx:.1f}" y="{ry + 14}" width="{bw:.1f}" height="22" rx="4.5" fill="url(#greenLeftGrad)"/>')
        parts.append(f'<text x="{bx - 8:.1f}" y="{ry + 30}" text-anchor="end" font-family="{FONT_MONO}" font-size="11.6" font-weight="700" fill="{C_GREEN}">{tok_d:.1f}% tok</text>')

    # Bottom 3 Takeaway Cards (y = 538 .. 630)
    cards = [
        (
            32,
            368,
            C_ADP,
            "FALSIFYING 'IT'S JUST THE LORA'",
            "At T=1, the same adapter drops 308 → 300/333",
            "and bloats thinking from 1.85M → 2.24M tokens.",
        ),
        (
            416,
            368,
            C_CYAN,
            "PASS 2 COMPLETES THE ROTATION",
            "Enabling T=2+PG jumps 300 → 311/333 (-33% err)",
            "while cutting 420,000 tokens (-18.5%) on 4-Suite.",
        ),
        (
            800,
            368,
            C_GREEN,
            "DEV + BLIND & EXTREME 2.7-BIT STQ",
            "Dev+Blind 50: +4.0 pp & -6.8% tok (42 → 44/50);",
            "Mac 2.7-Bit STQ: +33.3 pp & -30.6% tok (3/6 → 5/6).",
        ),
    ]
    for cx, cw, accent, ctitle, l1, l2 in cards:
        parts.append(f'<rect x="{cx}" y="538" width="{cw}" height="92" rx="11" fill="{PANEL}" stroke="{accent}" stroke-opacity="0.75" stroke-width="1.2"/>')
        parts.append(f'<text x="{cx + 15}" y="561" font-family="{FONT_MONO}" font-size="10.8" font-weight="700" fill="{accent}">{esc(ctitle)}</text>')
        parts.append(f'<text x="{cx + 15}" y="585" font-family="{FONT_SANS}" font-size="12.2" font-weight="500" fill="{LIGHT}">{esc(l1)}</text>')
        parts.append(f'<text x="{cx + 15}" y="606" font-family="{FONT_SANS}" font-size="12.2" font-weight="500" fill="{LIGHT}">{esc(l2)}</text>')

    body = "\n  ".join(parts)
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
{common_defs()}
  <rect width="{W}" height="{H}" fill="url(#bgGrad)"/>
  <rect width="{W}" height="{H}" fill="url(#topGlow)"/>
  <rect width="{W}" height="{H}" fill="url(#rightGlow)"/>

  <rect x="32" y="20" width="10" height="10" rx="2.5" fill="{C_CYAN}"/>
  <text x="50" y="29" font-family="{FONT_MONO}" font-size="11.8" font-weight="700" letter-spacing="1.2" fill="{C_CYAN}">PAIRED SAME-ADAPTER CONTROL · LOOPED T=2+PG MINUS UNLOOPED T=1</text>
  <rect x="838" y="12" width="330" height="25" rx="12.5" fill="#0A2238" stroke="{C_CYAN}" stroke-width="1.2"/>
  <text x="1003" y="28.5" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.8" font-weight="700" letter-spacing="0.5" fill="{C_CYAN}">IDENTICAL WEIGHTS · RECURRENCE ONLY</text>

  <text x="32" y="62" font-family="{FONT_SANS}" font-size="25.5" font-weight="800" fill="{TEXT}" letter-spacing="-0.4">&quot;Is Looping Doing the Work, or Is It Just the Fine-Tuned LoRA?&quot;</text>
  <text x="32" y="88" font-family="{FONT_SANS}" font-size="14.2" fill="{LIGHT}">Holding the adapter fixed, enabling Pass 2 + Phase-Gating boosts accuracy across every suite while cutting tokens 16%–34%</text>
  <line x1="32" y1="101" x2="1168" y2="101" stroke="{BORDER}" stroke-width="1"/>

  {body}

  <text x="32" y="655" font-family="{FONT_MONO}" font-size="11.0" fill="{MUTED}">DeepSeek-V4.1-Flash-1214 · Exact same adapter checkpoint @ T=2+PG vs T=1 · Uniform 64K FP8 + Mac 2.7-Bit STQ</text>
</svg>
"""
    render_svg_to_png(svg, "tweet_card_02_same_adapter_ablation")


def main() -> None:
    chart_01_hero_benchmark()
    chart_02_recurrence_and_efficiency()
    chart_03_tweet_hero()
    chart_04_tweet_ablation()
    print(f"All 4 SVG + 2x Retina PNG charts written to {OUT}")


if __name__ == "__main__":
    main()
