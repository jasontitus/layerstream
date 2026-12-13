"""Create a local validation curve from a LayerStream or DeepSeek loop log."""

import argparse
import csv
import json
import math
from html import escape
from pathlib import Path


def read_scores(path):
    with path.open() as stream:
        rows = []
        for line in stream:
            if not line.strip():
                continue
            event = json.loads(line)
            if event.get("event") not in ("validation", "val"):
                continue
            raw = event.get("nll_by_T") or {}
            if not raw:
                continue
            ds = {int(k): float(v) for k, v in raw.items()}
            step = int(event["step"])
            if rows and step <= rows[-1]["step"]:
                raise ValueError("Use a single increasing validation series")
            row = {"step": step, **{f"T{n}": value for n, value in ds.items()}}
            control = event.get("nll_t1_control")
            anchor = event.get("anchor_only_t2")
            if anchor is None:
                anchor = (event.get("nll_by_T_anchor") or {}).get("2")
            if 2 in ds:
                if 1 in ds:
                    row["T1 minus T2"] = ds[1] - ds[2]
                if control is not None:
                    row["Matched T1 minus T2"] = float(control) - ds[2]
                if anchor is not None:
                    row["State gain"] = float(anchor) - ds[2]
            for depth in ds:
                if depth > 2 and depth - 1 in ds:
                    row[f"T{depth - 1} minus T{depth}"] = ds[depth - 1] - ds[depth]
            if any(not math.isfinite(v) for v in row.values()):
                raise ValueError("Non-finite validation score")
            rows.append(row)
    if not any(
        k.startswith("T") and k[1:].isdigit() and int(k[1:]) > 1 for row in rows for k in row
    ):
        raise ValueError("No recurrent validation scores yet")
    return rows


def render(rows, title):
    keys = sorted(
        {int(k[1:]) for row in rows for k in row if k.startswith("T") and k[1:].isdigit()}
    )
    cols = ["step", *[f"T{n}" for n in keys]]
    cols.extend(
        k
        for k in (
            "T1 minus T2",
            "Matched T1 minus T2",
            "State gain",
            *(f"T{n - 1} minus T{n}" for n in keys if n > 2),
        )
        if any(k in r for r in rows)
    )
    body = [
        """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Loop validation</title><style>body{font:16px system-ui;margin:4vw auto;padding:16px;max-width:1050px;color:#1c3245}p{line-height:1.5;max-width:78ch}
svg{width:100%;background:#f6f8fb;border-radius:10px}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{padding:12px;text-align:right;white-space:nowrap;border-bottom:1px solid #dde5ec}section{overflow:auto}th{font-size:14px}.pos{color:#006957}.neg{color:#ac4016}span{margin-right:24px;font-weight:650}</style>""",
        f"<h1>{escape(title)}</h1><p>Validation loss by training step. T counts passes through the recurrent layers. Lower loss is better.</p>",
    ]
    values = [r[k] for k in cols[1 : len(keys) + 1] for r in rows if k in r]
    lo, hi = min(values), max(values)
    span = max(hi - lo, 0.0001)
    first, last = rows[0]["step"], rows[-1]["step"]
    svg = [
        '<svg viewBox="0 0 940 294" role="img" aria-label="Validation loss curves by step and pass count">'
    ]
    for i in range(5):
        y = 25 + 54 * i
        svg.append(
            f'<text x="8" y="{y + 5}" fill="#506481">{hi - span * i / 4:.5f}</text><path stroke="#d7dee7" d="M95 {y}H910"/>'
        )

    def x(r):
        return 95 + 810 * (r["step"] - first) / max(1, last - first)

    for i, row in enumerate(rows):
        if i % max(1, math.ceil(len(rows) / 9)) == 0:
            svg.append(f'<text x="{x(row)}" y="277" text-anchor="middle">Step {row["step"]}</text>')
    colors = ["#586780", "#008069", "#ae4c12", "#763fa3", "#005fbf"]
    for i, k in enumerate(cols[1 : len(keys) + 1]):
        color = colors[i % len(colors)]
        body.append(f'<span style="color:{color}">● {k}</span>')
        points = [(x(r), 25 + 216 * (hi - r[k]) / span, r) for r in rows if k in r]
        xy = " ".join(f"{a},{b}" for a, b, r in points)
        svg.append(f'<polyline fill="none" stroke="{color}" stroke-width="3" points="{xy}"/>')
        for a, b, row in points:
            svg.append(
                f'<circle cx="{a}" cy="{b}" r="4" fill="{color}"><title>{k} · step {row["step"]} · {row[k]:.6f}</title></circle>'
            )
    body.extend(svg)
    body.append(
        "</svg><section><table><thead><tr>"
        + "".join(f"<th>{k}</th>" for k in cols)
        + "</tr></thead><tbody>"
    )
    for row in rows:
        body.append(f"<tr><td>{row['step']}</td>")
        for k in cols[1:]:
            if k not in row:
                body.append("<td>—</td>")
            elif k in cols[1 : len(keys) + 1]:
                body.append(f"<td>{row[k]:.6f}</td>")
            else:
                style = "pos" if row[k] > 0 else ("neg" if row[k] < 0 else "")
                body.append(f'<td class="{style}">{row[k]:+.6f}</td>')
        body.append("</tr>")
    body.append(
        """</tbody></table></section><p>Positive differences favor the extra pass. State gain compares a second pass without carried state to a second pass with it. A matched T1 control keeps the same LoRA weights when available. These are reference-token scores. Check generated answers separately.</p>"""
    )
    return "".join(body), cols


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("log", type=Path)
    p.add_argument("--title", default="Loop validation")
    p.add_argument("--out", type=Path, required=True, help="Output stem for HTML and CSV")
    args = p.parse_args()
    rows = read_scores(args.log)
    html, cols = render(rows, args.title)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".html").write_text(html)
    with args.out.with_suffix(".csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
