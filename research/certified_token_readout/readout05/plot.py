"""Paired time savings. Produce a dependency-free SVG from the verified summary."""

import argparse
import json
from html import escape
from pathlib import Path

from summarize import HERE


def chart(root):
    d = json.loads((root / "results.json").read_text())
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 558" width="980" height="558" role="img" aria-labelledby="title desc">',
        '<title id="title">Elapsed time saved by row transfer</title>',
        '<desc id="desc">Paired prompt bootstrap intervals relative to each listed control. Negative values mean slower.</desc>',
        '<rect width="980" height="558" fill="#fafbf9"/>',
        '<g font-family="DejaVu Sans, sans-serif">',
    ]

    def text(x, y, s, size=15, bold=False, color="#203544", anchor="start"):
        out.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if bold else 400}" text-anchor="{anchor}" fill="{color}">{escape(s)}</text>'
        )

    def line(x1, y1, x2, y2, color, width=1):
        out.append(
            f'<path d="M{x1:.1f} {y1} L{x2:.1f} {y2}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linecap="round"/>'
        )

    def x(v):
        return 490 + v * 4.8

    text(26, 40, "Time saved by learning the output format", 26, True)
    text(
        26,
        68,
        "Qwen3-1.7B  /  greedy BF16  /  four CPU threads  /  one request at a time",
        15,
        color="#476272",
    )
    for v in range(-40, 61, 20):
        line(
            x(v), 118, x(v), 467, "#778998" if not v else "#dce4e6", 1.6 if not v else 1
        )
        text(x(v), 108, f"{v:+}%" if v else "0", 13, anchor="middle")
    text(26, 108, "Comparison", 14, True)
    text(953, 108, "Saving  [95% CI]", 14, True, anchor="end")
    primary = d["primary"]

    def row(y, name, obj, bold=False):
        point = obj["saving_pct"]
        lo, hi = obj["ci95_pct"]
        color = "#047065" if lo > 0 else "#9e491e" if hi < 0 else "#5b637b"
        text(26, y + 5, name, 14, bold)
        line(x(lo), y, x(hi), y, color, 4)
        out.append(
            f'<circle cx="{x(point):.1f}" cy="{y}" r="6" fill="{color}" stroke="#fafbf9" stroke-width="1.5"/>'
        )
        text(
            953, y + 5, f"{point:+.1f}  [{lo:+.1f}, {hi:+.1f}]", 14, bold, color, "end"
        )

    text(26, 141, "12 record transformations", 16, True)
    row(168, "Fastest matched control", primary["vs_fastest"], True)
    for j, (name, key) in enumerate(
        [
            ("Lookup, first match", "lookup"),
            ("Longest suffix", "longest"),
            ("Short suffix (ablation)", "suffix"),
            ("Serial, packed", "serial"),
        ]
    ):
        row(201 + 33 * j, name, primary["vs"][key])
    row(333, "Arctic suffix tree¹", d["supplement"]["vs_fastest"])
    row(366, "Best per prompt²", primary["vs_per_prompt_min"])
    text(26, 415, "8 other prompts", 16, True)
    row(445, "Fastest matched control", d["other"]["vs_fastest"], True)
    line(26, 478, 954, 478, "#c5d0d4")
    text(
        26,
        507,
        "Positive means less time. Intervals resample whole prompts and retain both rounds.",
        14,
    )
    text(
        26,
        532,
        "¹ Separate one-round comparison.    ² Chooses the cheapest matched control for each prompt after timing.",
        13,
    )
    out.append("</g></svg>")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, nargs="?", default=HERE / "receipts")
    base = parser.parse_args().root
    (base / "latency.svg").write_text(chart(base))
