"""Draw a static, dependency-free interval plot from the recomputed summary."""

import json
import math
import sys
from pathlib import Path


def plot(root):
    data = json.loads((root / "summary.json").read_text())
    header = "Qwen3-1.7B   /   CPU greedy decoding"
    rows = []
    for label, key in [
        ("vs. serial 02", "previous"),
        ("vs. 02 with the same drafts", "previous_draft"),
        ("vs. dense with the same drafts", "dense_draft"),
    ]:
        for group, name in [
            ("all", "All 16 prompts"),
            ("books", "Book continuations"),
            ("tasks", "Instructions"),
        ]:
            row = data[group]["effects"]["combined_vs_" + key]
            lo, hi = row["ci95_pct"]
            rows.append((label, name, row["saving_pct"], lo, hi))
    low = math.floor(min(0, min(r[3] for r in rows)) / 10) * 10
    high = math.ceil(max(0, max(r[4] for r in rows)) / 10) * 10

    def coord(v):
        return 275 + 435 * (v - low) / (high - low)

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 634" width="980" height="634" role="img" aria-labelledby="title desc">',
        '<title id="title">Time saved by the combined decoder</title><desc id="desc">Percent reduction in total elapsed time relative to three controls, by workload. Lines show paired 95 percent bootstrap intervals. Positive values favor the combined decoder.</desc>',
        '<rect width="980" height="634" fill="#fafbfc"/>',
        '<g font-family="DejaVu Sans, sans-serif" fill="#182a42">',
    ]

    def label(x, y, s, size=16, weight=400, color="#182a42", anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" fill="{color}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}">{s}</text>'
        )

    label(28, 32, header, 14, 700, "#326572")
    label(28, 72, "Time saved by the combined decoder", 29, 700)
    label(
        28,
        101,
        "Positive values favor the combined decoder. Lines show paired 95% bootstrap intervals.",
        17,
    )
    label(952, 140, "Savings  [95% interval]", 15, 700, anchor="end")
    for tick in range(low, high + 1, 10):
        x = coord(tick)
        color = "#44607b" if tick == 0 else "#dce3e9"
        svg.append(
            f'<path d="M{x} 152 V592" stroke="{color}" stroke-width="{2 if tick == 0 else 1}"/>'
        )
        label(x, 140, f"{tick}%", 15, anchor="middle")
    for n, (group, name, mid, a, b) in enumerate(rows):
        start = 174 + 150 * (n // 3)
        if n % 3 == 0:
            label(28, start, group, 16, 700)
        y = start + 31 + 34 * (n % 3)
        color = ["#0c6475", "#435988", "#ad542a"][n % 3]
        label(40, y + 5, name, 16, color=color)
        svg.append(
            f'<path d="M{coord(a)} {y} H{coord(b)}" stroke="{color}" stroke-width="4" stroke-linecap="round"/><circle cx="{coord(mid)}" cy="{y}" r="7" fill="{color}" stroke="white" stroke-width="1.5"/>'
        )
        label(
            952,
            y + 5,
            f"{mid:+.1f}%  [{a:+.1f}, {b:+.1f}]",
            16,
            700 if n % 3 == 0 else 400,
            color,
            "end",
        )
    label(
        28,
        619,
        "Two rounds per prompt. Eight books and eight instructions. All times include input encoding and prefill.",
        14,
        400,
        "#415578",
    )
    svg.append("</g></svg>")
    (root / "latency.svg").write_text("\n".join(svg) + "\n")


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
