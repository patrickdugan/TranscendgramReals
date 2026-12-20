"""Reconstruct paired time savings and verify all published records offline."""

import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np

ARMS = ("previous", "tiles", "dense", "previous_draft", "combined", "dense_draft")
R = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else Path(__file__).resolve().parent / "receipts"
)


def load(tag):
    return json.loads((R / f"{tag}.json").read_text())


def compare(t, c, idx):
    x, y = t.sum(), c.sum()
    draws = 100 * (1 - t[idx].sum(1) / c[idx].sum(1))
    return {
        "saving_pct": float(100 * (1 - x / y)),
        "ci95_pct": np.quantile(draws, [0.025, 0.975]).tolist(),
        "prompt_wins": int((t < c).sum()),
    }


def analyze(raw, group):
    keys = {
        "all": list(range(16)),
        "books": [i for i, g in enumerate(group) if g == "books"],
        "tasks": [i for i, g in enumerate(group) if g == "tasks"],
    }
    assert keys["books"] == list(range(8)) and keys["tasks"] == list(range(8, 16))
    rng = np.random.default_rng(40520)
    draws = rng.integers(8, size=(10000, 16))
    draws[:, 8:] += 8
    summary = {}
    for name, ids in keys.items():
        idx = draws[:, ids] - min(ids)
        totals = {}
        results = {}
        for arm in ARMS:
            rows = [r for r in raw if r["arm"] == arm and r["prompt"] in ids]
            size = sum(len(r["ids"]) for r in rows)
            ns = np.array(
                [
                    [
                        next(
                            r["wall_ns"]
                            for r in rows
                            if r["round"] == k and r["prompt"] == j
                        )
                        for j in ids
                    ]
                    for k in (0, 1)
                ]
            )
            totals[arm] = ns
            results[arm] = {
                "outputs_per_pass": size // 2,
                "batches_per_pass": sum(r["batches"] for r in rows) // 2,
                "positions_per_pass": sum(r["positions"] for r in rows) // 2,
                "wall_ms_per_output": float(ns.sum() / size / 1e6),
                "decode_ms_per_output": sum(r["decode_ns"] for r in rows) / size / 1e6,
                "readout_ms_per_output": sum(r["head_ns"] for r in rows) / size / 1e6,
                "mean_screened": sum(r["coarse"] for r in rows) / size,
                "mean_full": sum(r["full"] for r in rows) / size,
                "round_ms_per_output": (ns.sum(axis=1) / size * 2e-6).tolist(),
                "p50_p95_request_ms": np.quantile(ns / 1e6, [0.5, 0.95]).tolist(),
                "fallback_per_pass": sum(r["exact"] for r in rows) // 2,
            }
        effects = {}
        for a, b in [("combined", c) for c in ARMS if c != "combined"] + [
            ("previous_draft", "previous"),
            ("tiles", "previous"),
            ("dense_draft", "dense"),
        ]:
            ta, tb = totals[a], totals[b]
            effect = compare(ta.sum(0), tb.sum(0), idx)
            effect["by_round_pct"] = (100 * (1 - ta.sum(1) / tb.sum(1))).tolist()
            effects[a + "_vs_" + b] = effect
        a = totals["combined"].sum(0)
        b = totals["previous"].sum(0)
        leave_out = 100 * (1 - (a.sum() - a) / (b.sum() - b))
        summary[name] = {
            "arms": results,
            "effects": effects,
            "one_prompt_removed_pct": dict(
                zip(map(str, ids), leave_out.tolist(), strict=True)
            ),
        }
    # Post hoc. Four instruction prompts accepted at least one draft.
    selected = sorted(
        {
            r["prompt"]
            for r in raw
            if r["arm"] == "combined"
            and group[r["prompt"]] == "tasks"
            and r["batches"] < len(r["ids"])
        }
    )
    other = [i for i in range(16) if i not in selected]

    def total(method):
        return sum(
            r["wall_ns"] for r in raw if r["arm"] == method and r["prompt"] in other
        )

    summary["all"]["posthoc_exclude_reused_tasks"] = {
        "excluded": selected,
        "saving_pct": 100 * (1 - total("combined") / total("previous")),
    }
    return summary


def validate(timing, cases):
    raw = timing["raw"]
    rng = np.random.default_rng(40519)
    perms = [rng.permutation(ARMS).tolist() for _ in range(16)]
    expected = [
        (n, i, arm)
        for n in range(2)
        for i in rng.permutation(16).tolist()
        for arm in (perms[i] if n == 0 else perms[i][::-1])
    ]
    assert [(r["round"], r["prompt"], r["arm"]) for r in raw] == expected
    assert timing["steps"] == 20 and timing["order_seed"] == 40519
    assert len({c["name"] for c in cases}) == len(cases) == 16
    answers = {}
    paths = {}
    for r in raw:
        a = r["arm"]
        i = r["prompt"]
        k = len(r["ids"])
        assert 0 < k <= 20 and (k == 20 or r["ids"][-1] in (151643, 151645))
        assert not ({151643, 151645} & set(r["ids"][:-1]))
        assert (
            0 < r["head_ns"] <= r["decode_ns"] < r["wall_ns"]
            and r["wall_ns"] >= r["prefill_and_encode_ns"] + r["decode_ns"]
        )
        assert r["batches"] <= k <= r["positions"] <= r["batches"] * 4
        if a in ("dense", "tiles", "previous"):
            assert r["batches"] == k == r["positions"]
        if a.startswith("dense"):
            assert r["coarse"] == 0 and r["full"] == 151936 * k
        else:
            assert r["coarse"] <= 151936 * k and r["coarse"] % 64 == 0
            assert k <= r["full"] <= r["coarse"]
            assert answers.setdefault(i, (r["ids"], r["hidden"])) == (
                r["ids"],
                r["hidden"],
            )
        key = (a, i)
        val = [
            r[x]
            for x in (
                "batches",
                "positions",
                "coarse",
                "full",
                "exact",
                "ids",
                "hidden",
            )
        ]
        assert paths.setdefault(key, val) == val
    assert all(
        paths["previous", i][2:] == paths["previous_draft", i][2:]
        and paths["tiles", i][2:] == paths["combined", i][2:]
        for i in answers
    )
    return [v for i in range(16) for v in answers[i][0]]


def check_heads(ids):
    summary = load("heads")
    with gzip.open(R / "heads.csv.gz", "rt") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(ids) * 9
    for a, s in summary.items():
        data = [row for row in rows if row["arm"] == a]
        assert (
            len({(r["round"], r["state"]) for r in data}) == len(data) == 3 * len(ids)
        )
        for row in data:
            assert int(row["truth"]) == ids[int(row["state"])]
            if a != "dense":
                assert row["truth"] == row["id"]
        t = np.array([int(row["ns"]) for row in data]) / 1e6
        np.testing.assert_allclose(
            [np.median(t), np.quantile(t, 0.95), t.mean()],
            [s["median_ms"], s["p95_ms"], s["mean_ms"]],
        )
        np.testing.assert_allclose(
            np.median(t.reshape(3, -1), axis=1), s["round_medians_ms"]
        )
        for field in ("coarse", "full"):
            np.testing.assert_allclose(
                np.mean([int(row[field]) for row in data]), s["mean_" + field]
            )
        assert sum(int(r["exact"]) for r in data) == s["fallbacks"] * 3
        assert sum(r["id"] != r["truth"] for r in data) == s["oracle_errors"] * 3
    print(len(rows), "isolated timings checked")


def check_audit(ids):
    a = load("audit")
    assert (
        a["n"] == len(ids)
        and a["oracle_errors"] == 0
        and [r["id"] for r in a["rows"]] == ids
    )
    for row in a["rows"]:
        assert (
            row["margin"] >= 0
            and row["second"] != row["id"]
            and row["integer_rows"] >= 2
        )
    for k, val in a["summary"].items():
        if k.endswith("linf"):
            assert val == max(r[k] for r in a["rows"])
        else:
            assert val == sum(r[k] != r["id"] for r in a["rows"])
    print(len(ids), "oracle decisions checked", a["summary"])


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    timing = load("timing")
    cases = load("prompts")
    ids = validate(timing, cases)
    summary = analyze(timing["raw"], [p["group"] for p in cases])
    if "--write" in sys.argv[2:]:
        (R / "summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n"
        )
    assert summary == load("summary")
    for group, s in summary.items():
        for k, d in s["effects"].items():
            print(
                group,
                k,
                np.round([d["saving_pct"], *d["ci95_pct"], *d["by_round_pct"]], 2),
            )
    print(len(timing["raw"]), "end-to-end timings checked")
    check_heads(ids)
    check_audit(ids)
    if (R / "stock.json").is_file():
        stock = load("stock")
        assert stock["greedy_argmax_checked"]
        assert [r["prompt"] for r in stock["raw"]] == list(range(16))
        assert stock["emitted"] == sum(len(r["ids"]) for r in stock["raw"])
        np.testing.assert_allclose(
            stock["wall_ms_per_token"],
            sum(r["wall_ns"] for r in stock["raw"]) / stock["emitted"] / 1e6,
        )
        for row in stock["raw"]:
            expected = next(
                r["ids"]
                for r in timing["raw"]
                if r["arm"] == "combined" and r["prompt"] == row["prompt"]
            )
            shared = row["shared_prefix"]
            assert (row["ids"] == expected) == row["same"]
            assert 0 <= shared <= min(len(expected), len(row["ids"]))
            assert expected[:shared] == row["ids"][:shared]
            assert (
                shared == min(len(expected), len(row["ids"]))
                or expected[shared] != row["ids"][shared]
            )
        assert stock["exact_sequences"] == sum(r["same"] for r in stock["raw"])
        print("Unmodified Transformers generation checked")
    assert not any(r["changed"] for r in load("drift") if r["mode"] == "stable")


if __name__ == "__main__":
    main()
