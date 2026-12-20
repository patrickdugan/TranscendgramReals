"""Offline reconciliation of raw trial times, token accounting and ideal search."""

import csv
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

R = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else Path(__file__).resolve().parent / "receipts"
)
close = np.testing.assert_allclose


def read(name):
    return json.loads((R / (name + ".json")).read_text())


def check_runs(tag, checks, inputs):
    obj = read(tag)
    raw = obj["raw"]
    books = sorted({p["book"] for p in inputs})
    assert len(books) == 7 and len(inputs) == 14
    assert obj["rounds"] == 5 and len(obj["arms"]) == 6
    assert obj["summary"].keys() == obj["arms"].keys()
    for b in books:
        assert [p["start"] for p in inputs if p["book"] == b] == [0, 768]
    rng = np.random.default_rng(obj["seed"])
    order = [
        (r, i, arm)
        for r in range(obj["rounds"])
        for i in rng.permutation(len(inputs))
        for arm in rng.permutation(list(obj["arms"]))
    ]
    assert [(r["round"], r["prompt"], r["arm"]) for r in raw] == order
    assert len(raw) == len(inputs) * obj["rounds"] * len(obj["arms"])
    assert len({(r["arm"], r["round"], r["prompt"]) for r in raw}) == len(raw)
    times = {}
    for arm, summary in obj["summary"].items():
        rows = [r for r in raw if r["arm"] == arm]
        assert len(rows) == obj["rounds"] * len(inputs)
        for row in rows:
            i = row["prompt"]
            assert row["book"] == inputs[i]["book"]
            assert row["wall_ns"] >= row["prefill_ns"] + row["decode_ns"]
            assert (
                row["batches"]
                <= row["emitted"]
                <= row["positions"]
                <= 4 * row["batches"]
            )
            if arm != "dense":
                out = checks["prompts"][i]["outputs"]
                assert row["changes"] == 0 and row["emitted"] == len(out)
                assert row["eos"] == int(out[-1] == 256)
        for key in (
            "emitted",
            "positions",
            "batches",
            "full",
            "compressed",
            "changes",
            "fallback",
            "eos",
        ):
            assert sum(r[key] for r in rows) == summary[key]
        close(
            summary["total_us_per_output"],
            sum(r["wall_ns"] for r in rows) / 1000 / summary["emitted"],
        )
        close(
            summary["decode_us_per_output"],
            sum(r["decode_ns"] for r in rows) / 1000 / summary["emitted"],
        )
        times[arm] = np.array(
            [sum(r["wall_ns"] for r in rows if r["book"] == b) for b in books]
        )
    idx = np.random.default_rng(33409).integers(len(books), size=(10000, len(books)))
    for arm, t in times.items():
        s = obj["summary"][arm]["combined_vs_this"]
        close(times["combined"].sum() / t.sum(), s["ratio"])
        close(
            np.quantile(times["combined"][idx].sum(1) / t[idx].sum(1), [0.025, 0.975]),
            s["book_ci95"],
        )
        assert int((times["combined"] < t).sum()) == s["wins"]
    print(tag, len(raw), "prompt timings verified")
    for arm in ("previous_draft", "tiles", "combined"):
        x, y = times[arm], times["previous"]
        reduction = 1 - x[idx].sum(1) / y[idx].sum(1)
        print(
            arm,
            "time saved vs serial 02 (%)",
            round(100 * (1 - x.sum() / y.sum()), 2),
            np.round(np.quantile(100 * reduction, [0.025, 0.975]), 2),
        )


def check_heads(tag, truth):
    obj = read(tag)
    records = defaultdict(list)
    with gzip.open(R / (tag + ".csv.gz"), "rt") as f:
        for row in csv.DictReader(f):
            arm = row.pop("arm")
            r = {k: int(v) for k, v in row.items()}
            records[arm].append(r)
            assert r["oracle"] == truth[r["state"]]
            if arm != "dense":
                assert r["winner"] == r["oracle"]
            if arm in ("tiles", "all_tiles"):
                assert r["coarse"] == min(10000, 64 * (157 - r["pruned"]))
                assert r["full"] == r["survivors"] >= 1
    assert obj["n"] == len(truth) and obj["rounds"] == 7
    assert records.keys() == obj["arms"].keys()
    for arm, rows in records.items():
        a = obj["arms"][arm]
        assert (
            len(rows)
            == len(truth) * obj["rounds"]
            == len({(r["round"], r["state"]) for r in rows})
        )
        ns = np.array([r["ns"] for r in rows]).reshape(obj["rounds"], -1)
        close(np.quantile(ns, [0.5, 0.95]), [a["p50_ns"], a["p95_ns"]])
        close(np.median(ns, 1), a["round_p50_ns"])
        for key, value in a["mean"].items():
            close(value, np.mean([r[key] for r in rows]))
        assert a["oracle_errors"] * obj["rounds"] == sum(
            r["oracle"] != r["winner"] for r in rows
        )
        assert a["fallback"] * obj["rounds"] == sum(r["fallback"] for r in rows)
    print(tag, sum(map(len, records.values())), "query timings verified")


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    checks = read("checks")
    inputs = read("prompts")
    truth = [j for r in checks["prompts"] for j in r["outputs"]]
    assert len(truth) == checks["exact_ids"] and not checks["oracle_disagreements"]
    for tag in ("online", "repeat"):
        check_runs(tag, checks, inputs)
    if (R / "replay.json").exists():
        check_runs("replay", checks, inputs)
        repeat, replay = read("repeat"), read("replay")
        assert repeat["seed"] == replay["seed"]

        def untimed(row):
            return {k: v for k, v in row.items() if not k.endswith("_ns")}

        for a, b in zip(repeat["raw"], replay["raw"], strict=True):
            assert untimed(a) == untimed(b)
    for tag in ("heads", "heads-repeat"):
        check_heads(tag, truth)
    q = read("quantum")
    cases = read("challenges")
    assert [i for i, n in enumerate(cases["challenger_counts"]) if n >= 4] == [
        r["state"] for r in cases["cases"]
    ]
    assert cases["states"] == len(truth) == len(cases["challenger_counts"])
    assert q["cases"] == len(cases["cases"])
    assert q["comparisons_to_build_masks"] == 4 * q["cases"]
    assert q["shots_per_case_simulated"] == 512
    assert q["qpu_seconds"] == 0 and q["ibm_jobs"] == []
    assert [row["mask"] for row in q["circuits"]] == list(range(16))
    for row in q["circuits"]:
        n = row["mask"].bit_count()
        # After one diffusion the amplitude of each unmarked state is
        # (1-n)/2, and that of each marked state is (3-n)/2.
        expected = [
            ((3 if row["mask"] & (1 << i) else 1) - n) ** 2 / 4 for i in range(4)
        ]
        close(row["probabilities"], expected, atol=1e-12)
        close(row["hit"], n * (3 - n) ** 2 / 4, atol=1e-12)
    marks = [c["marked"] for c in cases["cases"]]
    assert (
        q["cases_by_marked_count"]
        == np.bincount(list(map(len, marks)), minlength=5).tolist()
    )
    close(q["first_hit"], np.mean([0 in m for m in marks]))
    close(q["classical_known_mask_hit"], np.mean([bool(m) for m in marks]))
    assert len(q["shot_hits"]) == len(marks)
    p = []
    for case in cases["cases"]:
        assert truth[case["state"]] == case["winner"]
        assert len({case["anchor"], *case["challengers"]}) == 5
        assert set(case["marked"]) <= set(range(4))
        if case["winner"] in case["challengers"]:
            assert case["challengers"].index(case["winner"]) in case["marked"]
        k = len(case["marked"])
        if case["winner"] == case["anchor"]:
            assert not k
        p.append(k / 4)
    close(q["uniform_hit"], np.mean(p))
    close(q["ideal_hit"], np.mean(np.sin(3 * np.arcsin(np.sqrt(p))) ** 2))
    close(q["finite_shot_hit"], np.mean(q["shot_hits"]) / q["shots_per_case_simulated"])
    print("Quantum comparison verified on", len(p), "groups")


if __name__ == "__main__":
    main()
