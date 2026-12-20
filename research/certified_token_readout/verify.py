"""Reconcile the published summaries and raw per-query receipts offline."""

import csv
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("receipts")


def load(name):
    return json.loads((root / (name + ".json")).read_text())


def heads(name, report):
    v, d = report["shape"]
    n = report["states"]
    rounds = report["rounds"]
    table = defaultdict(list)
    truth = {}
    with gzip.open(root / (name + ".csv.gz"), "rt") as f:
        for row in csv.DictReader(f):
            arm = row.pop("arm")
            r = {k: int(x) for k, x in row.items()}
            j = r["state"]
            key = (r["book"], r["position"], r["oracle"])
            assert truth.setdefault(j, key) == key
            table[arm].append(r)
    assert set(truth) == set(range(n))
    assert table.keys() == report["arms"].keys()
    dense = {r["state"]: r["winner"] for r in table["dense"]}
    for arm, rows in table.items():
        s = report["arms"][arm]
        assert len(rows) == rounds * n
        assert len({(r["round"], r["state"]) for r in rows}) == n * rounds
        assert {r["round"] for r in rows} == set(range(rounds))
        assert (
            sum(r["winner"] != r["oracle"] for r in rows) == rounds * s["oracle_errors"]
        )
        assert (
            sum(r["winner"] != dense[r["state"]] for r in rows)
            == rounds * s["fp32_differences"]
        )
        if arm != "dense":
            assert s["oracle_errors"] == 0
        ns = [r["ns"] for r in rows]
        np.testing.assert_allclose(
            np.quantile(ns, [0.5, 0.95]), [s["p50_ns"], s["p95_ns"]]
        )
        for k, expected in s["mean"].items():
            np.testing.assert_allclose(np.mean([r[k] for r in rows]), expected)
        lengths = []
        touched = []
        for r in rows:
            compressed = r["coarse"]
            if s["block"]:
                b = s["block"]
                assert r["groups"] == (v + b - 1) // b
                assert v - compressed in (
                    r["pruned"] * b,
                    r["pruned"] * b - (b - v % b) % b,
                )
            elif arm == "adaptive":
                assert compressed == v
            touched.append(v if r["fallback"] or not compressed else compressed)
            dots = r["full"] + r["exact_rows"]
            lengths.append(
                compressed * (d + 16 + 4 * (s["mode"] == "ordered"))
                + dots * 4 * d
                + r["groups"] * (4 * d + 8)
                + (4 * (v + compressed + dots) if name == "tiny" else 0)
            )
        np.testing.assert_allclose(np.mean(touched), s["touched"])
        np.testing.assert_allclose(np.mean(lengths), s["logical_bytes"]["total"])
    print(name, n, "states,", n * rounds * len(table), "timings reconciled")


def main():
    if not __debug__:
        raise RuntimeError("use normal Python with assertions")
    replay = load("replay")
    hist = np.sum([v["histogram"] for v in replay["per_seed"].values()], axis=0)
    assert hist.sum() == replay["oracle"]["checked"] == 355059
    assert hist[1] / hist.sum() == replay["info"]["first_pass_fraction"]
    assert replay["oracle"]["disagreements"] == 0
    for name, report in load("heads").items():
        heads(name, report)
    stream = load("stream")
    for arm, summary in stream["summary"].items():
        a = [r for r in stream["records"] if r["arm"] == arm]
        assert len(a) == 21 and sum(r["routed"] for r in a) == 5376
        times = []
        for r in a:
            e = stream["encoding"][r["book"]]
            times.append(
                (r["ns"] / r["tokens"] + np.median(e["ns"]) / e["tokens"]) / 1000
            )
            if arm != "dense":
                assert r["differences"] == 0
        np.testing.assert_allclose(np.mean(times), summary["mean_us"])
    print("Pilot and stream receipts reconciled")


if __name__ == "__main__":
    main()
