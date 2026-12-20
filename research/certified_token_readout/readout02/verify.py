"""Check published timing, accounting, and gate receipts without model files."""

import csv
import gzip
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
R = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "receipts"
close = np.testing.assert_allclose


def read(name):
    return json.loads((R / (name + ".json")).read_text())


def check_phase():
    report = read("phase")
    path = R / "phase_inputs.csv"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == report["inputs"]
    with path.open() as f:
        rows = list(csv.DictReader(f))
    assert len({r["prefix"][:8] for r in rows}) == len(rows) == 3072
    assert len({tuple(r[k] for k in "xyuv") for r in rows}) == 3072
    acc = np.asarray(report["by_seed_panel_hits"]) / 1024
    assert acc.shape == (32, 3, 3)
    close(acc.mean((0, 1)), report["accuracy"])
    for j, head in enumerate(("sine", "local"), 1):
        delta = acc[:, :, 0] - acc[:, :, j]
        p = report[head]
        close(delta.mean(0), p["panels"])
        close(delta.mean(), p["phase_delta"])
        assert p["passes"] == bool(p["crossed95"][0] > 0 and np.all(delta.mean(0) > 0))
    assert report["ideal_gate"] == (
        report["sine"]["passes"] and report["local"]["passes"]
    )


def check_heads(name, split):
    large = name == "story"
    v, d, b = (10000, 512, 32) if large else (512, 64, 8)
    key = f"{name}-{split}-heads"
    report = read(key)
    n = report["states"]
    iters = report["rounds"]
    groups = defaultdict(list)
    oracle = {}
    with gzip.open(R / (key + ".csv.gz"), "rt") as f:
        for row in csv.DictReader(f):
            arm = row.pop("arm")
            rec = {k: int(z) for k, z in row.items()}
            j = rec["state"]
            assert oracle.setdefault(j, rec["oracle"]) == rec["oracle"]
            groups[arm].append(rec)
    assert groups.keys() == report["arms"].keys()
    assert set(oracle) == set(range(n))
    dense = {r["state"]: r["winner"] for r in groups["dense"]}
    for arm, rows in groups.items():
        info = report["arms"][arm]
        assert len(rows) == n * iters == len({(r["round"], r["state"]) for r in rows})
        assert (
            sum(r["winner"] != r["oracle"] for r in rows)
            == iters * info["oracle_errors"]
        )
        assert (
            sum(r["winner"] != dense[r["state"]] for r in rows)
            == iters * info["float32_differences"]
        )
        if arm != "dense":
            assert not info["oracle_errors"]
        assert sum(r["fallback"] for r in rows) == iters * info["fallback_calls"]
        for k, x in info["mean"].items():
            close(np.mean([r[k] for r in rows]), x)
        ns = np.array([r["ns"] for r in rows]).reshape(iters, n)
        close(np.quantile(ns, [0.5, 0.95]), [info["p50_ns"], info["p95_ns"]])
        close(np.median(ns, 1), info["round_p50_ns"])
        payload = []
        touched = []
        for r in rows:
            k = r["coarse"]
            full = r["full"] + r["exact_rows"]
            assert 0 <= k <= v
            if arm in ("bound", "both"):
                assert k == min(v, b * ((v + b - 1) // b - r["pruned"]))
                assert r["groups"] == (k + b - 1) // b + int(k < v)
                # d/64 triangular blocks, each holding 64 x 64 float32.
                m = d // 64
                overhead = (
                    4 * (d + 4096 * m * (m + 1) // 2) + 16 + 8 * r["groups"] + 4 * k
                )
            elif arm == "previous":
                overhead = (4 * d + 8) * r["groups"] + 4 * k * large
            else:
                if arm in ("adaptive", "anchor"):
                    assert k == v
                overhead = 4 * k if arm == "anchor" else 0
            touched.append(v if r["fallback"] or not k else k)
            reads = k * (d + 16) + full * d * 4 + overhead
            payload.append(reads if large else reads + 4 * (v + k + full))
        close(np.mean(payload), info["bytes"]["total"])
        close(np.mean(touched), info["rows"])
        close(1 - np.mean(touched) / v, info["skip"])
    print(key, len(groups) * n * iters, "timings checked")


def check_stream():
    report = read("stream")
    baseline = json.loads((ROOT.parent / "receipts/stream.json").read_text())
    for arm, info in report["summary"].items():
        old = [
            (r["book"], r["window"], r["projections"])
            for r in baseline["records"]
            if r["arm"] == "dense"
        ]
        chosen = [r for r in report["records"] if r["arm"] == arm]
        assert old == [(r["book"], r["window"], r["projections"]) for r in chosen]
        assert sum(r["routed"] for r in chosen) == 5376
        times = []
        for row in chosen:
            en = report["encoding"][row["book"]]
            times.append(
                (row["ns"] / row["tokens"] + np.median(en["ns"]) / en["tokens"]) / 1000
            )
            if arm != "dense":
                assert row["differences"] == 0
        close(np.mean(times), info["mean_us"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    check_phase()
    for name in ("story", "tiny"):
        for split in ("fresh", "test"):
            check_heads(name, split)
    check_stream()
    print("Phase, readouts and stream verified.")
