"""Paired single-token CPU comparison. Selection never reads either test split."""

import csv
import gzip
import json
import os
import subprocess
import sys
from importlib.metadata import version

import numpy as np
from geometry import BLOCK, POLICIES, build, data, save

from bench import environment, ram
from kernel import COUNTERS, R
from reference import exact

ARMS = ("dense", "bounded", "adaptive", "previous", "anchor", "bound", "both")
ROUNDS = 7
WARM = 64


def mem(name, arm):
    batch = data(name, "test")
    w = batch["w"]
    before = ram()
    head = build(name, arm, w)
    head.measure(batch, np.arange(WARM))
    v, d = w.shape
    pack = arm not in ("dense", "bounded")
    if arm in POLICIES:
        summary = (
            4 * (d + sum(d - (j // 64) * 64 for j in range(d)))
            + 16
            + 8 * ((v + BLOCK[name] - 1) // BLOCK[name])
        )
    elif arm == "previous":
        summary = ((v + 127) // 128) * (4 * d + 8)
    else:
        summary = 0
    memory = {
        "weights": w.nbytes,
        "packed": v * (d + 16) if pack else 0,
        "scratch": 16 * v if pack else 0,
        "map": 4 * v
        if arm in POLICIES or (arm == "previous" and name == "story")
        else 0,
        "summary": summary,
    }
    print(
        json.dumps(
            {
                "before": before,
                "after": ram(),
                "payload": memory,
                "native_setup_ns": head.setup_ns,
                "total_setup_ns": head.total_ns,
            }
        )
    )


def cost(v, d, arm, prior, c):
    dots = c["full"] + c["exact_rows"]
    rows = c["coarse"] * (d + 16) + dots * 4 * d
    ids = c["coarse"] * 4 if arm in POLICIES or (arm == "previous" and not prior) else 0
    summary = 0
    if arm in ("bound", "both"):
        summary = (
            4 * (d + sum(d - (j // 64) * 64 for j in range(d))) + 16 + 8 * c["groups"]
        )
    elif arm == "previous":
        summary = (4 * d + 8) * c["groups"]
    priors = 4 * (v + c["coarse"] + dots) if prior else 0
    return {
        "rows": rows,
        "mapping": ids,
        "summaries": summary,
        "priors": priors,
        "total": rows + summary + ids + priors,
    }


def summarize(name, batch, actual, reference, times):
    w = batch["w"]
    v, d = w.shape
    summary = {}
    rng = np.random.default_rng(71319)
    # Resample books as units. For timing, resample complete paired rounds.
    books = np.unique(batch["book"])
    ib = rng.integers(len(books), size=(10000, len(books)))
    ir = rng.integers(ROUNDS, size=(10000, ROUNDS))
    for arm, out in actual.items():
        ns = times[arm]
        wrong = int((out[:, 0] != reference).sum())
        if arm != "dense" and wrong:
            raise RuntimeError("oracle mismatch")
        means = dict(zip(COUNTERS, out[:, 1:].mean(0).tolist()))
        touched = (
            np.where(out[:, 4], v, out[:, 2])
            if arm not in ("dense", "bounded")
            else np.full(len(out), v)
        )
        skip = 1 - touched / v
        by_book = np.array([skip[batch["book"] == b].mean() for b in books])
        summary[arm] = {
            "oracle_errors": wrong,
            "float32_differences": int((out[:, 0] != actual["dense"][:, 0]).sum()),
            "mean": means,
            "rows": float(touched.mean()),
            "skip": float(skip.mean()),
            "skip_by_book": by_book.tolist(),
            "book_ci95": np.quantile(by_book[ib].mean(1), [0.025, 0.975]).tolist(),
            "fraction_skipping_quarter": float((skip >= 0.25).mean()),
            "fallback_calls": int(out[:, 4].sum()),
            "bytes": cost(v, d, arm, name == "tiny", means),
            "p50_ns": float(np.median(ns)),
            "p95_ns": float(np.quantile(ns, 0.95)),
            "round_p50_ns": np.median(ns, axis=1).tolist(),
        }
        print(
            name,
            arm,
            "p50/95 us",
            np.round(np.quantile(ns, [0.5, 0.95]) / 1000, 2),
            "rows",
            round(touched.mean(), 2),
            "full",
            round(means["full"], 2),
            flush=True,
        )
    ratios = {}
    for arm in ARMS[:-1]:
        base = np.array(summary[arm]["round_p50_ns"])
        chosen = np.array(summary["both"]["round_p50_ns"])
        dist = chosen[ir].mean(1) / base[ir].mean(1)
        ratios[arm] = {
            "ratio_of_mean_round_medians": float(chosen.mean() / base.mean()),
            "paired_round_ci95": np.quantile(dist, [0.025, 0.975]).tolist(),
            "faster_rounds": int((chosen < base).sum()),
        }
    return {
        "arms": summary,
        "both_vs": ratios,
        "states": len(reference),
        "rounds": ROUNDS,
        "warmup": WARM,
    }


def run(name):
    memory = {
        arm: json.loads(
            subprocess.check_output([sys.executable, __file__, "mem", name, arm])
        )
        for arm in ARMS
    }
    save(name + "-ram", memory)
    old = data(name, "test")
    fresh = data(name, "fresh")
    fresh["w"] = old["w"]
    w = old["w"]
    for key in ["w", "x"]:
        assert np.isfinite(fresh[key]).all()
    if name == "story":
        assert not set(map(bytes, fresh["context"])) & set(map(bytes, old["context"]))
    else:
        assert not set(zip(fresh["book"], fresh["pos"])) & set(
            zip(old["book"], old["pos"])
        )
    heads = {arm: build(name, arm, w) for arm in ARMS}
    for split, a in [("fresh", fresh), ("test", old)]:
        print(name, split, flush=True)
        n = len(a["x"])
        truth = exact(w, a["x"], a.get("q"), a["ab"])
        times = {arm: np.empty((ROUNDS, n), "i8") for arm in ARMS}
        results = {}
        rng = np.random.default_rng(627144)
        rows = []
        for r in range(ROUNDS):
            order = rng.permutation(n)
            for arm in rng.permutation(ARMS):
                head = heads[arm]
                head.measure(a, order[:WARM])
                out, ns = head.measure(a, order)
                times[arm][r] = ns
                fixed = out[np.argsort(order)]
                if r == 0:
                    results[arm] = fixed
                elif not np.array_equal(fixed, results[arm]):
                    raise ValueError("nondeterministic result")
                for i, j in enumerate(order):
                    rows.append((r, arm, i, j, a["book"][j], ns[i], truth[j], *out[i]))
        dest = name + "-" + split + "-heads"
        with gzip.open(R / (dest + ".csv.gz"), "wt", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(
                [
                    "round",
                    "arm",
                    "sequence",
                    "state",
                    "book",
                    "ns",
                    "oracle",
                    "winner",
                    *COUNTERS,
                ]
            )
            wr.writerows(rows)
        save(dest, summarize(name, a, results, truth, times))


if __name__ == "__main__":
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    if sys.argv[1:]:
        mem(*sys.argv[2:])
    else:
        info = environment()
        info["libraries"].update({k: version(k) for k in ["scipy", "threadpoolctl"]})
        save("environment", info)
        for name in ["story", "tiny"]:
            run(name)
