"""Readout-only cost, counters and comparator inputs from real generation."""

import csv
import gzip
import hashlib
import json
import os
import subprocess
import sys
from time import perf_counter_ns

import numpy as np
from geometry import Nested, data
from reader import OUT, Tiles, config, geometry, save

from bench import environment, ram
from kernel import COUNTERS, Head, T

ARMS = ("dense", "bounded", "adaptive", "previous", "all_tiles", "tiles")
ROUNDS = 7


def states():
    checks = json.loads((OUT / "checks.json").read_text())
    x = np.load(T / "generated03.npy")
    assert hashlib.sha256(x).hexdigest() == checks["hidden_sha256"]
    ids = np.array([j for p in checks["prompts"] for j in p["outputs"]])
    assert (
        len(x) == len(ids) == checks["exact_ids"]
        and checks["oracle_disagreements"] == 0
    )
    return x, ids


def build(w, arm):
    if arm in ("dense", "bounded", "adaptive"):
        return Head(w, arm, borrow=True)
    proposal = geometry(w)
    if arm == "previous":
        return Nested(w, proposal, "both", 32)
    return Tiles(w, proposal, config(), gate=arm == "tiles")


def timed(head, x, order):
    if isinstance(head, Tiles):
        return head.measure(x, order)
    return head.measure(
        {"x": x, "ab": np.tile(np.array([1, 0], "f"), (len(x), 1))}, order
    )


def memory(arm):
    w = data("story", "dev")["w"]
    x, _ = states()
    before = ram()
    start = perf_counter_ns()
    head = build(w, arm)
    ns = perf_counter_ns() - start
    timed(head, x, np.arange(64))
    print(json.dumps({"setup_ns": ns, "before": before, "after": ram()}))


def bytes_read(arm, values):
    # Charge padding, scales, IDs and projection summaries, even when cached.
    extra = values["exact_rows"]
    coarse = values["coarse"]
    packed = coarse * (512 + 16)
    ids = 0
    if arm == "previous":
        ids = 4 * coarse
    elif arm in ("tiles", "all_tiles"):
        packed = 64 * np.ceil(coarse / 64) * (512 + 12)
        ids = 4 * values["full"]
    summary = 0
    if arm in ("previous", "tiles"):
        summary = 4 * (147456 + 512) + 16 + 8 * values["groups"]
    return packed + ids + summary + (values["full"] + extra) * 2048


def run(repeat=False):
    tag = "heads-repeat" if repeat else "heads"
    w = data("story", "dev")["w"]
    x, ref = states()
    n = len(x)
    mem = {
        arm: json.loads(subprocess.check_output([sys.executable, __file__, arm]))
        for arm in ARMS
    }
    heads = {arm: build(w, arm) for arm in ARMS}
    rng = np.random.default_rng(39014 if repeat else 39013)
    raw = []
    results = {}
    for r in range(ROUNDS):
        order = rng.permutation(n)
        for arm in rng.permutation(ARMS):
            h = heads[arm]
            timed(h, x, order[:64])
            out, ns = timed(h, x, order)
            fixed = out[np.argsort(order)]
            if r == 0:
                results[arm] = fixed
            else:
                np.testing.assert_array_equal(results[arm], fixed)
            if arm != "dense":
                np.testing.assert_array_equal(out[:, 0], ref[order])
            for i, j in enumerate(order):
                raw.append((r, arm, i, j, ns[i], ref[j], *out[i]))
    with gzip.open(OUT / (tag + ".csv.gz"), "wt", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["round", "arm", "order", "state", "ns", "oracle", "winner", *COUNTERS]
        )
        writer.writerows(raw)
    summary = {}
    for arm in ARMS:
        out = results[arm]
        ns = np.array([row[4] for row in raw if row[1] == arm]).reshape(ROUNDS, n)
        counts = dict(zip(COUNTERS, out[:, 1:].mean(0).tolist()))
        touched = (
            np.where(out[:, 4], len(w), out[:, 2])
            if arm not in ("dense", "bounded")
            else np.full(n, len(w))
        )
        logical = np.mean(
            [bytes_read(arm, dict(zip(COUNTERS, row[1:]))) for row in out]
        )
        summary[arm] = {
            "mean": counts,
            "touched": float(touched.mean()),
            "logical_bytes": float(logical),
            "oracle_errors": int(np.sum(out[:, 0] != ref)),
            "fallback": int(out[:, 4].sum()),
            "p50_ns": float(np.median(ns)),
            "p95_ns": float(np.quantile(ns, 0.95)),
            "round_p50_ns": np.median(ns, axis=1).tolist(),
            "memory": mem[arm],
        }
        print(
            arm,
            np.quantile(ns, [0.5, 0.95]),
            touched.mean(),
            counts["full"],
            flush=True,
        )
    env = environment()
    env["tiles_sha256"] = hashlib.sha256((T / "tiles.so").read_bytes()).hexdigest()
    save(tag, {"arms": summary, "n": n, "rounds": ROUNDS, "environment": env})


def units(a):
    # Binary32 expressed as a Python integer in units of 2^-149.
    return [
        v << (150 - q.bit_length()) for v, q in (float(t).as_integer_ratio() for t in a)
    ]


def challenges():
    w = data("story", "dev")["w"]
    x, ref = states()
    method = build(w, "tiles")
    records = []
    counts = []
    for i, h in enumerate(x):
        winner, cnt, ids = method.one(h, trace=True)
        assert winner == ref[i] and cnt[3] == 0 and winner in ids
        counts.append(len(ids) - 1)
        if len(ids) < 5:
            continue
        h_int = units(h)

        def key(j, h_int=h_int):
            return sum(u * v for u, v in zip(units(w[j]), h_int, strict=True)), -int(j)

        anchor = key(ids[0])
        scores = [key(j) for j in ids[1:5]]
        marked = [i for i, s in enumerate(scores) if s > anchor]
        records.append(
            {
                "state": i,
                "anchor": int(ids[0]),
                "challengers": ids[1:5].tolist(),
                "marked": marked,
                "winner": int(winner),
            }
        )
    save(
        "challenges", {"states": len(x), "challenger_counts": counts, "cases": records}
    )
    print("Eligible screens", len(records), "of", len(x))


if __name__ == "__main__":
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    if sys.argv[1] in ("heads", "heads-repeat"):
        run(sys.argv[1] == "heads-repeat")
    elif sys.argv[1] == "challenges":
        challenges()
    else:
        memory(sys.argv[1])
