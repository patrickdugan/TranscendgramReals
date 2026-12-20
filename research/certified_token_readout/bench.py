"""Dev-only selection and fresh single-token timings. See README for reproduction."""

import csv
import gzip
import hashlib
import json
import os
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np

from kernel import COUNTERS, Head, R, T, data
from reference import exact


def save(name, result):
    (R / f"{name}.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


def dev():
    results = {}
    for name in ("tiny", "story"):
        a = data(name, "dev")
        w = a["w"]
        ref = exact(w, a["x"], a.get("q"), a["ab"])
        candidates = []
        for mode in ("ball", "ordered"):
            if (
                mode == "ordered"
                and name == "story"
                and min(c["mean"]["coarse"] for c in candidates) < 0.95 * len(w)
            ):
                raise RuntimeError("token-order bound already effective")
            for block in (8, 32, 128):
                head = Head(w, mode, block, borrow=True, log_prior=name == "tiny")
                order = np.arange(len(ref))
                head.measure(a, order[:32])
                out, ns = head.measure(a, order)
                assert np.array_equal(out[:, 0], ref)
                rec = {
                    "mode": mode,
                    "block": block,
                    "states": len(ref),
                    "p50_ns": float(np.median(ns)),
                    "mean": dict(zip(COUNTERS, out[:, 1:].mean(0).tolist())),
                    "oracle_errors": 0,
                }
                rec["bytes"] = traffic(w, mode, rec["mean"], "q" in a)["total"]
                print(
                    name, mode, block, rec["mean"]["coarse"], rec["bytes"], flush=True
                )
                candidates.append(rec)
        # Lowest mean rows first. Break ties by smaller summary, then
        # original order. Latency and held-out results never enter selection.
        best = min(
            candidates, key=lambda r: (r["mean"]["coarse"], -r["block"], r["mode"])
        )
        cheap = min(candidates, key=lambda r: r["bytes"])
        results[name] = {
            "trials": candidates,
            "choice": {"mode": best["mode"], "block": best["block"]},
            "traffic_choice": {"mode": cheap["mode"], "block": cheap["block"]},
        }
    save("dev", results)


def plans(name):
    dev = json.loads((R / "dev.json").read_text())[name]
    pick = dev["choice"]
    traffic = dev["traffic_choice"]
    return {
        "dense": ("dense", 1),
        "bounded": ("bounded", 1),
        "adaptive": ("adaptive", 1),
        "token_order": ("ball", pick["block"]),
        "min_rows": (pick["mode"], pick["block"]),
        "min_bytes": (traffic["mode"], traffic["block"]),
    }


def ram():
    fields = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.split(":")[0] in ("VmRSS", "VmHWM"):
            key, val, _ = line.split()
            fields[key[:-1] + "_KiB"] = int(val)
    return fields


def footprint(name, arm):
    a = data(name, "test")
    mode, block = plans(name)[arm]
    before = ram()
    h = Head(a["w"], mode, block, borrow=True, log_prior=name == "tiny")
    h.measure(a, np.arange(len(a["x"])))
    v, d = a["w"].shape
    compressed = mode in ("adaptive", "ball", "ordered")
    groups = (v + block - 1) // block if mode in ("ball", "ordered") else 0
    payload = {
        "weights": 4 * v * d,
        "packed": (d + 16) * v * int(compressed),
        "map": 4 * v * int(mode == "ordered"),
        "summaries": groups * (4 * d + 8),
        "scratch": 16 * v * int(compressed),
    }
    print(
        json.dumps(
            {
                "before": before,
                "after": ram(),
                "setup_ns": h.setup_ns,
                "payload_bytes": payload,
            }
        )
    )


def traffic(w, mode, m, prior):
    v, d = w.shape
    # Count the validation pass and lookups
    # for all score evaluations. Each active ID is loaded once when ordered.
    dots = m["full"] + m["exact_rows"]
    rows = m["coarse"] * (d + 16) + dots * d * 4
    summary = m["groups"] * (4 * d + 8)
    mapping = m["coarse"] * 4 * int(mode == "ordered")
    priors = 4 * (v + m["coarse"] + dots) if prior else 0
    return {
        "rows": rows,
        "summaries": summary,
        "mapping": mapping,
        "priors": priors,
        "total": rows + summary + mapping + priors,
    }


def benchmark(name):
    a = data(name, "test")
    v, d = a["w"].shape
    plan = plans(name)
    n = len(a["x"])
    ref = exact(a["w"], a["x"], a.get("q"), a["ab"])
    methods = {}
    # Fresh interpreter for one method at a time. No oracle matrix or
    # competing head copies contribute to these RSS measurements.
    for arm, (mode, block) in plan.items():
        memory = json.loads(
            subprocess.check_output([sys.executable, __file__, "memory", name, arm])
        )
        methods[arm] = {
            "mode": mode,
            "block": block if mode in ("ball", "ordered") else None,
            "memory": memory,
        }
    heads = {
        k: Head(a["w"], *args, borrow=True, log_prior=name == "tiny")
        for k, args in plan.items()
    }
    rng = np.random.default_rng(61302)
    results = {k: [] for k in heads}
    ids = np.arange(n)
    records = []
    for r in range(7):
        order = rng.permutation(ids)
        warm = order[:64]
        for arm in rng.permutation(list(heads)):
            head = heads[arm]
            head.measure(a, warm)
            out, ns = head.measure(a, order)
            results[arm].append((out[np.argsort(order)], ns))
            for i, j in enumerate(order):
                records.append(
                    (r, arm, i, j, a["book"][j], a["pos"][j], ns[i], ref[j], *out[i])
                )
    with gzip.open(R / f"{name}.csv.gz", "wt", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(
            [
                "round",
                "arm",
                "sequence",
                "state",
                "book",
                "position",
                "ns",
                "oracle",
                "winner",
                *COUNTERS,
            ]
        )
        wr.writerows(records)
    for arm, rows in results.items():
        out = rows[0][0]
        assert all(np.array_equal(z, out) for z, _ in rows)
        ns = np.stack([z for _, z in rows])
        wrong = int((out[:, 0] != ref).sum())
        if wrong and arm != "dense":
            raise ValueError("certified ID error")
        mode = plan[arm][0]
        mean = dict(zip(COUNTERS, out[:, 1:].mean(0).tolist()))
        touched = (
            np.where(out[:, 4], v, out[:, 2])
            if mode in ("ball", "ordered", "adaptive")
            else np.full(n, v)
        )
        methods[arm].update(
            oracle_errors=wrong,
            fp32_differences=int((out[:, 0] != results["dense"][0][0][:, 0]).sum()),
            mean=mean,
            touched=float(touched.mean()),
            skip_fraction=float(1 - touched.mean() / v),
            fallback_calls=int(out[:, 4].sum()),
            logical_bytes=traffic(a["w"], mode, mean, "q" in a),
            p50_ns=float(np.median(ns)),
            p95_ns=float(np.quantile(ns, 0.95)),
            round_p50_ns=np.median(ns, axis=1).tolist(),
        )
        print(
            name,
            arm,
            "ns",
            np.quantile(ns, [0.5, 0.95]),
            "rows",
            touched.mean(),
            "oracle errors",
            wrong,
            flush=True,
        )
    return {"states": n, "rounds": 7, "warm": 64, "shape": [v, d], "arms": methods}


def environment():
    return {
        "cpu": next(
            line.split(":")[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
        "affinity": sorted(os.sched_getaffinity(0)),
        "threads": 1,
        "platform": platform.platform(),
        "python": sys.version,
        "compiler": subprocess.check_output(
            ["g++", "--version"], text=True
        ).splitlines()[0],
        "numpy": np.__version__,
        "flags": next(
            x for x in Path("run.sh").read_text().splitlines() if x.startswith("flags=")
        ),
        "libraries": {
            k: version(k)
            for k in ("torch", "regex", "einops", "jaxtyping", "wadler-lindig")
        },
        "readout_sha256": hashlib.sha256((T / "readout.so").read_bytes()).hexdigest(),
    }


if __name__ == "__main__":
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    if sys.argv[1] == "dev":
        dev()
    elif sys.argv[1] == "memory":
        footprint(*sys.argv[2:])
    elif sys.argv[1] == "bench":
        save("environment", environment())
        save("heads", {name: benchmark(name) for name in ("tiny", "story")})
