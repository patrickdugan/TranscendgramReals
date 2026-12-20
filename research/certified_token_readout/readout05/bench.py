"""Frozen paired generation. Standalone stock runs and matched packed arms."""

import hashlib
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from model import get

from decoder import Decoder, stock

T = Path(os.environ["T"])
CASES = Path(__file__).with_name("cases.json")
ARMS = ("transfer", "suffix", "lookup", "longest", "serial")
WARM = "Make a list of the train stations in a short note for a visitor. Elm, West Gate, Brook, North Street."


def schedule(group):
    rng = np.random.default_rng(50191 if group == "stock" else 50192)
    arms = ("stock", "hf_lookup") if group == "stock" else ARMS
    orders = [rng.permutation(arms).tolist() for _ in range(20)]
    for r in range(1 if group == "stock" else 2):
        for i in rng.permutation(20).tolist():
            for arm in orders[i] if r == 0 else orders[i][::-1]:
                yield (r, i, arm)


@torch.inference_mode()
def run(group):
    if group not in ("stock", "paired"):
        raise ValueError("trial")
    m, tok = get()
    cases = json.loads(CASES.read_bytes())
    start = time.perf_counter()
    d = None if group == "stock" else Decoder(m, tok)
    setup = time.perf_counter() - start
    if d is not None and d.reason:
        raise RuntimeError(d.reason)
    print("setup", setup, flush=True)

    def call(arm, p):
        if d is None:
            return stock(
                m, tok, p["user"], p["limit"], arm == "hf_lookup", audit=arm == "stock"
            )
        return d.generate(p["user"], p["limit"], policy=arm, audit=True)

    for arm in ("stock", "hf_lookup") if d is None else ARMS:
        call(arm, {"user": WARM, "limit": 3})
    env = {
        "cpu": next(
            s.split(":")[1].strip()
            for s in Path("/proc/cpuinfo").read_text().splitlines()
            if s.startswith("model name")
        ),
        "affinity": sorted(os.sched_getaffinity(0)),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "numpy": np.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "setup_seconds": setup,
        "cases_sha256": hashlib.sha256(CASES.read_bytes()).hexdigest(),
        "kernel_sha256": hashlib.sha256(
            Path(__file__).with_name("packed.so").read_bytes()
        ).hexdigest(),
    }
    (T / (group + ".env.json")).write_text(json.dumps(env, indent=2) + "\n")
    with (T / (group + ".jsonl")).open("x") as f:
        for rr, i, arm in schedule(group):
            p = cases[i]
            result = call(arm, p)
            row = {
                "round": rr,
                "case": i,
                "arm": arm,
                "ids": result.ids,
                "bf16_logits_sha256": result.digest,
                "rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                **result.counts,
            }
            print(json.dumps(row, separators=(",", ":")), file=f, flush=True)
            print(
                rr,
                i,
                arm,
                round(row["wall_ns"] / 1e9, 2),
                len(result.ids),
                row.get("calls"),
                row.get("transfer_accepted"),
                flush=True,
            )


if __name__ == "__main__":
    run(sys.argv[1])
