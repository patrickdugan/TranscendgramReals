"""Isolated wall-clock timings on identical generated states, no oracle in timer."""

import csv
import gzip
from time import perf_counter_ns as now

import numpy as np
import torch

from audit import records
from engine import Heads
from model import OUT, get, save


@torch.inference_mode()
def run():
    m, _ = get()
    h = Heads(m)
    cases = records()
    x = torch.from_numpy(np.concatenate([a for _, _, a in cases])).bfloat16()
    ids = [j for _, seq, _ in cases for j in seq]
    arms = ("previous", "tiles", "dense")
    rng = np.random.default_rng(40521)
    rows = []
    for r in range(3):
        order = rng.permutation(len(x))
        for arm in rng.permutation(arms):
            for j in order[:8]:
                h.rank(x[j], arm)
            for j in order:
                t = now()
                winner, cnt = h.rank(x[j], arm)
                ns = now() - t
                assert arm == "dense" or winner == ids[j]
                rows.append((r, arm, int(j), ns, winner, ids[j], *cnt))
        print("finished head round", r, flush=True)
    with gzip.open(OUT / "heads.csv.gz", "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["round", "arm", "state", "ns", "id", "truth", "coarse", "full", "exact"]
        )
        w.writerows(rows)
    summary = {}
    for arm in arms:
        data = [row for row in rows if row[1] == arm]
        t = np.array([r[3] for r in data]) / 1e6
        summary[arm] = {
            "median_ms": float(np.median(t)),
            "p95_ms": float(np.quantile(t, 0.95)),
            "mean_ms": float(t.mean()),
            "round_medians_ms": np.median(t.reshape(3, -1), axis=1).tolist(),
            "mean_coarse": float(np.mean([r[6] for r in data])),
            "mean_full": float(np.mean([r[7] for r in data])),
            "oracle_errors": sum(r[4] != r[5] for r in data) // 3,
            "fallbacks": sum(r[8] for r in data) // 3,
        }
    print(summary)
    save("heads", summary)


if __name__ == "__main__":
    run()
