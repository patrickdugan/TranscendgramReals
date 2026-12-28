"""Descriptive checks only. Re-read the endpoint CSV separately from the primary audit."""
import csv
import json
from pathlib import Path
import statistics

import numpy as np


def describe(folder):
    with (folder/"endpoints.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    data = {(int(r["root"]), r["regime"], r["arm"]): r for r in rows}
    assert len(data) == len(rows) == 288
    panels = ("alternating", "turn", "shear")
    roots = range(154000, 154024)
    stats = json.loads((folder/"summary.json").read_text())
    checks = {}
    for col, key, arms in [("loss_32", "matched_loss", ("independent", "sham")),
                           ("loss_cpu", "loss", ("independent", "sham", "ns5"))]:
        for arm in arms:
            label = key+"_"+arm
            deltas = []
            for root in roots:
                changes = []
                for panel in panels:
                    a, b = (float(data[root, panel, m][col]) for m in ("aligned", arm))
                    changes.append(1-a/b)
                deltas.append(statistics.fmean(changes))
            result = stats["comparisons"][label]
            assert abs(statistics.fmean(deltas)-result["mean"]) < 1e-13
            assert sum(x>0 for x in deltas) == result["root_wins"]
            # Simultaneous upper limits are descriptive, outside the superiority gate.
            rng = np.random.default_rng(291505)
            x = np.array(deltas)
            samples = np.concatenate([x[rng.integers(0, 24, (10000, 24))].mean(axis=1)
                                      for _ in range(50)])
            checks[label] = dict(zip(["lower_99", "upper_99"], np.quantile(samples, [.01, .99]).tolist()))
    raw = [json.loads(v) for v in (folder/"test.jsonl").read_text().splitlines()]
    ratios = {}
    for panel in panels:
        subset = [v for v in raw if v["panel"] == panel and v["arm"] == "aligned"]
        k = np.array([v["traces"][0][2:] for v in subset]).reshape(-1, 3, 3)
        # Project each symmetric Gram on the [1,1] ordinary polar ray.
        curvature = k @ [1., 2., 1.]
        ratios[panel] = dict(aligned_over_independent=float(np.median(curvature[:, 0]/curvature[:, 1])),
                             sham_over_independent=float(np.median(curvature[:, 2]/curvature[:, 1])))
    return dict(bootstrap_sensitivity=checks, median_initial_polar_curvature=ratios)


if __name__ == "__main__":
    print(json.dumps(describe(Path("receipts")), indent=2))
