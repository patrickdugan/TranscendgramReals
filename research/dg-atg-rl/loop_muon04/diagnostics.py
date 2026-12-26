"""Secondary summaries from the CSV. Does not modify the locked decision."""
import csv
import json
from pathlib import Path
import statistics

import numpy as np


def describe(folder):
    with (folder/"endpoints.csv").open(encoding="utf-8", newline="") as f:
        table = list(csv.DictReader(f))
    summary = json.loads((folder/"summary.json").read_text())
    lock = json.loads((folder/"freeze.json").read_text())
    idx = {(int(r["root"]), r["regime"], r["arm"]): r for r in table}
    roots, panels, arms = lock["test"], lock["panels"], list(lock["configs"])
    if len(idx) != len(table) or len(idx) != len(roots)*len(panels)*len(arms):
        raise ValueError("Incomplete CSV")
    grouped = {}
    for arm in arms:
        group = [idx[s, p, arm] for s in roots for p in panels]
        if not all(0 < int(r["cycles"]) <= lock["cap"] < int(r["cycles"])+int(r["discarded_cycles"])
                   for r in group):
            raise ValueError("Invalid crossing")
        grouped[arm] = np.array([statistics.fmean(float(idx[s, p, arm]["final_loss"]) for p in panels)
                                 for s in roots])
        if abs(statistics.fmean(grouped[arm]) - summary["means"]["final"][arm]) > 1e-12:
            raise ValueError("CSV mean mismatch")
    # One million root resamples as a sensitivity check on the primary direction.
    names = ["muon", "ns5", "tied"]
    delta = np.column_stack([grouped["two"] - grouped[a] for a in names])
    for a, col in zip(names, delta.T):
        if abs(col.mean()-summary["final"][a]["delta"]) > 1e-12:
            raise ValueError("CSV paired mean mismatch")
    rng = np.random.default_rng(940413)
    samples = np.concatenate([delta[rng.integers(0, len(roots), (10000, len(roots)))].mean(1)
                              for _ in range(100)])
    online_gap = statistics.fmean(grouped["constant03"]-grouped["tied"])
    scaled = {a: float(statistics.fmean(grouped["constant03"]-grouped[a])/online_gap)
              for a in ["two", "muon", "ns5"]} if online_gap > 0 else None
    score = {a: sum(float(idx[r, p, a]["final_loss"]) <
                    min(float(idx[r, p, b]["final_loss"]) for b in arms if b != a)
                    for r in roots for p in panels) for a in arms}
    return dict(upper_1m=dict(zip(names, np.quantile(samples, 1-.05/3, axis=0).tolist())),
                strict_best_cells=score, gap_closed=scaled,
                schedule_minus_online_by_seed=[float(x) for x in grouped["two"]-grouped["tied"]])


if __name__ == "__main__":
    print(json.dumps(describe(Path("receipts")), indent=2))
