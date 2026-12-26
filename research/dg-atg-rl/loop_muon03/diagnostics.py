"""Descriptive robustness checks after the frozen decision. No retraining or selection."""
import json
from pathlib import Path

import audit
import trajectories as tr
import numpy as np


def describe(folder):
    rows = audit.check(folder)
    groups = [[rows[r, p, m] for m in tr.ARMS] for r in tr.TEST for p in tr.PANELS]
    final = np.array([[r["loss"] for r in group] for group in groups])
    means = final.reshape(len(tr.TEST), len(tr.PANELS), len(tr.ARMS)).mean(axis=1)
    deltas = means[:, :1]-means[:, 1:]
    rng = np.random.default_rng(tr.BOOT_SEED)
    draws = np.concatenate([deltas[rng.integers(0, len(means), size=(10000, len(means)))].mean(axis=1)
                            for _ in range(100)])
    online = [r for r in rows.values() if r["name"] == "tied"]
    medians = {}
    for label in ("first", "half", "last"):
        coefficients = []
        for row in online:
            j = {"first": 0, "half": row["indices"][str(tr.CHECKS[1])]-1, "last": -1}[label]
            coefficients.append(row["coefs"][j])
        medians[label] = np.median(coefficients, axis=0).tolist()
    return dict(online_strict_cell_wins=int((final[:, -1] < final[:, :-1].min(axis=1)).sum()),
                online_median_coefficients=medians,
                upper_1m=dict(zip(tr.ARMS[1:], np.quantile(draws, 1-.05/3, axis=0).tolist())))


if __name__ == "__main__":
    print(json.dumps(describe(Path("receipts")), indent=2))
