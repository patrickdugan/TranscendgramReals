"""Verify the lock, CPU accounting, all held-out contrasts and optional seed replay."""
import argparse
import csv
import io
import json
from pathlib import Path

import trajectories as tr
import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def index_rows(rows, roots, names):
    expected = {(root, panel, name) for root in roots for panel in tr.PANELS for name in names}
    index = {(r["root"], r["panel"], r["name"]): r for r in rows}
    require(len(rows) == len(index) and index.keys() == expected, "Incomplete or duplicated trajectories")
    for r in rows:
        require(0 < r["used"] <= tr.BUDGET < r["used"] + r["overflow"], "Invalid CPU boundary")
        require(min(r["wall_ns"], r["overflow_ns"], r["steps"]) > 0, "Invalid trajectory length")
        require(np.isfinite(r["loss"]), "Nonfinite endpoint")
    return index


def check_step_log(row, cfg, common):
    count, ticks, times = row["steps"], row["cycles"], row["times"]
    require(len(ticks) == len(times) == count+1 and min(ticks+times) > 0, "Missing step or overrun")
    require(sum(ticks[:count]) == row["used"] and ticks[-1] == row["overflow"], "Cycle sum")
    require(sum(times[:count]) == row["wall_ns"] and times[-1] == row["overflow_ns"], "Time sum")
    expected = {"initial": 0, "final": count, "equal_steps": common}
    for cut in tr.CHECKS:
        expected[str(cut)] = sum(value <= cut for value in np.cumsum(ticks))
    require(row["indices"] == expected and row["losses"].keys() == expected.keys(), "Wrong cut")
    snapshots = {count: row["loss"]}
    for label, i in expected.items():
        loss = row["losses"][label]
        require(np.isfinite(loss) and snapshots.setdefault(i, loss) == loss, "Snapshot mismatch")
    a = np.array(row["coefs"])
    require(len(a) == count and np.isfinite(a).all(), "Bad rate trace")
    if cfg["arm"] == "tied":
        require(a.shape == (count, 2) and a.min() >= 0 and a.max() <= tr.base.CAP, "Online cap")
    else:
        rates = np.asarray(cfg["rates"])
        require(a.shape == (count,)+rates.shape and np.all(a == rates), "Rate drift")


def dev_audit(folder, lock):
    first = tr.read_rows(folder/"coarse.jsonl")
    second = tr.read_rows(folder/"refine.jsonl")
    index_rows(first, tr.DEV, tr.grid())
    index_rows(second, tr.DEV, tr.grid(tr.pick(tr.grid(), first)[0]))
    require(len(lock["grid"]) == 48, "Invalid search")
    require(not set(tr.DEV) & set(tr.TEST), "Overlapping roots")
    for arm, winner in lock["picked"].items():
        keys = [k for k, v in lock["grid"].items() if v["arm"] == arm]
        require(len(keys) == 16, "Unequal candidate count")
        scores = {k: sum(r["loss"] for r in first+second if r["name"] == k) /
                  (len(tr.DEV)*len(tr.PANELS)) for k in keys}
        require(abs(scores[winner] - min(scores.values())) < 1e-14, "Not the development winner")
    return first+second


def check(folder):
    lock = tr.verify_freeze(folder)
    dev_audit(folder, lock)
    host = json.loads((folder/"test_host.json").read_text())
    require(host["freeze"] == tr.digest(folder/"freeze.json"), "Wrong test lock")
    require(host["blas"] and all(lib["num_threads"] == 1 for lib in host["blas"]), "Thread count")
    rows = index_rows(tr.read_rows(folder/"test.jsonl"), tr.TEST, tr.ARMS)
    for root in tr.TEST:
        for p in tr.PANELS:
            group = [rows[root, p, m] for m in tr.ARMS]
            common = min(r["steps"] for r in group)
            require(len({r["losses"]["initial"] for r in group}) == 1, "Initial state mismatch")
            for r in group:
                check_step_log(r, lock["configs"][r["name"]], common)
    return rows


def compute_gate(used):
    return bool(min(used) >= .97*tr.BUDGET and max(used)-min(used) <= .02*tr.BUDGET)


def compare(losses, seed=tr.BOOT_SEED):
    """Input order is root, regime, arm. Average within root before resampling."""
    per_root = losses.mean(axis=1)
    deltas = per_root[:, :1] - per_root[:, 1:]
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(deltas), size=(tr.DRAWS, len(deltas)))
    samples = deltas[draws].mean(axis=1)
    out = {}
    for i, arm in enumerate(tr.ARMS[1:]):
        lo, hi, upper = np.quantile(samples[:, i], [.025, .975, 1-.05/3])
        out[arm] = dict(delta=float(deltas[:, i].mean()), marginal95=[float(lo), float(hi)],
                        upper=float(upper), wins=int(np.sum(deltas[:, i] < 0)),
                        ties=int(np.sum(deltas[:, i] == 0)), passes=bool(upper < 0))
    return out


def summarize(rows):
    def array(get):
        return np.array([[[get(rows[r, p, m]) for m in tr.ARMS]
                          for p in tr.PANELS] for r in tr.TEST])

    def means(values):
        return {m: float(v) for m, v in zip(tr.ARMS, values.reshape(-1, len(tr.ARMS)).mean(0))}

    cuts = {key: array(lambda row: row["losses"][key])
            for key in ["initial", *map(str, tr.CHECKS), "equal_steps", "final"]}
    final = cuts["final"]
    contrasts = compare(final)
    by_regime = {p: dict(loss=means(final[:, j, :]), contrasts=compare(final[:, j:j+1, :]))
                 for j, p in enumerate(tr.PANELS)}
    stats = {}
    for arm in tr.ARMS:
        group = [r for r in rows.values() if r["name"] == arm]
        used = np.array([r["used"] for r in group])
        steps = np.array([r["steps"] for r in group])
        stats[arm] = dict(mean_steps=float(steps.mean()), min_steps=int(steps.min()),
                          max_steps=int(steps.max()), mean_cycles=float(used.mean()),
                          mean_fraction=float(used.mean()/tr.BUDGET),
                          min_fraction=float(used.min()/tr.BUDGET),
                          mean_wall_ms=float(np.mean([r["wall_ns"] for r in group])/1e6),
                          discarded_mean_cycles=float(np.mean([r["overflow"] for r in group])),
                          discarded_mean_ms=float(np.mean([r["overflow_ns"] for r in group])/1e6))
    passed = compute_gate([v["mean_cycles"] for v in stats.values()])
    verdict = ("compute-inconclusive" if not passed else
               "pass" if all(v["passes"] for v in contrasts.values()) else "fail")
    return dict(trajectories=len(rows), roots=len(tr.TEST), verdict=verdict, compute_pass=passed,
                accounting=stats, mean_losses={k: means(v) for k, v in cuts.items()},
                primary=contrasts, regimes=by_regime,
                common_steps=float(array(lambda r: r["indices"]["equal_steps"]).mean()),
                equal_step_contrasts=compare(cuts["equal_steps"]))


def endpoints(rows):
    """Keep paired endpoints and the complete cost ledger readable without JSON tools."""
    dest = io.StringIO()
    writer = csv.writer(dest, lineterminator="\n")
    writer.writerow(["root", "regime", "arm", "steps", "used_cycles", "wall_ms",
                     "discarded_cycles", "discarded_ms", "common_steps", "loss_at_common_steps",
                     "initial_loss", "loss_25pct", "loss_50pct", "final_loss"])
    for root in tr.TEST:
        for panel in tr.PANELS:
            for arm in tr.ARMS:
                r = rows[root, panel, arm]
                losses = r["losses"]
                writer.writerow([root, panel, arm, r["steps"], r["used"], r["wall_ns"]/1e6,
                                 r["overflow"], r["overflow_ns"]/1e6, r["indices"]["equal_steps"],
                                 losses["equal_steps"], losses["initial"],
                                 *[losses[str(cut)] for cut in tr.CHECKS]])
    return dest.getvalue()


def replay(folder, rows):
    """Regenerate independent paths up to their recorded cuts. No timing decisions."""
    cfg = tr.verify_freeze(folder)["configs"]
    for root in tr.TEST:
        for panel in tr.PANELS:
            w, teacher, rd = tr.base.model(root, panel)
            group = {m: rows[root, panel, m] for m in tr.ARMS}
            states = {m: tr.init(w, cfg[m], root) for m in tr.ARMS}
            xy = tr.validation(root, teacher, rd, True)
            for t in range(max(r["steps"] for r in group.values()) + 1):
                batch = tr.base.data(root, t, teacher, rd)
                for m, row in group.items():
                    state = states[m]
                    if t > row["steps"]:
                        continue
                    for label, index in row["indices"].items():
                        if index == t:
                            value = tr.evaluate(state["w"], xy, rd)
                            require(abs(value-row["losses"][label]) < 1e-10, (root, panel, m, label))
                    if t < row["steps"]:
                        args = (*batch, state["w"], rd, state["m"])
                        state["w"], state["m"], a, _ = tr.base.proposal(
                            m, args, state["rates"], state["rng"])
                        np.testing.assert_allclose(a, row["coefs"][t], rtol=1e-8, atol=1e-10)
        print("Replayed", root, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    data = check(args.directory)
    result = summarize(data)
    path = args.directory/"summary.json"
    csv_path = args.directory/"endpoints.csv"
    if args.check:
        require(json.loads(path.read_text()) == result, "Summary mismatch")
        require(csv_path.read_text(encoding="utf-8") == endpoints(data), "CSV mismatch")
    else:
        tr.write_json(path, result)
        with csv_path.open("x", encoding="utf-8", newline="") as f:
            f.write(endpoints(data))
    print(json.dumps(result, indent=2), flush=True)
    if args.replay:
        replay(args.directory, data)
