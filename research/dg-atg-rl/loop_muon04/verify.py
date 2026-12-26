"""Check the logged budget, rate selector, test pairing and held-out decision."""
import argparse
import csv
import io
import json
from pathlib import Path

import schedule as s
from schedule import tr
import audit as previous
from audit import require
import numpy as np

PRIMARY = ("tied", "muon", "ns5")


def check_row(row, config, common):
    ticks, times, n = row["cycles"], row["times"], row["steps"]
    require(len(ticks) == len(times) == n+1 and min(ticks+times) > 0, "Missing attempt")
    require(sum(ticks[:-1]) == row["used"] and ticks[-1] == row["overflow"], "Cycle sum")
    require(sum(times[:-1]) == row["wall_ns"] and times[-1] == row["overflow_ns"], "Wall sum")
    ends = np.cumsum(ticks)
    cuts = {str(cut): int((ends <= cut).sum()) for cut in tr.CHECKS}
    cuts.update(initial=0, equal_steps=common, final=n)
    require(cuts == row["indices"] and row["losses"].keys() == cuts.keys(), "Bad checkpoint")
    seen = {n: row["loss"]}
    for k, i in cuts.items():
        loss = row["losses"][k]
        require(np.isfinite(loss) and seen.setdefault(i, loss) == loss, "Inconsistent losses")
    a = np.array(row["coefs"])
    dim = () if config["family"] in ("muon", "ns5") else (2,)
    require(a.shape == (n,)+dim and np.all((0 <= a) & (a <= .25+1e-14)), "Rate range")
    if config["family"] == "tied":
        return
    if config["family"] == "constant03":
        require(np.all(a == config["rates"]), "Constant pair drift")
        return
    # Independent geometric interpolation from each step's recorded starting cycles.
    u = np.r_[0, ends[:n-1]]/tr.BUDGET
    k = np.searchsorted(s.KNOTS, u, side="right")-1
    knots = np.array(s.KNOTS)
    alpha = ((u-knots[k])/(knots[k+1]-knots[k]))[:, None]
    table = np.array(config["table"])
    expected = table[k]**(1-alpha)*table[k+1]**alpha
    np.testing.assert_allclose(a.reshape(n, -1), expected, rtol=1e-12, atol=1e-15)


def check(folder):
    lock = s.verify_lock(folder)
    host = s.read_json(folder/"test_host.json")
    require(host["freeze"] == tr.digest(folder/"freeze.json"), "Different test lock")
    require(host["blas"] and all(v["num_threads"] == 1 for v in host["blas"]), "Thread count")
    require(len(set(s.FIT+s.DEV+s.TEST)) == 32, "Split contamination")
    rows = previous.index_rows(tr.read_rows(folder/"test.jsonl"), s.TEST, s.ARMS)
    for root in s.TEST:
        for panel in tr.PANELS:
            group = [rows[root, panel, arm] for arm in s.ARMS]
            require(len({r["losses"]["initial"] for r in group}) == 1, "Unpaired initial loss")
            common = min(r["steps"] for r in group)
            for r in group:
                check_row(r, lock["configs"][r["name"]], common)
    return rows


def compare(loss):
    """Root × regime × arm. Only the three primary contrasts enter the gate."""
    deltas = (loss[:, :, :1]-loss[:, :, 1:]).mean(1)
    rng = np.random.default_rng(s.BOOT_SEED)
    samples = deltas[rng.integers(0, len(deltas), (s.DRAWS, len(deltas)))].mean(1)
    result = {}
    for j, arm in enumerate(s.ARMS[1:]):
        lo, hi, upper = np.quantile(samples[:, j], [.025, .975, 1-.05/len(PRIMARY)])
        result[arm] = dict(delta=float(deltas[:, j].mean()), marginal95=[float(lo), float(hi)],
                           root_wins=int((deltas[:, j] < 0).sum()),
                           cell_wins=int((loss[:, :, 0] < loss[:, :, j+1]).sum()))
        if arm in PRIMARY:
            result[arm].update(upper=float(upper), passes=bool(upper < 0))
    return result


def summary(rows):
    def array(get):
        return np.array([[[get(rows[r, p, a]) for a in s.ARMS]
                          for p in tr.PANELS] for r in s.TEST])

    def means(v):
        return dict(zip(s.ARMS, v.reshape(-1, len(s.ARMS)).mean(0).tolist()))

    cuts = {k: array(lambda x: x["losses"][k]) for k in
            ("initial", str(tr.CHECKS[0]), str(tr.CHECKS[1]), "final", "equal_steps")}
    final = cuts["final"]
    stats = compare(final)
    by_panel = {p: dict(loss=means(final[:, j, :]), comparisons=compare(final[:, j:j+1, :]))
                for j, p in enumerate(tr.PANELS)}
    cost = {}
    for arm in s.ARMS:
        group = [r for r in rows.values() if r["name"] == arm]
        steps = [r["steps"] for r in group]
        mean = lambda k: float(np.mean([r[k] for r in group]))
        cost[arm] = dict(cycles=mean("used"), fraction=mean("used")/tr.BUDGET,
                         wall_ms=mean("wall_ns")/1e6, discarded_cycles=mean("overflow"),
                         discarded_ms=mean("overflow_ns")/1e6, mean_steps=mean("steps"),
                         min_steps=min(steps), max_steps=max(steps))
    valid = previous.compute_gate([c["cycles"] for c in cost.values()])
    verdict = ("compute-inconclusive" if not valid else
               "pass" if all(stats[m]["passes"] for m in PRIMARY) else "fail")
    return dict(trajectories=len(rows), roots=len(s.TEST), compute_pass=valid, verdict=verdict,
                costs=cost, means={k: means(v) for k, v in cuts.items()}, final=stats,
                mean_common_steps=float(array(lambda r: r["indices"]["equal_steps"]).mean()),
                equal_steps=compare(cuts["equal_steps"]), regimes=by_panel)


def csv_text(rows):
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["root", "regime", "arm", "steps", "cycles", "wall_ms", "discarded_cycles",
                     "discarded_ms", "common_steps", "common_loss", "initial_loss", "quarter_loss",
                     "half_loss", "final_loss"])
    for root in s.TEST:
        for p in tr.PANELS:
            for arm in s.ARMS:
                r = rows[root, p, arm]
                loss = r["losses"]
                writer.writerow([root, p, arm, r["steps"], r["used"], r["wall_ns"]/1e6,
                                 r["overflow"], r["overflow_ns"]/1e6, r["indices"]["equal_steps"],
                                 loss["equal_steps"], loss["initial"], *[loss[str(b)] for b in tr.CHECKS]])
    return buf.getvalue()


def replay(folder, rows):
    """Rebuild every scored path with the saved clock, without retiming it."""
    configs = s.verify_lock(folder)["configs"]
    for root in s.TEST:
        for p in tr.PANELS:
            group = {a: rows[root, p, a] for a in s.ARMS}
            w, teacher, rd = tr.base.model(root, p)
            states = {a: s.initialize(w, root, cfg) for a, cfg in configs.items()}
            for t in range(max(r["steps"] for r in group.values())):
                batch = tr.base.data(root, t, teacher, rd)
                for arm, row in group.items():
                    if t < row["steps"]:
                        clock = iter((0, row["cycles"][t])).__next__
                        s.advance(states[arm], batch, rd, clock)
            xy = tr.validation(root, teacher, rd, True)
            for arm, row in group.items():
                state = states[arm]
                np.testing.assert_allclose(state["coefs"], row["coefs"], rtol=1e-8, atol=1e-10)
                losses = {i: tr.evaluate(state["weights"][i], xy, rd) for i in set(row["indices"].values())}
                for k, i in row["indices"].items():
                    require(abs(losses[i] - row["losses"][k]) < 1e-10, (root, p, arm, k))
        print("Replayed", root, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    data = check(args.folder)
    result = summary(data)
    csv_file = args.folder/"endpoints.csv"
    out = args.folder/"summary.json"
    if args.check:
        require(s.read_json(out) == result, "Summary differs")
        require(csv_file.read_text(encoding="utf-8") == csv_text(data), "CSV differs")
    else:
        tr.write_json(out, result)
        with csv_file.open("x", encoding="utf-8", newline="") as f:
            f.write(csv_text(data))
    print(json.dumps({k: v for k, v in result.items() if k != "regimes"}, indent=2), flush=True)
    if args.replay:
        replay(args.folder, data)
