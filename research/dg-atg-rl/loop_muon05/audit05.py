"""ATG-LOOP-MUON-05. Check causal inputs, box KKT, compute, and paired decision."""
import argparse
import csv
import io
import json
from pathlib import Path

import trial as t
import numpy as np

MARGIN = .0001
DRAWS, SEED = 50000, 950513
CONTRASTS = (("matched_loss", "independent"), ("matched_loss", "sham"),
             ("loss", "independent"), ("loss", "sham"), ("loss", "ns5"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unpack(traces):
    raw = np.asarray(traces)
    triples = raw[:, 2:].reshape(-1, 3, 3)
    return raw[:, :2], triples[:, :, [0, 1, 1, 2]].reshape(-1, 3, 2, 2)


def check_row(row, expected):
    arm = row["arm"]
    cycles, times = row["cycles"], row["times"]
    n, m = row["steps"], len(cycles)
    require(row["idx"] == expected, "Wrong tuned parameters")
    require(n > 0 and m == len(times) == len(row["rates"]) and min(times+cycles)>0, "Trace length")
    require(m == (max(n+1, t.STEPS) if arm in t.ADAPT else n+1), "Wrong stopping point")
    require(row["used"] == sum(cycles[:n]) <= t.BUDGET < sum(cycles[:n+1]), "CPU crossing")
    require(row["wall_ns"] == sum(times[:n]), "Wall sum")
    a = np.array(row["rates"])
    require(np.isfinite([row["initial"], row["loss"]]).all(), "Missing endpoint")
    require(np.all((a >= 0) & (a <= .25)), "Rate cap")
    scale, tilt = t.GRID[expected]
    if arm == "ns5":
        require(not row["traces"] and a.shape == (m,), "NS5 trace")
        u = np.r_[0, np.cumsum(cycles[:-1])]/t.BUDGET
        wanted = np.minimum(.25, np.exp(np.interp(u, t.KNOTS, t.NS_LOG))*scale*np.exp2(u*tilt))
        np.testing.assert_allclose(a, wanted, rtol=1e-12)
        return
    require(len(row["traces"]) == m and a.shape == (m, 2), "Missing estimators")
    require(sum(cycles[:t.STEPS]) == row["matched_cycles"] and
            sum(times[:t.STEPS]) == row["matched_ns"], "Matched cost")
    require(np.isfinite(row["matched_loss"]), "Missing fixed-step loss")
    if n == t.STEPS:
        require(row["matched_loss"] == row["loss"], "Same state two losses")
    b, ks = unpack(row["traces"])
    require(np.isfinite(ks).all() and np.linalg.eigvalsh(ks).min() > -1e-10, "Non-PSD Gram")
    # For either paired sum, Cauchy-Schwarz bounds the Gram by R times the diagonal sum.
    for j in (0, 2):
        require(np.linalg.eigvalsh(t.base.VISITS*ks[:, 1]-ks[:, j]).min() > -1e-10, "Visit bound")
    factor = scale*np.exp2(tilt*np.minimum(np.arange(m)/t.STEPS, 1))
    grad = b*factor[:, None] - np.einsum("nij,nj->ni", ks[:, t.ADAPT.index(arm)], a)
    # Supremum of the linearized gain over the feasible box.
    gap = (.25*np.maximum(grad, 0) - a*grad).sum(1)
    require(np.max(gap) < 1e-10, "Failed stationarity for assigned curvature")


def check(folder):
    chosen = t.verify_lock(folder)
    meta = json.loads((folder/"test_host.json").read_text())
    require(meta["freeze"] == t.tr.digest(folder/"freeze.json"), "Different lock")
    require(meta["blas"] and all(lib["num_threads"] == 1 for lib in meta["blas"]), "Thread limit")
    raw = t.tr.read_rows(folder/"test.jsonl")
    rows = {(v["root"], v["panel"], v["arm"]): v for v in raw}
    require(len(rows) == len(raw) == len(t.TEST)*len(t.PANELS)*len(t.ARMS), "Incomplete panel")
    for r in t.TEST:
        for p in t.PANELS:
            group = [rows[r, p, a] for a in t.ARMS]
            require(len({row["initial"] for row in group}) == 1, "Unpaired initialization")
            for row in group:
                check_row(row, chosen[p][row["arm"]])
            # At initialization, identical model, indices, slopes, permutations and all Grams.
            for row in group[1:3]:
                np.testing.assert_array_equal(row["traces"][0], group[0]["traces"][0])
    return rows


def gate(gains):
    """Columns are the five contrasts. Resample roots with all regimes and arms intact."""
    root = gains.mean(axis=1)
    rng = np.random.default_rng(SEED)
    draw = rng.integers(0, len(root), (DRAWS, len(root)))
    bootstrap = root[draw].mean(1)
    stats = {}
    for j, (endpoint, arm) in enumerate(CONTRASTS):
        q, lo, hi = np.quantile(bootstrap[:, j], [.05/len(CONTRASTS), .025, .975])
        panel = gains[:, :, j].mean(0)
        stats[endpoint+"_"+arm] = dict(mean=float(root[:, j].mean()), lower=float(q),
            marginal95=[float(lo), float(hi)], root_wins=int((root[:, j]>0).sum()),
            root_wins_over_margin=int((root[:, j]>MARGIN).sum()),
            regime=dict(zip(t.PANELS, panel.tolist())),
            passed=bool(q > MARGIN and panel.min() > 0))
    return stats


def summarize(rows):
    def matrix(key, arm):
        return np.array([[rows[r, p, arm][key] for p in t.PANELS] for r in t.TEST])

    def mean(key, arm):
        return float(matrix(key, arm).mean())

    stats = {}
    for a in t.ARMS:
        info = dict(loss=mean("loss", a), steps=mean("steps", a), cycles=mean("used", a),
                    utilization=mean("used", a)/t.BUDGET, wall_ms=mean("wall_ns", a)/1e6,
                    by_panel=dict(zip(t.PANELS, matrix("loss", a).mean(0).tolist())))
        if a in t.ADAPT:
            info.update(matched_loss=mean("matched_loss", a), matched_cycles=mean("matched_cycles", a),
                        matched_ms=mean("matched_ns", a)/1e6,
                        matched_panel=dict(zip(t.PANELS, matrix("matched_loss", a).mean(0).tolist())))
        stats[a] = info
    util = [v["utilization"] for v in stats.values()]
    cpu = min(util) >= .97 and max(util)-min(util) <= .02
    gains = np.stack([(matrix(k, a)-matrix(k, "aligned"))/matrix(k, a)
                      for k, a in CONTRASTS], axis=2)
    contrasts = gate(gains)
    passed = all(c["passed"] for c in contrasts.values())
    return dict(verdict="compute-inconclusive" if not cpu else ("pass" if passed else "fail"),
                compute_pass=cpu, margin=MARGIN, roots=len(t.TEST), trajectories=len(rows),
                arms=stats, comparisons=contrasts)


def endpoints(rows):
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(("root", "regime", "arm", "scale", "tilt", "initial", "loss_32",
                     "cycles_32", "ms_32", "loss_cpu", "steps_cpu", "cycles_cpu", "ms_cpu"))
    for r in t.TEST:
        for p in t.PANELS:
            for a in t.ARMS:
                v = rows[r, p, a]
                writer.writerow([r, p, a, *t.GRID[v["idx"]], v["initial"], v.get("matched_loss", ""),
                                 v.get("matched_cycles", ""), v["matched_ns"]/1e6 if a in t.ADAPT else "",
                                 v["loss"], v["steps"], v["used"], v["wall_ns"]/1e6])
    return out.getvalue()


def replay(rows):
    """Use recorded clock increments, regenerate every update and both validation endpoints."""
    for r in t.TEST:
        for p in t.PANELS:
            w, teacher, rd = t.model(r, p)
            group = {a: rows[r, p, a] for a in t.ARMS}
            states = {a: t.init(w, r, a, v["idx"]) for a, v in group.items()}
            for j in range(max(len(v["cycles"]) for v in group.values())):
                batch = t.base.data(r, j, teacher, rd)
                for arm, row in group.items():
                    if j < len(row["cycles"]):
                        t.advance(states[arm], batch, rd, iter((0, row["cycles"][j])).__next__, True)
            xy = t.tr.validation(r, teacher, rd, True)
            for a, state in states.items():
                scored = t.score(state, xy, rd, True)
                for key in ("loss", "initial", "rates", "traces", "matched_loss"):
                    if key in group[a]:
                        np.testing.assert_allclose(scored[key], group[a][key], rtol=1e-9, atol=1e-11)
        print("Replayed", r, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    data = check(args.folder)
    report = summarize(data)
    csv_path = args.folder/"endpoints.csv"
    summary_path = args.folder/"summary.json"
    if args.check:
        require(json.loads(summary_path.read_text()) == report, "Summary mismatch")
        require(csv_path.read_text() == endpoints(data), "CSV mismatch")
    else:
        t.tr.write_json(summary_path, report)
        with csv_path.open("x", encoding="utf-8", newline="") as f:
            f.write(endpoints(data))
    print(json.dumps(report, indent=2), flush=True)
    if args.replay:
        replay(data)
