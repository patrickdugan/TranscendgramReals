"""Fit a pooled pair of rates from development trajectories. No test-time model inputs."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "loop_muon03"
sys.path.insert(0, str(PREV))
import trajectories as tr
import numpy as np

FIT = tuple(range(116000, 116004))
DEV = tuple(range(120000, 120004))
TEST = tuple(range(124000, 124024))
FAMILIES = ("two", "muon", "ns5")
ARMS = (*FAMILIES, "tied", "constant03")
KNOTS = (0., .03, .06, .12, .25, .5, .75, 1.)
FLOOR = 1.e-5
BOOT_SEED = 940413
DRAWS = 30000


def fit_traces(folder):
    """Collect only training rates on an independent calibration split."""
    folder.mkdir(parents=True, exist_ok=True)
    tr.write_json(folder/"fit_host.json", tr.environment())
    clock = tr.counter()
    tr.warmup(clock)
    traces = []
    for root in FIT:
        for panel in tr.PANELS:
            w, teacher, rd = tr.base.model(root, panel)
            state = tr.init(w, dict(arm="tied", rates=None), root)
            while state["total"] <= tr.BUDGET:
                batch = tr.base.data(root, len(state["coefs"]), teacher, rd)
                tr.update(state, batch, rd, clock)
            traces.append(dict(root=root, panel=panel, cycles=state["cycles"],
                               coefs=state["coefs"], times=state["wall_ns"]))
    tr.write_json(folder/"fit.json", traces)
    print(pooled(traces))


def pooled(traces):
    expected = {(root, p) for root in FIT for p in tr.PANELS}
    if len(traces) != len(expected) or {(t["root"], t["panel"]) for t in traces} != expected:
        raise ValueError("Incomplete calibration traces")
    curves = []
    for row in traces:
        times = row["cycles"]
        rates = np.asarray(row["coefs"])
        if (len(times) < 2 or min(times) <= 0 or not sum(times[:-1]) <= tr.BUDGET < sum(times)
                or rates.shape != (len(times)-1, 2) or not np.isfinite(rates).all()
                or rates.min() < 0 or rates.max() > tr.base.CAP):
            raise ValueError("Invalid training trace")
        start = np.cumsum([0, *times[:-2]]) / tr.BUDGET
        logs = np.log(np.maximum(rates, FLOOR))
        curves.append(np.column_stack([np.interp(KNOTS, start, column) for column in logs.T]))
    return np.exp(np.median(curves, axis=0))


def candidate(family, curve, scale, tilt):
    # Both scalar baselines start from the nominal per-mode RMS of the pair.
    if family not in FAMILIES:
        raise ValueError(family)
    source = curve if family == "two" else np.sqrt((curve**2) @ np.array([.25, .75]))[:, None]
    values = source * (scale * np.exp2(tilt*np.array(KNOTS)))[:, None]
    return dict(family=family, scale=float(scale), tilt=float(tilt),
                table=np.minimum(values, tr.base.CAP).tolist())


def grid(curve, leaders=None):
    options = {}
    for family in FAMILIES:
        if leaders is None:
            pairs = [(s, t) for s in (.55, .8, 1., 1.3) for t in (-2., 0., 1.5)]
        else:
            a, b = leaders[family]["scale"], leaders[family]["tilt"]
            pairs = [(a*.89, b), (a*1.12, b), (a, b-1.), (a, b+1.)]
        for i, (scale, tilt) in enumerate(pairs, 12 if leaders else 0):
            options[f"{family}_{i:02}"] = candidate(family, curve, scale, tilt)
    return options


def rates(logs, used):
    """Interpolate a fixed log-rate table using only cycles spent before this step."""
    if not 0 <= used <= tr.BUDGET:
        raise ValueError("Progress out of range")
    u = used / tr.BUDGET
    result = np.exp([np.interp(u, KNOTS, y) for y in logs.T])
    return float(result[0]) if len(result) == 1 else result


def controls():
    pair = tr.candidate("fixed_two", .016, 2.)["rates"]
    return dict(tied=dict(family="tied"), constant03=dict(family="constant03", rates=pair))


def initialize(w, root, cfg):
    family = cfg["family"]
    method = "fixed_two" if family in ("two", "constant03") else family
    state = tr.init(w, dict(arm=method, rates=cfg.get("rates", 0.)), root)
    state["logs"] = np.log(cfg["table"]) if "table" in cfg else None
    return state


def advance(state, batch, rd, clock):
    args = (*batch, state["w"], rd, state["m"])
    start_ns = tr.perf_counter_ns()
    start = clock()
    method = state["method"]
    if state["logs"] is not None:
        state["rates"][method] = rates(state["logs"], state["total"])
    w, m, a, _ = tr.base.proposal(method, args, state["rates"], state["rng"])
    cycles = clock() - start
    elapsed_ns = tr.perf_counter_ns() - start_ns
    if min(cycles, elapsed_ns) <= 0 or not (np.isfinite(w).all() and np.isfinite(m).all()):
        raise ArithmeticError("Invalid compute or update")
    state["cycles"].append(cycles)
    state["wall_ns"].append(elapsed_ns)
    state["total"] += cycles
    if state["total"] <= tr.BUDGET:
        state["w"], state["m"] = w, m
        state["weights"].append(w)
        state["coefs"].append(np.asarray(a).tolist())


def run_cell(root, panel, configs, clock, test):
    w, teacher, rd = tr.base.model(root, panel)
    states = {name: initialize(w, root, cfg) for name, cfg in configs.items()}
    order = np.random.default_rng([root, tr.PANELS.index(panel), 401, len(states)])
    active = list(states)
    for t in range(1024):
        batch = tr.base.data(root, t, teacher, rd)
        order.shuffle(active)
        for name in active:
            advance(states[name], batch, rd, clock)
        active = [name for name in active if states[name]["total"] <= tr.BUDGET]
        if not active:
            break
    else:
        raise RuntimeError("Cycle cap not reached")
    common = min(len(st["coefs"]) for st in states.values())
    xy = tr.validation(root, teacher, rd, test)
    return [dict(root=root, panel=panel, name=name, **tr.score(state, xy, rd, common, test))
            for name, state in states.items()]


def collect(roots, configs, path, test):
    import json
    clock = tr.counter()
    tr.warmup(clock)
    rows = []
    with path.open("x", encoding="utf-8", newline="\n") as out:
        for root in roots:
            for panel in np.random.default_rng([root, 404]).permutation(tr.PANELS).tolist():
                cell = run_cell(root, panel, configs, clock, test)
                for row in cell:
                    out.write(json.dumps(row, allow_nan=False, separators=(",", ":"))+"\n")
                rows.extend(cell)
                out.flush()
            print(path.name, root, flush=True)
    return rows


def select(configs, rows):
    expected = {(s, p, k) for s in DEV for p in tr.PANELS for k in configs}
    if len(rows) != len(expected) or {(r["root"], r["panel"], r["name"]) for r in rows} != expected:
        raise ValueError("Incomplete tuning panel")
    if any(not (0 < r["used"] <= tr.BUDGET < r["used"]+r["overflow"]) or
           not np.isfinite(r["loss"]) or r["steps"] < 1 for r in rows):
        raise ValueError("Invalid development row")
    scores = {k: float(np.mean([r["loss"] for r in rows if r["name"] == k])) for k in configs}
    best = {f: min((k for k in configs if configs[k]["family"] == f),
                   key=lambda k: (scores[k], k)) for f in FAMILIES}
    return {f: configs[k] for f, k in best.items()}, best, scores


def read_json(path):
    import json
    return json.loads(path.read_text(encoding="utf-8"))


def lock(folder):
    curve = pooled(read_json(folder/"fit.json"))
    first, second = (tr.read_rows(folder/name) for name in ("coarse.jsonl", "refine.jsonl"))
    initial = grid(curve)
    refined = grid(curve, select(initial, first)[0])
    select(refined, second)
    all_configs = {**initial, **refined}
    chosen, picked, losses = select(all_configs, first+second)
    sources = [HERE/"schedule.py", HERE/"PROTOCOL.md", HERE/"verify.py", PREV/"trajectories.py",
               PREV/"audit.py", tr.PRIOR/"experiment.py", tr.PRIOR/"curvature.py"]
    return dict(fit=list(FIT), dev=list(DEV), test=list(TEST), panels=list(tr.PANELS),
                cap=tr.BUDGET, knots=list(KNOTS), pooled=curve.tolist(), search=all_configs,
                dev_means=losses, picked=picked, configs={**chosen, **controls()},
                sources={p.name: tr.digest(p) for p in sources},
                inputs={f: tr.digest(folder/f) for f in ("fit.json", "coarse.jsonl", "refine.jsonl")})


def verify_lock(folder):
    frozen = read_json(folder/"freeze.json")
    if frozen != lock(folder):
        raise ValueError("Lock mismatch")
    return frozen


def tune(folder):
    tr.write_json(folder/"dev_host.json", tr.environment())
    curve = pooled(read_json(folder/"fit.json"))
    initial = grid(curve)
    coarse = collect(DEV, initial, folder/"coarse.jsonl", False)
    leaders = select(initial, coarse)[0]
    collect(DEV, grid(curve, leaders), folder/"refine.jsonl", False)


def freeze(folder):
    result = lock(folder)
    tr.write_json(folder/"freeze.json", result)
    print(result["picked"])


def evaluate(folder):
    frozen = verify_lock(folder)
    tr.write_json(folder/"test_host.json", dict(**tr.environment(), freeze=tr.digest(folder/"freeze.json")))
    collect(TEST, frozen["configs"], folder/"test.jsonl", True)


if __name__ == "__main__":
    import argparse
    tasks = dict(fit=fit_traces, tune=tune, freeze=freeze, test=evaluate)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=tasks)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    tasks[args.phase](args.folder)
