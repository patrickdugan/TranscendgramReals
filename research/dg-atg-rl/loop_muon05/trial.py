"""ATG-LOOP-MUON-05. CPU-only causal comparison of aligned and unpaired visit Grams."""
from pathlib import Path
import argparse
import json
import sys
from time import perf_counter_ns

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "loop_muon03"))
import trajectories as tr
import numpy as np

base, c = tr.base, tr.c
DEV = tuple(range(146000, 146004))
TEST = tuple(range(154000, 154024))
PANELS = ("alternating", "turn", "shear")
ADAPT = ("aligned", "independent", "sham")
ARMS = ADAPT + ("ns5",)
STEPS = 32
BUDGET = tr.BUDGET
GRID = tuple((s, h) for s in (.25, .4, .625, 1., 1.6, 2.5) for h in (0., -1.5))
PRIOR = HERE.parent/"loop_muon04"/"receipts"/"freeze.json"
LOCK04 = json.loads(PRIOR.read_text())
KNOTS = LOCK04["knots"]
NS_LOG = np.log(np.array(LOCK04["configs"]["ns5"]["table"])[:, 0])


def model(root, panel):
    rng = np.random.default_rng(root)
    d = base.D
    q, r = np.linalg.qr(rng.normal(size=(d, d)))
    q *= np.sign(np.diag(r))
    block = {"alternating": -.9*np.eye(2), "turn": np.array([[0., -.92], [.92, 0.]]),
             "shear": np.array([[.65, .95], [0., .65]])}[panel]
    w = q @ np.kron(np.eye(d//2), block) @ q.T + .06*rng.normal(size=(d, d))/np.sqrt(d)
    teacher = w + .2*rng.normal(size=(d, d))/np.sqrt(d)
    readout = 3*np.linalg.qr(rng.normal(size=(d, d)))[0]
    return w, teacher, readout


def draw(rng, n, visits, size):
    """Same example set, different partners at every visit. Both bands stay together."""
    sample = rng.choice(n, size, replace=False)
    order = rng.permutation(size)
    offsets = rng.choice(size, visits, replace=False)
    return sample, order[(np.arange(size)[None, :] + offsets[:, None]) % size]


def grams(y, perm):
    """y has axes visit, example, logit, direction. Already whitened at source."""
    def gram(z):
        matrix = z.reshape(-1, z.shape[-1])
        return (matrix.T @ matrix)/y.shape[1]
    shuffled = y[np.arange(len(y))[:, None], perm]
    return np.stack((gram(y.sum(0)), gram(y), gram(shuffled.sum(0))))


def estimates(states, w, rd, directions, p, rng):
    idx, perm = draw(rng, len(p), len(states)-1, base.SAMPLE)
    parts = np.stack(list(c.separate([h[idx] for h in states], w, rd, directions)))
    probs = p[idx]
    centered = parts - (parts*probs).sum(-1, keepdims=True)
    y = (centered*np.sqrt(probs)).transpose(0, 2, 3, 1)
    return grams(y, perm)


def update(arm, params, t, used, rng, batch, w, m, rd):
    scale, tilt = params
    if arm == "ns5":
        u = used / BUDGET
        lr = min(.25, np.exp(np.interp(u, KNOTS, NS_LOG))*scale*2**(tilt*u))
        new_w, new_m, a, _ = base.proposal("ns5", (*batch, w, rd, m), {"ns5": lr}, rng)
        return new_w, new_m, a, None
    states, _, p, g, new_m, momentum = base.common(*batch, w, rd, m)
    directions = c.bands(momentum)
    k = estimates(states, w, rd, directions, p, rng)
    b = c.linear(g, directions)
    factor = scale * 2**(tilt*min(t/STEPS, 1.))
    a = c.box(factor*b, k[ADAPT.index(arm)], base.CAP)
    return w - c.combine(a, directions), new_m, a, (b, k)


def init(w, root, name, idx):
    return dict(w=w.copy(), m=np.zeros_like(w), rng=np.random.default_rng([root, 51005]),
                arm=name, idx=idx, cycles=[], wall=[], weights=[w.copy()], total=0,
                rates=[], traces=[])


def advance(state, batch, rd, clock, save):
    t = len(state["cycles"])
    args = (state["arm"], GRID[state["idx"]], t, state["total"], state["rng"],
            batch, state["w"], state["m"], rd)
    wall = perf_counter_ns()
    start = clock()
    w, m, a, trace = update(*args)
    elapsed = clock() - start
    ns = perf_counter_ns() - wall
    if min(elapsed, ns) <= 0 or not np.isfinite(w).all() or not np.isfinite(m).all():
        raise ArithmeticError("Invalid step")
    state["total"] += elapsed
    state["cycles"].append(elapsed)
    state["wall"].append(ns)
    state["w"], state["m"] = w, m
    state["weights"].append(w)
    if save:
        state["rates"].append(np.asarray(a).tolist())
        if trace is not None:
            b, k = trace
            state["traces"].append([*b.tolist(), *k[:, [0, 0, 1], [0, 1, 1]].ravel().tolist()])


def unfinished(state, test):
    if state["arm"] == "ns5":
        return state["total"] <= BUDGET
    return len(state["cycles"]) < STEPS or (test and state["total"] <= BUDGET)


def score(state, xy, rd, test):
    adaptive = state["arm"] in ADAPT
    ticks, times = state["cycles"], state["wall"]
    count = tr.at(ticks, BUDGET) if test or not adaptive else STEPS
    if count == 0:
        raise ValueError("Zero steps")
    result = dict(arm=state["arm"], idx=state["idx"], steps=count,
                  used=sum(ticks[:count]), wall_ns=sum(times[:count]),
                  loss=tr.evaluate(state["weights"][count], xy, rd))
    if test:
        result.update(cycles=ticks, times=times, rates=state["rates"], traces=state["traces"],
                      initial=tr.evaluate(state["weights"][0], xy, rd))
        if adaptive:
            result.update(matched_loss=tr.evaluate(state["weights"][STEPS], xy, rd),
                          matched_cycles=sum(ticks[:STEPS]), matched_ns=sum(times[:STEPS]))
    return result


def cell(root, panel, selected, clock):
    test = selected is not None
    w, teacher, rd = model(root, panel)
    states = [init(w, root, arm, i) for arm in ARMS
              for i in ([selected[panel][arm]] if test else range(len(GRID)))]
    order = np.random.default_rng([root, PANELS.index(panel), 505])
    active = list(range(len(states)))
    for t in range(1024):
        batch = base.data(root, t, teacher, rd)
        order.shuffle(active)
        for j in active:
            advance(states[j], batch, rd, clock, test)
        active = [j for j in active if unfinished(states[j], test)]
        if not active:
            break
    else:
        raise RuntimeError("Did not reach budget")
    xy = tr.validation(root, teacher, rd, test)
    return [dict(root=root, panel=panel, **score(state, xy, rd, test)) for state in states]


def collect(folder, selected=None):
    test = selected is not None
    phase = "test" if test else "dev"
    meta = tr.environment()
    if test:
        meta["freeze"] = tr.digest(folder/"freeze.json")
    tr.write_json(folder/(phase+"_host.json"), meta)
    clock = tr.counter()
    w, teacher, rd = model(142000, "turn")
    for arm in ARMS:
        state = init(w, 142000, arm, 6)
        for t in range(3):
            advance(state, base.data(142000, t, teacher, rd), rd, clock, False)
    with (folder/(phase+".jsonl")).open("x", encoding="utf-8", newline="\n") as f:
        for root in TEST if test else DEV:
            for panel in np.random.default_rng([root, 505]).permutation(PANELS).tolist():
                for row in cell(root, panel, selected, clock):
                    f.write(json.dumps(row, allow_nan=False, separators=(",", ":"))+"\n")
                f.flush()
                print(phase, root, panel, flush=True)


def select(rows):
    expected = {(r, p, m, i) for r in DEV for p in PANELS for m in ARMS for i in range(len(GRID))}
    records = {(e["root"], e["panel"], e["arm"], e["idx"]): e for e in rows}
    if len(records) != len(rows) or records.keys() != expected:
        raise ValueError("Incomplete or duplicated development cells")
    for e in rows:
        if not np.isfinite(e["loss"]) or e["steps"] <= 0 or e["used"] <= 0:
            raise ValueError("Invalid row")
        if e["arm"] in ADAPT and e["steps"] != STEPS:
            raise ValueError("Mismatched development effort")
        if e["arm"] == "ns5" and e["used"] > BUDGET:
            raise ValueError("Over budget")
    scores = {p: {m: [float(np.mean([records[r, p, m, i]["loss"] for r in DEV]))
                      for i in range(len(GRID))] for m in ARMS} for p in PANELS}
    selected = {p: {m: int(np.argmin(scores[p][m])) for m in ARMS} for p in PANELS}
    return selected, scores


def lock(folder):
    chosen, scores = select(tr.read_rows(folder/"dev.jsonl"))
    files = [HERE/"trial.py", HERE/"PROTOCOL.md", HERE/"audit05.py", tr.HERE/"trajectories.py",
             tr.PRIOR/"curvature.py", tr.PRIOR/"experiment.py", PRIOR, folder/"dev.jsonl"]
    return dict(selected=chosen, scores=scores, grid=list(map(list, GRID)), steps=STEPS, budget=BUDGET,
                development=list(DEV), test=list(TEST), hashes={p.name: tr.digest(p) for p in files})


def verify_lock(folder):
    frozen = json.loads((folder/"freeze.json").read_text())
    if frozen != lock(folder):
        raise ValueError("Source, development scores or lock changed")
    return frozen["selected"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["dev", "freeze", "test"])
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    if args.phase == "freeze":
        tr.write_json(args.folder/"freeze.json", lock(args.folder))
        print(verify_lock(args.folder))
    else:
        collect(args.folder, verify_lock(args.folder) if args.phase == "test" else None)
