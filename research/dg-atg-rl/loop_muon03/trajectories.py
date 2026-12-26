"""ATG-LOOP-MUON-03. Independent CPU trajectories under a common thread-cycle cap."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter_ns

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "loop_muon02"
sys.path.insert(0, str(PRIOR))
import experiment as base  # sets single-thread BLAS before importing NumPy
import curvature as c
import numpy as np
from threadpoolctl import threadpool_info

BUDGET = 640_000_000
CHECKS = (BUDGET//4, BUDGET//2, BUDGET)
DEV = tuple(range(93000, 93004))
TEST = tuple(range(104000, 104024))
ARMS = ("fixed_two", "muon", "ns5", "tied")
PANELS = base.PANELS
DRAWS = 30000
BOOT_SEED = 930413


def digest(file):
    return hashlib.sha256(file.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def environment():
    libs = [{k: d.get(k) for k in ("internal_api", "version", "num_threads", "architecture")}
            for d in threadpool_info() if d["user_api"] == "blas"]
    if not libs or any(d["num_threads"] != 1 for d in libs):
        raise RuntimeError("Expected one BLAS thread")
    return dict(python=platform.python_version(), numpy=np.__version__, blas=libs,
                platform=platform.platform(), processor=platform.processor(),
                counter="Windows QueryThreadCycleTime", wall="perf_counter_ns")


def counter():
    # process_time and thread_time advance in ~15.6 ms jumps on this host.
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentThread.restype = ctypes.c_void_p
    handle = kernel.GetCurrentThread()
    read = kernel.QueryThreadCycleTime
    read.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulonglong)]
    value = ctypes.c_ulonglong()
    ptr = ctypes.byref(value)

    def cycles():
        if not read(handle, ptr):
            raise ctypes.WinError(ctypes.get_last_error())
        return value.value
    return cycles


def candidate(arm, scale, ratio=1.):
    """RMS scale over a quarter head and three quarters tail."""
    if arm == "fixed_two":
        tail = scale / np.sqrt(.25*ratio**2 + .75)
        rates = [float(tail*ratio), float(tail)]
    else:
        rates = float(scale)
    return dict(arm=arm, scale=float(scale), ratio=float(ratio), rates=rates)


def grid(winners=None):
    configs = {}
    for arm in ARMS[:3]:
        if winners is None:
            pairs = ([(s, r) for s in (.004, .008, .016, .032) for r in (.5, 2., 4.)]
                     if arm == "fixed_two" else [(s, 1.) for s in np.geomspace(.002, .06, 12)])
        else:
            s, r = winners[arm]["scale"], winners[arm]["ratio"]
            pairs = ([(s*2**x, r*2**y) for x, y in ((-.5, 0), (.5, 0), (0, -.5), (0, .5))]
                     if arm == "fixed_two" else [(s*2**x, 1.) for x in (-.3, -.15, .15, .3)])
        for j, (s, r) in enumerate(pairs, 12 if winners else 0):
            configs[f"{arm}_{j:02}"] = candidate(arm, s, r)
    return configs


def pick(configs, records):
    scores = {}
    for name in configs:
        rows = [r for r in records if r["name"] == name]
        if len(rows) != len(DEV)*len(PANELS) or set((r["root"], r["panel"]) for r in rows) != {
                (root, p) for root in DEV for p in PANELS}:
            raise ValueError("Incomplete development panel")
        scores[name] = float(np.mean([r["loss"] for r in rows]))
    names = {arm: min((k for k, v in configs.items() if v["arm"] == arm),
                      key=lambda k: (scores[k], k)) for arm in ARMS[:3]}
    return {a: configs[n] for a, n in names.items()}, names, scores


def init(w, config, root):
    rates = config["rates"]
    method = config["arm"]
    if method == "fixed_two":
        rates = np.asarray(rates)
    return dict(w=w.copy(), m=np.zeros_like(w), rates={method: rates}, method=method,
                rng=np.random.default_rng([root, 31003]), cycles=[], wall_ns=[],
                weights=[w.copy()], coefs=[], total=0)


def update(state, batch, readout, clock):
    args = (*batch, state["w"], readout, state["m"])
    wall = perf_counter_ns()
    start = clock()
    w, m, a, _ = base.proposal(state["method"], args, state["rates"], state["rng"])
    elapsed = clock() - start
    ns = perf_counter_ns() - wall
    if elapsed <= 0 or ns <= 0 or not (np.isfinite(w).all() and np.isfinite(m).all()):
        raise ArithmeticError("Invalid timing or update")
    state["cycles"].append(elapsed)
    state["wall_ns"].append(ns)
    state["total"] += elapsed
    if state["total"] <= BUDGET:
        state["w"], state["m"] = w, m
        state["weights"].append(w)
        state["coefs"].append(np.asarray(a).tolist())


def at(cycles, limit):
    """Last *completed* update within the cut. The first overrun is never scored."""
    return int(np.searchsorted(np.cumsum(cycles), limit, side="right"))


def validation(root, teacher, readout, test):
    # Disjoint from stream 100 (train), with independent held-out blocks.
    blocks = [base.data(root, i, teacher, readout, 903 if test else 803)
              for i in range(4 if test else 2)]
    return tuple(np.concatenate(pieces) for pieces in zip(*blocks))


def evaluate(weights, xy, readout):
    x, y = xy
    loss = c.loss(c.forward(x, weights, readout, base.VISITS)[1], y)
    if not np.isfinite(loss):
        raise ArithmeticError("Nonfinite held-out loss")
    return loss


def score(state, xy, readout, common, test):
    ticks = state["cycles"]
    count = at(ticks, BUDGET)
    if not 0 < count == len(ticks)-1:
        raise ValueError("Missing budget crossing")
    steps = {str(b): at(ticks, b) for b in CHECKS} if test else {}
    if test:
        steps.update(initial=0, equal_steps=common)
    steps["final"] = count
    values = {k: evaluate(state["weights"][k], xy, readout) for k in set(steps.values())}
    result = dict(steps=count, used=sum(ticks[:-1]), wall_ns=sum(state["wall_ns"][:-1]),
                  overflow=ticks[-1], overflow_ns=state["wall_ns"][-1], loss=values[count])
    if test:
        result.update(indices=steps, losses={key: values[k] for key, k in steps.items()},
                      cycles=ticks, times=state["wall_ns"], coefs=state["coefs"])
    return result


def run_cell(root, panel, configs, clock, test):
    w, teacher, readout = base.model(root, panel)
    states = {key: init(w, cfg, root) for key, cfg in configs.items()}
    order = np.random.default_rng([root, PANELS.index(panel), 301, len(states)])
    active = list(configs)
    t = 0
    while active:
        if t >= 1024:
            raise RuntimeError("Cycle counter did not reach the cap")
        batch = base.data(root, t, teacher, readout)
        order.shuffle(active)
        for name in active:
            update(states[name], batch, readout, clock)
        active = [name for name in active if states[name]["total"] <= BUDGET]
        t += 1
    # Finish every trajectory before even constructing the validation batch.
    xy = validation(root, teacher, readout, test)
    common = min(len(s["weights"]) - 1 for s in states.values())
    return [dict(root=root, panel=panel, name=name, **score(s, xy, readout, common, test))
            for name, s in states.items()]


def warmup(clock):
    w, teacher, rd = base.model(92300, "mixed")
    for arm in ARMS:
        state = init(w, candidate(arm, .01), 92300)
        for t in range(4):
            update(state, base.data(92300, t, teacher, rd), rd, clock)


def collect(roots, configs, path, test=False):
    environment()
    clock = counter()
    warmup(clock)
    rows = []
    with path.open("x", encoding="utf-8", newline="\n") as f:
        for root in roots:
            for panel in np.random.default_rng([root, 303]).permutation(PANELS).tolist():
                cell = run_cell(root, panel, configs, clock, test)
                for row in cell:
                    f.write(json.dumps(row, allow_nan=False, separators=(",", ":"))+"\n")
                rows.extend(cell)
                f.flush()
            print(f"{path.name} finished root {root}", flush=True)
    return rows


def read_rows(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]


def freeze(directory, first, second):
    initial = grid()
    leaders = pick(initial, first)[0]
    full = {**initial, **grid(leaders)}
    chosen, names, scores = pick(full, first+second)
    chosen["tied"] = dict(arm="tied", rates=None)
    sources = [HERE/"trajectories.py", HERE/"PROTOCOL.md", PRIOR/"experiment.py", PRIOR/"curvature.py"]
    return dict(budget=BUDGET, checkpoints=CHECKS, dev=DEV, test=TEST, panels=PANELS,
                grid=full, dev_mean_loss=scores, picked=names, configs=chosen,
                files={p.name: digest(p) for p in sources},
                logs={p: digest(directory/p) for p in ("coarse.jsonl", "refine.jsonl")})


def write_json(path, item):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(item, f, indent=2, allow_nan=False)
        f.write("\n")


def tune(directory):
    directory.mkdir(exist_ok=True, parents=True)
    write_json(directory/"dev_host.json", environment())
    first = collect(DEV, grid(), directory/"coarse.jsonl")
    leaders = pick(grid(), first)[0]
    second = collect(DEV, grid(leaders), directory/"refine.jsonl")
    locked = freeze(directory, first, second)
    write_json(directory/"freeze.json", locked)
    print(locked["configs"])


def verify_freeze(directory):
    current = freeze(directory, read_rows(directory/"coarse.jsonl"), read_rows(directory/"refine.jsonl"))
    frozen = json.loads((directory/"freeze.json").read_text())
    if frozen != json.loads(json.dumps(current)):
        raise ValueError("Frozen configuration, receipts, protocol or source changed")
    return frozen


def test_run(directory):
    locked = verify_freeze(directory)
    write_json(directory/"test_host.json", dict(**environment(), freeze=digest(directory/"freeze.json")))
    collect(TEST, locked["configs"], directory/"test.jsonl", True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["tune", "test"])
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    (tune if args.phase == "tune" else test_run)(args.directory)
