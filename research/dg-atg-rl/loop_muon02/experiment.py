"""Paired CPU test of local terminal-loss steps on common Muon trajectories."""
import argparse
import csv
import gc
import json
import os
import platform
import sys
from pathlib import Path
from time import perf_counter_ns

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from threadpoolctl import threadpool_info
import curvature as c

D, N, VISITS, SAMPLE = 48, 1024, 4, 32
CAP, BETA, ANCHOR = .25, .9, .025
CHECKS = (0, 4, 12)
PANELS = ("rotation", "positive", "mixed")
DEV = range(72000, 72008)
TEST = range(81000, 81024)
PAID = ("muon", "ns5", "fixed_two", "tied", "signed", "independent", "sample_ray",
        "signed_scaled", "independent_scaled")
ORACLES = ("best_ray", "best_ns5", "full_two", "full_independent", "rescaled_independent")
REPS = 7


def model(root, panel):
    rng = np.random.default_rng(root)
    q, r = np.linalg.qr(rng.normal(size=(D, D)))
    q *= np.sign(np.diag(r))
    if panel == "rotation":
        base = q
    elif panel == "positive":
        base = np.eye(D)
    elif panel == "mixed":
        base = (q * np.repeat([1., -1.], D//2)) @ q.T
    else:
        raise ValueError(panel)
    w = .85*base + .06*rng.normal(size=(D, D)) / np.sqrt(D)
    teacher = w + .2*rng.normal(size=(D, D)) / np.sqrt(D)
    readout = 3 * np.linalg.qr(rng.normal(size=(D, D)))[0]
    return w, teacher, readout


def data(root, t, teacher, readout, fresh=0):
    rng = np.random.default_rng([root, t, 100 + fresh])
    x = rng.normal(scale=.5, size=(N, D))
    return x, c.softmax(c.forward(x, teacher, readout, VISITS)[1])


def common(x, target, w, readout, old):
    states, z = c.forward(x, w, readout, VISITS)
    p = c.softmax(z)
    g = c.adjoint(states, w, readout, (p - target) / len(x))
    m = BETA * old + g
    return states, z, p, g, m, g + BETA*m


def anchors(root, panel):
    w, teacher, readout = model(root, panel)
    old = np.zeros_like(w)
    for t in range(max(CHECKS) + 1):
        args = (*data(root, t, teacher, readout), w, readout, old)
        if t in CHECKS:
            yield t, args, teacher
        if t < max(CHECKS):
            *_, old, u = common(*args)
            w = w - ANCHOR * c.polar(u)


def statistics(args):
    _, _, w, readout, _ = args
    states, _, p, g, _, u = common(*args)
    directions = c.bands(u)
    b = c.linear(g, directions)
    k = c.projected(states, w, readout, directions, p)
    ns = c.ns5(u)[None, :, :]
    ns_b = c.linear(g, ns)[0]
    ns_k = c.projected(states, w, readout, ns, p)[0, 0]
    independent = c.projected(states, w, readout, directions, p, "independent")
    return b, k, ns_b, ns_k, independent


def calibrate(roots):
    # Pooled optimum on development only, separately by checkpoint and regime.
    grouped = {(p, t): [] for p in PANELS for t in CHECKS}
    for root in roots:
        for panel in PANELS:
            for t, args, _ in anchors(root, panel):
                grouped[panel, t].append(statistics(args))
    rates = {}
    for (panel, t), entries in grouped.items():
        b, k, nb, nk, diag = [np.mean(values, axis=0) for values in zip(*entries)]
        rates[panel, t] = dict(muon=c.line(b.sum(), k.sum(), CAP),
                               ns5=c.line(nb, nk, CAP), fixed_two=c.box(b, k, CAP),
                               scale=k.sum()/diag.sum())
    return rates


def proposal(method, args, rates, rng):
    """Paid path. Includes backward, Nesterov, polar, sketch, solve and update."""
    _, _, w, readout, _ = args
    states, _, p, g, m, u = common(*args)
    if method in ("muon", "ns5"):
        d = c.polar(u) if method == "muon" else c.ns5(u)
        a = rates[method]
        return w - a*d, m, a, None
    if method == "sample_ray":
        d = c.polar(u)
        k = c.projected(states, w, readout, d[None], p, "tied", rng, SAMPLE)
        a = c.line(np.sum(g*d), k[0, 0], CAP)
        return w - a*d, m, a, k
    directions = c.bands(u)
    if method == "fixed_two":
        a, k = rates[method], None
    else:
        mode = method.removesuffix("_scaled")
        k = c.projected(states, w, readout, directions, p, mode, rng, SAMPLE)
        if mode != method:
            k *= rates["scale"]
        a = c.box(c.linear(g, directions), k, CAP)
    return w - c.combine(a, directions), m, a, k


def time_steps(args, rates, seed, reps):
    rng = np.random.default_rng(seed)
    samples = {name: [] for name in PAID}
    for rep in range(reps + 1):
        for method in rng.permutation(PAID).tolist():
            tic = perf_counter_ns()
            proposal(method, args, rates, rng)
            elapsed = perf_counter_ns() - tic
            if rep:
                samples[method].append(elapsed)
    return samples


def k_entries(k):
    return [float(k[0, 0]), float(k[0, 1]), float(k[1, 1])]


def assess(root, panel, t, args, teacher, rates, times):
    x, target, w, readout, _ = args
    states, z, p, g, _, u = common(*args)
    fresh, truth = data(root, t, teacher, readout, 1)
    def endpoint(data_x, data_y, weights):
        return c.loss(c.forward(data_x, weights, readout, VISITS)[1], data_y)
    before, fresh_before = c.loss(z, target), endpoint(fresh, truth, w)
    directions = c.bands(u)
    b, k, nb, nk, independent = statistics(args)
    oracle = dict(best_ray=c.line(b.sum(), k.sum(), CAP),
                  best_ns5=c.line(nb, nk, float("inf")),
                  full_two=c.box(b, k, CAP), full_independent=c.box(b, independent, CAP))
    a0 = oracle["full_independent"]
    # Give the wrong-Gram direction its best possible scalar after clipping.
    oracle["rescaled_independent"] = (a0 * c.line(b @ a0, a0 @ k @ a0, CAP / a0.max())
                                      if a0.max() else a0)
    for method in PAID + ORACLES:
        if method in PAID:
            rng = np.random.default_rng([root, t, 314])
            updated, _, a, estimate = proposal(method, args, rates, rng)
        else:
            a, estimate = oracle[method], None
            if method == "best_ray":
                updated = w - a*c.polar(u)
            elif method == "best_ns5":
                updated = w - a*c.ns5(u)
            else:
                updated = w - c.combine(a, directions)
        ns = method in ("ns5", "best_ns5")
        pair = np.broadcast_to(a, 2)
        prediction = float(a*nb - .5*a*a*nk) if ns else c.gain(b, k, pair)
        # Audit every actual emitted update by a separate whole-batch JVP.
        delta = w - updated
        actual_k = c.projected(states, w, readout, delta[None], p)[0, 0]
        direct = float(np.sum(g*delta) - .5*actual_k)
        if not np.isclose(prediction, direct, rtol=1e-10, atol=1e-13):
            raise ArithmeticError("update and oracle disagree")
        if not ns and prediction > c.gain(b, k, oracle["full_two"]) + 1e-12:
            raise ArithmeticError("two-band optimum violated")
        row = dict(root=root, panel=panel, step=t, method=method,
                   pred=direct, actual=before-endpoint(x, target, updated),
                   fresh=fresh_before-endpoint(fresh, truth, updated),
                   before=before, fresh_before=fresh_before, a1=pair[0], a2=pair[1],
                   op=np.linalg.norm(delta, ord=2), b1=b[0], b2=b[1], ns_b=nb, ns_k=nk,
                   k11=k[0, 0], k12=k[0, 1], k22=k[1, 1],
                   i11=independent[0, 0], i12=independent[0, 1], i22=independent[1, 1],
                   estimate="", median_us="", ns_times="")
        if estimate is not None:
            row["estimate"] = json.dumps(k_entries(estimate) if len(estimate) == 2
                                         else [float(estimate[0, 0])])
        if method in PAID:
            row["median_us"] = np.median(times[method])/1000
            row["ns_times"] = " ".join(map(str, times[method]))
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--smoke", action="store_true", help="small disjoint debugging panel")
    args = parser.parse_args()
    out = args.directory
    out.mkdir(parents=True, exist_ok=True)
    dev, test, reps = (range(62000, 62002), range(63000, 63002), 2) if args.smoke else (DEV, TEST, REPS)
    blas = [{k: v for k, v in info.items() if k in ("num_threads", "version", "internal_api", "architecture")}
            for info in threadpool_info()]
    if not blas or any(x["num_threads"] != 1 for x in blas):
        raise RuntimeError("expected single-threaded BLAS")
    rates = calibrate(dev)
    config = dict(d=D, n=N, visits=VISITS, sample=SAMPLE, cap=CAP, beta=BETA, anchor=ANCHOR,
                  steps=CHECKS, panels=PANELS, dev=list(dev), test=list(test), reps=reps,
                  python=sys.version, platform=platform.platform(), numpy=np.__version__, blas=blas,
                  rates={f"{p}/{t}": dict(muon=v["muon"], ns5=v["ns5"], fixed_two=v["fixed_two"].tolist(), scale=v["scale"])
                         for (p, t), v in rates.items()})
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    gc.disable()
    with (out / "measurements.csv").open("w", newline="", encoding="utf-8") as f:
        writer = None
        for root in test:
            for panel in np.random.default_rng(root).permutation(PANELS).tolist():
                for t, inputs, teacher in anchors(root, panel):
                    rate = rates[panel, t]
                    times = time_steps(inputs, rate, [root, t, 610], reps)
                    for row in assess(root, panel, t, inputs, teacher, rate, times):
                        if writer is None:
                            writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                            writer.writeheader()
                        writer.writerow(row)
            f.flush()
            print(f"finished root {root}", flush=True)


if __name__ == "__main__":
    main()
