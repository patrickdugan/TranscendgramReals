"""Audit the recorded quadratics independently and bootstrap by whole seed."""
import argparse
import csv
import json
from pathlib import Path

from experiment import PAID, ORACLES, anchors, assess, calibrate
import numpy as np

CHARGE = {**{m: m for m in PAID}, "best_ray": "muon", "best_ns5": "ns5"}
METHODS = PAID + ORACLES


def matrix(triple):
    p, q, r = triple
    return np.array([[p, q], [q, r]])


def verify(row, cfg):
    """Check time, cap, score, PSD, and the box optimality inequalities."""
    method = row["method"]
    rates = cfg["rates"][f'{row["panel"]}/{row["step"]}']
    cap = cfg["cap"]
    a = np.array([float(row["a1"]), float(row["a2"])])
    b = np.array([float(row["b1"]), float(row["b2"])])
    k, independent = (matrix([float(row[t+ij]) for ij in ("11", "12", "22")])
                      for t in ("k", "i"))
    for j in (k, independent):
        assert np.linalg.eigvalsh(j)[0] >= -1e-12
    assert a.min() >= 0 and (method == "best_ns5" or a.max() <= cap+1e-12)
    if method in ("ns5", "best_ns5"):
        pred = a[0]*float(row["ns_b"]) - .5*a[0]**2*float(row["ns_k"])
        if method == "best_ns5":
            assert abs(a[0] - max(0, float(row["ns_b"])/float(row["ns_k"]))) < 1e-12
    else:
        assert float(row["op"]) <= cap + 1e-12
        pred = (b - .5*k@a) @ a
    assert abs(pred - float(row["pred"])) <= 1e-12
    if method in ("muon", "ns5", "fixed_two"):
        assert np.all(a == rates[method])
    elif method in ("best_ray", "sample_ray"):
        curvature = k.sum() if method == "best_ray" else json.loads(row["estimate"])[0]
        assert np.max(abs(a - np.clip(b.sum()/curvature, 0, cap))) < 1e-12
    elif method in ("full_two", "full_independent", "tied", "signed", "independent",
                    "signed_scaled", "independent_scaled"):
        if method == "full_two":
            used = k
        elif method == "full_independent":
            used = independent
        else:
            used = matrix(json.loads(row["estimate"]))
        assert np.linalg.eigvalsh(used)[0] >= -1e-12
        # Supremum of <gradient, v-a> over the box, without using the optimizer.
        grad = b - used @ a
        assert cap * np.maximum(grad, 0).sum() - a @ grad <= 1e-12
    if method in PAID:
        times = np.array(row["ns_times"].split(), dtype=int)
        assert len(times) == cfg["reps"] and min(times) > 0
        assert np.median(times) / 1000 == float(row["median_us"])
    else:
        assert row["ns_times"] == row["median_us"] == ""
    return k, independent


def load(directory):
    cfg = json.loads((directory / "config.json").read_text())
    assert set(cfg["dev"]).isdisjoint(cfg["test"])
    records = {}
    with (directory / "measurements.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key = int(row["root"]), row["panel"], int(row["step"]), row["method"]
            assert key not in records
            records[key] = row
    roots, panels, steps = cfg["test"], cfg["panels"], cfg["steps"]
    shape = (len(roots), len(panels), len(steps))
    assert len(records) == int(np.prod(shape)) * len(METHODS)
    data = {m: np.zeros(shape+(4,)) for m in METHODS}
    curvature = np.zeros(shape+(3,))
    for idx in np.ndindex(shape):
        i, j, l = idx
        cell = roots[i], panels[j], steps[l]
        state = {m: records[cell+(m,)] for m in METHODS}
        reference = state["tied"]
        for m, row in state.items():
            k, independent = verify(row, cfg)
            assert all(row[key] == reference[key] for key in (
                "b1", "b2", "k11", "k12", "k22", "i11", "i12", "i22",
                "ns_b", "ns_k", "before", "fresh_before"))
            time = float(state[CHARGE[m]]["median_us"]) * 1e-6 if m in CHARGE else 0.
            data[m][idx] = float(row["pred"]), float(row["actual"]), float(row["fresh"]), time
            if m not in ("ns5", "best_ns5"):
                assert float(row["pred"]) <= float(state["full_two"]["pred"]) + 1e-12
        for mode in ("independent", "signed"):
            normalized = np.array(json.loads(state[mode+"_scaled"]["estimate"]))
            scale = cfg["rates"][f"{cell[1]}/{cell[2]}"]["scale"]
            assert np.allclose(normalized, np.array(json.loads(state[mode]["estimate"]))*scale)
        est = matrix(json.loads(reference["estimate"]))
        curvature[idx] = (k.sum()/independent.sum(), np.linalg.norm(est-k)/np.linalg.norm(k),
                          np.linalg.norm(independent-k)/np.linalg.norm(k))
    assert all(np.isfinite(arr).all() for arr in data.values())
    return cfg, data, curvature


def summarize(data, curvature, weights):
    out = {}
    totals = {m: v.reshape(len(v), -1, 4).sum(axis=1) for m, v in data.items()}
    for m, v in data.items():
        p, a, f, t = v.reshape(-1, 4).mean(axis=0)
        record = dict(pred=p, actual=a, fresh=f, pred_negative=int((v[..., 0]<0).sum()),
                      actual_negative=int((v[..., 1]<0).sum()), fresh_negative=int((v[..., 2]<0).sum()))
        if m in CHARGE:
            record.update(ms=1e3*t, per_s=p/t, actual_per_s=a/t, fresh_per_s=f/t)
        out[m] = record
    pairs = {}
    # Do not divide by a baseline that can be zero or negative.
    for m in CHARGE:
        if m == "tied":
            continue
        left, right = totals["tied"], totals[m]
        x, y = weights @ left, weights @ right
        def rates(arr):
            return arr[..., 0] / arr[..., 3]
        def interval(point, samples):
            return [float(point), *np.quantile(samples, [.025, .975]).tolist()]
        l, r = left.sum(0), right.sum(0)
        comparison = dict(cost=l[3]/r[3], diff_per_s=interval(rates(l)-rates(r), rates(x)-rates(y)),
                          roots_faster=int((rates(left)>rates(right)).sum()))
        if r[0] > 0 and np.all(y[:, 0] > 0):
            comparison.update(gain=l[0]/r[0], ratio=interval(rates(l)/rates(r), rates(x)/rates(y)))
        pairs[m] = comparison
    return dict(states=int(curvature[..., 0].size), methods=out, tied_vs=pairs,
                median_tied_over_independent_ray=np.median(curvature[..., 0]),
                median_sketch_relative_error=np.median(curvature[..., 1]),
                median_independent_relative_error=np.median(curvature[..., 2]))


def analyze(directory):
    cfg, data, curvature = load(directory)
    n = len(cfg["test"])
    draws = np.random.default_rng(93271).integers(0, n, (10000, n))
    weights = np.array([np.bincount(row, minlength=n) for row in draws])
    result = {"all": summarize(data, curvature, weights)}
    for axis, names in [(1, cfg["panels"]), (2, cfg["steps"])]:
        for j, name in enumerate(names):
            subset = {m: np.take(v, j, axis=axis) for m, v in data.items()}
            result[str(name)] = summarize(subset, np.take(curvature, j, axis=axis), weights)
    return result


def replay(directory):
    """Regenerate all non-timing measurements from seeds, without retiming."""
    cfg = json.loads((directory / "config.json").read_text())
    with (directory / "measurements.csv").open(encoding="utf-8", newline="") as f:
        saved = {(int(r["root"]), r["panel"], int(r["step"]), r["method"]): r
                 for r in csv.DictReader(f)}
    rates = calibrate(cfg["dev"])
    for (panel, step), rate in rates.items():
        for name, value in rate.items():
            np.testing.assert_allclose(value, cfg["rates"][f"{panel}/{step}"][name],
                                       rtol=1e-9, atol=1e-11)
    for root in cfg["test"]:
        for panel in cfg["panels"]:
            for t, inputs, teacher in anchors(root, panel):
                dummy = {name: [1] for name in PAID}
                for row in assess(root, panel, t, inputs, teacher, rates[panel, t], dummy):
                    old = saved.pop((root, panel, t, row["method"]))
                    for key in row.keys() - {"ns_times", "median_us", "method", "panel", "estimate"}:
                        if not np.isclose(row[key], float(old[key]), rtol=1e-9, atol=1e-11):
                            raise ValueError((root, panel, t, row["method"], key))
                    if row["estimate"] or old["estimate"]:
                        np.testing.assert_allclose(json.loads(row["estimate"]), json.loads(old["estimate"]),
                                                   rtol=1e-9, atol=1e-11)
    assert not saved
    print("Replayed all rates, coefficients, Grams and losses")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    result = analyze(args.directory)
    file = args.directory / "summary.json"
    if args.check:
        assert result == json.loads(file.read_text(encoding="utf-8"))
    else:
        file.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print("Verified", result["all"]["states"], "states")
    if args.replay:
        replay(args.directory)
    for key, val in result["all"]["tied_vs"].items():
        print(key, "ratio [point, lo, hi]", val.get("ratio"), "delta/s", val["diff_per_s"])
