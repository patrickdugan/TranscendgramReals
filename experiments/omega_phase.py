"""TGR-OMEGA-03. Exact selection phases and transfer under joint TV shift."""

import argparse
from collections import Counter
from fractions import Fraction as F
from itertools import combinations, product
import json
from math import lcm
from pathlib import Path

from omega_bounds import ONE, ZERO, Source, dot, rational, require, tv
from omega_grammar import (MACROS, N, PANELS, TESTS, TILES, WORDS, choices,
                           grammar, panel_counts, records, structural_counts, verify)

DIR = Path(__file__).resolve().parents[1] / "research/TGR-OMEGA-03"
RADIUS = F(1, 64)
# (layout, grammar, parameter, chance of following a macro with a second macro)
CASES = (
    ("individual", "scratch", 48, F(1, 2)),
    ("individual", "scratch", 64, F(1, 8)),
    ("individual", "scratch", 64, F(1, 2)),
    ("individual", "scratch", 64, F(3, 4)),
    ("individual", "direct", 2, F(3, 4)),
    ("ring", "scratch", 24, F(3, 4)),
    ("ring", "scratch", 48, F(1, 2)),
    ("ring", "scratch", 64, F(1, 8)),
    ("ring", "direct", 1, F(3, 4)),
)


def optimum(options, ratio):
    r = rational(ratio)
    require(r >= 0, "negative class ratio")
    values = [r.denominator*x.primitives + r.numerator*x.macros for x in options]
    high = max(values)
    return [x for x, value in zip(options, values) if value == high]


def mass_optimum(options, weights):
    scale = lcm(*(x.denominator for x in weights))
    units = {w: int(scale*m) for w, m in zip(WORDS, weights, strict=True)}
    values = [sum(units[w] for w in x.classes) for x in options]
    high = max(values)
    return [x for x, v in zip(options, values) if v == high]


def selection_boundary(options):
    baseline = optimum(options, 0)
    p = baseline[0].primitives
    m = max(x.macros for x in baseline)
    return min((F(p-x.primitives, x.macros-m) for x in options if x.macros > m), default=None)


def phase_scan(layout):
    options = choices(layout)
    primary = set(optimum(options, 0))
    threshold = selection_boundary(options)
    counts = Counter((x.primitives, x.macros) for x in options)
    points = {F(p-q, b-a) for (p, a), (q, b) in combinations(counts, 2)
              if a != b and (p-q)*(b-a) > 0}

    def describe(r):
        winners = optimum(options, r)
        common = len(primary.intersection(winners))
        require(bool(common) == (threshold is None or r <= threshold), "wrong phase")
        return dict(ratio=r, optima=len(winners), common=common,
                    profiles=sorted({(x.primitives, x.macros) for x in winners}))

    knots = [r for r in sorted(points) if len(describe(r)["profiles"]) > 1]
    samples = [ZERO]
    for r in knots:
        samples += [(samples[-1]+r)/2, r]
    samples.append(samples[-1]+1)
    rows, limit = records(layout)
    require(len(set(map(len, rows))) == 1, "unequal record costs")
    for x in options:
        require(panel_counts(x.solved) == structural_counts(x.classes), "transfer mismatch")
    return dict(records=rows, budget=limit, tokens=limit*len(rows[0])*len(TILES),
                feasible=len(options), primitive_optima=len(primary), boundary=threshold,
                knots=knots, phases=[describe(r) for r in samples],
                counts=[(p, m, n) for (p, m), n in sorted(counts.items())])


def deployment(weights, follow):
    """Draw a program by prefix mass, then a different column and continuation."""
    s = rational(follow)
    require(0 <= s <= 1, "invalid continuation probability")
    require(len(weights) == len(WORDS) and min(weights) >= 0 and sum(weights) > 0, "source")
    mass = dict(zip(WORDS, (rational(x)/sum(weights, ZERO) for x in weights)))
    p = tuple([mass[w[:1]]/(N-1) for w in PANELS[0]]
              + [mass[w[:2]]*s/(N-1) for w in PANELS[1]]
              + [mass[w[:2]]*(1-s)/(2*(N-1)) for w in PANELS[2]])
    require(sum(p) == 1, "normalization")
    return p


def values(options, p):
    scale = lcm(*(x.denominator for x in p))
    units = [(1 << j, int(x*scale)) for j, x in enumerate(p)]
    return {x: F(sum(cost for bit, cost in units if x.solved & bit), scale) for x in options}


def signs(a, b):
    return tuple(int(bool(a.solved & (1 << j))) - int(bool(b.solved & (1 << j)))
                 for j in range(len(TESTS)))


def witness(a, b, p, r):
    """Lift an adversarial shift to named tasks. All probabilities remain exact."""
    d = signs(a, b)
    q, changes, remaining = list(p), [], r
    dest = d.index(-1)
    for i in sorted(range(len(d)), key=d.__getitem__, reverse=True):
        if remaining == 0 or d[i] == -1:
            break
        amount = min(q[i], remaining)
        if amount:
            changes.append((i, dest, amount))
            q[i] -= amount
            q[dest] += amount
            remaining -= amount
    cost = tv(p, q)
    require(cost <= r and min(q) >= 0 and sum(q) == 1, "invalid shift")
    # Constant payoff on each sign group makes aggregation lossless.
    pmf = tuple(sum((x for x, y in zip(p, d) if y == k), ZERO) for k in (-1, 0, 1))
    proof = Source(pmf, pmf, ZERO).minimize((-1, 0, 1), r)
    require(dot(q, d) == proof["result"]["value"], "dual mismatch")
    return dict(omega=a.ids, primitive=b.ids, cost=cost, changes=changes,
                nominal=dot(p, d), shifted=dot(q, d), certificate=proof)


def compare(omega, primitive, p):
    """All tie choices are adversarial. Aggregate payoffs only after table execution."""
    scores = values(set(omega) | set(primitive), p)
    low = min(omega, key=scores.get)
    high = max(primitive, key=scores.get)
    gap = scores[low] - scores[high]
    ceiling = max(scores[x] for x in omega) - min(scores[x] for x in primitive)
    require(set(omega).isdisjoint(primitive), "objectives intersect")
    # Every pair in the separated phases admits both a win and a loss task.
    require(all((a.solved & ~b.solved) and (b.solved & ~a.solved)
                for a, b in product(omega, primitive)), "missing sign")
    cutoff = max(ZERO, gap/2)
    tie = witness(low, high, p, cutoff)
    require(tie["shifted"] == min(ZERO, gap), "incorrect first reversal")

    # At fixed radius the worst pair can change. Compare every pair's exact
    # clipped-payoff dual max(-1, -p_minus-r, E[d]-2r).
    def robust(a, b):
        neg = sum((p[j] for j in range(len(p)) if (b.solved & ~a.solved) >> j & 1), ZERO)
        return max(-ONE, -neg-RADIUS, scores[a]-scores[b]-2*RADIUS)

    a, b = min(product(omega, primitive), key=lambda pair: robust(*pair))
    shifted = witness(a, b, p, RADIUS)
    require(shifted["shifted"] == robust(a, b), "worst pair mismatch")
    return dict(omega_optima=len(omega), primitive_optima=len(primitive),
                pairs=len(omega)*len(primitive), shared_optima=0,
                max_shared_records=max(len(set(a.ids) & set(b.ids))
                                       for a, b in product(omega, primitive)),
                omega_min=scores[low], primitive_max=scores[high],
                min_gap=gap, max_gap=ceiling, first_nonpositive=cutoff,
                first_witness=tie, at_radius=shifted)


def formula(layout, selection_ratio, source_ratio, follow):
    """Closed worst-tie margin. Allows the source ratio to differ from selection."""
    r, tau, s = map(rational, (selection_ratio, source_ratio, follow))
    require(tau >= 0 and 0 <= s <= 1, "source parameters")
    if layout == "individual" and r > 1:
        numerator = 12*tau*s - max(12, 4+2*tau)
    elif layout == "ring" and r > F(1, 2):
        mixed, pure = tau*(2 + 10*s)-6, tau*(21*s-1)-6
        numerator = mixed if r < 2 else pure if r > 2 else min(mixed, pure)
    else:
        raise ValueError("outside separated phase")
    return numerator / (20*(2+tau))


def experiment(layout, family, parameter, follow):
    codes = list(grammar(family, parameter))
    weights = verify(codes)
    options = choices(layout)
    r = weights[-1]/weights[0]
    omega = mass_optimum(options, weights)
    require(omega == optimum(options, r), "mass mismatch")
    result = compare(omega, optimum(options, 0), deployment(weights, follow))
    require(result["min_gap"] == formula(layout, r, r, follow), "closed margin mismatch")
    return dict(layout=layout, compiler=family, parameter=parameter, programs=len(codes),
                kraft=sum(weights), weights=weights, ratio=r, follow=follow, **result)


def pending_audit():
    """Freeze the K=23 selection, then allow each 24th plan to pass or fail."""
    base = verify(grammar("scratch", 23))
    pending = list(grammar("scratch", 24))
    slots = [p for p in pending if len(p.code) == 10 and p.code.endswith("010111")]
    require(len(slots) == N and tuple(p.word for p in slots) == MACROS, "wrong pending plans")
    unit = F(1, 1024)
    options = choices("ring")
    frozen, primitive = mass_optimum(options, base), optimum(options, 0)
    follow = F(3, 4)
    rows = []
    for flags in product((0, 1), repeat=N):
        masses = base[:2*N] + tuple(x+unit*flag for x, flag in zip(base[2*N:], flags))
        exact = mass_optimum(options, masses)
        require(set(exact) <= set(frozen) and set(exact).isdisjoint(primitive), "instability")
        result = compare(frozen, primitive, deployment(masses, follow))
        rows.append(dict(accepted=flags, eventual_optima=len(exact), gap=result["min_gap"],
                         radius=result["first_nonpositive"], shifted=result["at_radius"]["shifted"]))
    worst = min(rows, key=lambda row: row["gap"])
    require(sum(base) + N*unit == sum(verify(pending)), "unresolved mass")
    return dict(verified=sum(base), pending=N*unit, frozen_optima=len(frozen),
                follow=follow, worst=worst, completions=rows)


def run():
    layouts = {name: phase_scan(name) for name in ("individual", "ring")}
    # Sweep every implementable plan count, including both tie thresholds.
    sweep = []
    for k in range(1, 65):
        mass = verify(grammar("scratch", k))
        require(mass == (F(1, 32),)*10 + (F(k, 1024),)*5, "compiler weights")
        row = {}
        for name, details in layouts.items():
            options = choices(name)
            selected = mass_optimum(options, mass)
            shared = len(set(selected).intersection(optimum(options, 0)))
            require(bool(shared) == (F(k, 32) <= details["boundary"]), "false separation")
            row[name] = (len(selected), shared)
        sweep.append((k, row))
    return dict(study="TGR-OMEGA-03", tiles=TILES, vocabulary=WORDS, tests=TESTS,
                radius=RADIUS, layouts=layouts, scratch_sweep=sweep,
                cases=[experiment(*case) for case in CASES], pending=pending_audit())


def encode(report):
    return json.dumps(report, default=str, indent=2, sort_keys=True) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_mutually_exclusive_group(required=True)
    command.add_argument("--write", action="store_true")
    command.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = run()
    path = DIR / "receipt.json"
    if args.write:
        DIR.mkdir(exist_ok=True, parents=True)
        path.write_text(encode(report), encoding="utf-8", newline="\n")
    require(path.read_text(encoding="utf-8") == encode(report), "receipt mismatch")
    for name, layout in report["layouts"].items():
        print(name, layout["feasible"], "feasible, separation above", layout["boundary"])
    print("layout ratio follow pairs min_gap max_gap first_nonpositive lower_at_1/64")
    for row in report["cases"]:
        print(*(row[key] for key in ("layout", "ratio", "follow", "pairs", "min_gap",
                                     "max_gap", "first_nonpositive")), row["at_radius"]["shifted"])
    print("Worst pending completion", report["pending"]["worst"])


if __name__ == "__main__":
    main()
