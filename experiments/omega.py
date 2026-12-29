"""TGR-OMEGA-01 CPU pilot. Run with --write or --check from the TGR root."""

import argparse
import json
from fractions import Fraction as F
from functools import lru_cache
from math import lcm
from pathlib import Path
from random import Random

from omega_fixture import (
    BUDGET, CLASSES, OBSERVED, SEEDS, T, TOTAL, WORDS, budget, calibration,
    covered, evaluate, feasible, gains, grammar, holdout, joint_bounds, ledger,
    pack, priors, score, segmentations, utility_bounds,
)

RECEIPT = Path(__file__).resolve().parents[1] / "research/TGR-OMEGA-01/receipt.json"
STATES = tuple(feasible())
SOLVERS = ("rco", "qubo_sa", "exact")


def objectives(mass, lower):
    for prior, weights in priors(mass).items():
        yield prior, weights
        yield prior + "_utility", tuple(w * u for w, u in zip(weights, lower))
    # Diagnostic added after observing the primary comparison.
    yield "atomic_only", tuple(F(len(w) == 1, 8) for w in WORDS)


def propose(weights, rows, seed):
    # This import is deliberately unnecessary for --check.
    from omega_selectors import anneal, best, compile_qubo, rco
    q = compile_qubo(rows, weights)
    return dict(rco=best(q, rco(q, seed)), qubo_sa=best(q, anneal(q, seed)),
                exact=best(q, STATES))


def select(mass, lower):
    return {str(s): {name: propose(w, pack(s), s) for name, w in objectives(mass, lower)}
            for s in SEEDS}


def optimum(weights, supports):
    """Direct union scoring, independent of the quadratic encoding and searches."""
    scale = lcm(*(w.denominator for w in weights))
    units = [int(scale * w) for w in weights]
    values = [sum(units[c] for c in hit) for hit in supports]
    high = max(values)
    return F(high, scale), [i for i, value in enumerate(values) if value == high]


def solution_masks(supports, requirements):
    """Count (feasible selection, solved test rule) pairs via transposed bitsets."""
    masks = [sum(1 << i for i, hit in enumerate(supports) if c in hit) for c in CLASSES]
    for paths in requirements:
        union = 0
        for path in paths:
            intersection = (1 << len(supports)) - 1
            for c in path:
                intersection &= masks[c]
            union |= intersection
        yield union


def mean_solves(masks, indices):
    selected = sum(1 << i for i in indices)
    return F(sum((m & selected).bit_count() for m in masks), len(indices))


def compare(a, b, eps):
    """+1, -1 or 0 (unresolved). Equality of endpoints never certifies a win."""
    if a - b > eps:
        return 1
    if b - a > eps:
        return -1
    return 0


def verify(condition, message):
    if not condition:
        raise ValueError(message)


def audit(decisions, probes):
    """Recompute all exact claims without invoking or trusting either heuristic."""
    history = [ledger(grammar(), t) for t in range(8)]
    mass, eps, _ = history[T]
    final, tail, _ = history[-1]
    verify(tail == 0 and sum(history[0][0]) + history[0][1] <= 1, "bad grammar")
    lower, upper = utility_bounds(probes[:OBSERVED], TOTAL)
    utility = tuple(F(k, TOTAL) for k in gains(probes))
    verify(all(l <= u <= h for l, u, h in zip(lower, utility, upper)), "utility bound")
    tests = tuple(holdout(probes))
    requirements = [segmentations(word) for word, _ in tests]
    weights = dict(objectives(mass, lower))
    verify(set(decisions) == set(map(str, SEEDS)), "pack mismatch")

    @lru_cache(None)
    def metrics(hit):
        omega, eventual = score(mass, hit), score(final, hit)
        lo, hi = joint_bounds(hit, mass, eps, lower, upper)
        joint = sum(final[c] * utility[c] for c in hit)
        verify(omega <= eventual <= omega + eps and lo <= joint <= hi, "bad interval")
        solved = evaluate(hit, tests)
        verify(solved == sum(any(p <= hit for p in paths) for paths in requirements),
               "table execution disagrees with decomposition")
        return dict(omega=omega, eventual=eventual, joint=[lo, hi], joint_final=joint,
                    classes=len(hit), solved=solved)

    rows_out, summary = [], {}
    ties_mean = dict.fromkeys(weights, F(0))
    pairwise = {name: dict(rco=0, qubo_sa=0, unresolved=0) for name in weights}
    for s in SEEDS:
        rows, chosen = pack(s), decisions[str(s)]
        verify(set(chosen) == set(weights), "objective mismatch")
        supports = [covered(rows, ids) for ids in STATES]
        masks = tuple(solution_masks(supports, requirements))
        expectation = mean_solves(masks, range(len(STATES)))
        # One predetermined feasible comparison witness for strict certificates.
        ref_ids = Random(s + 10000).choice(STATES)
        ref = metrics(covered(rows, ref_ids))
        results = {}
        for name, w in weights.items():
            verify(set(chosen[name]) == set(SOLVERS), "selector mismatch")
            high, ties = optimum(w, supports)
            verify(tuple(chosen[name]["exact"]) == STATES[ties[0]], "incorrect optimum or tie break")
            ties_mean[name] += mean_solves(masks, ties) / len(SEEDS)
            for solver in SOLVERS:
                ids = tuple(chosen[name][solver])
                verify(budget(ids) == BUDGET and ids == tuple(sorted(ids)), "invalid selection")
                hit = covered(rows, ids)
                result = metrics(hit)
                gap = high - score(w, hit)
                verify(gap >= 0, "negative optimality gap")
                mass_win = compare(result["omega"], ref["omega"], eps) == 1
                joint_win = result["joint"][0] > ref["joint"][1]
                verify(not mass_win or result["eventual"] > ref["eventual"], "false mass win")
                verify(not joint_win or result["joint_final"] > ref["joint_final"], "false joint win")
                key = f"{name}/{solver}"
                results[key] = dict(**result, gap=gap, mass_win=mass_win,
                                    joint_win=joint_win, optima=len(ties))
                stats = summary.setdefault(key, dict(optimal=0, mean_gap=0, mean_solved=0,
                                                     above_random=0, mass_wins=0, joint_wins=0))
                stats["optimal"] += gap == 0
                stats["mean_gap"] += gap / len(SEEDS)
                stats["mean_solved"] += F(result["solved"], len(SEEDS))
                stats["above_random"] += result["solved"] > expectation
                stats["mass_wins"] += mass_win
                stats["joint_wins"] += joint_win
            a, b = (results[f"{name}/{solver}"] for solver in ("rco", "qubo_sa"))
            outcome = compare(a["omega"], b["omega"], eps)
            verify(not outcome or outcome * (a["eventual"] - b["eventual"]) > 0, "false ranking")
            pairwise[name][{1: "rco", -1: "qubo_sa", 0: "unresolved"}[outcome]] += 1
        rows_out.append(dict(seed=s, rows=rows, random_mean=expectation, reference=ref_ids,
                             reference_metrics=ref, results=results))

    return dict(study="TGR-OMEGA-01", budget_total_replay=BUDGET,
                horizon=T, ledger_verified_pending_rejected=[(sum(v), u, r) for v, u, r in history],
                words=WORDS, prefix_at_T=mass, utility_observed_total=[OBSERVED, TOTAL],
                utility_lower=lower, utility_upper=upper, utility_full=utility,
                heldout=len(tests), feasible=len(STATES), decisions=decisions, packs=rows_out,
                mean_random_solved=sum(row["random_mean"] for row in rows_out) / len(rows_out),
                mean_over_exact_ties=ties_mean, pairwise_prefix_mass=pairwise, summary=summary)


def encode(report):
    return json.dumps(report, default=str, sort_keys=True, indent=2) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    probes = tuple(calibration())
    if args.write:
        lower, _ = utility_bounds(probes[:OBSERVED], TOTAL)
        decisions = select(ledger(grammar(), T)[0], lower)
        report = audit(decisions, probes)
        RECEIPT.parent.mkdir(parents=True, exist_ok=True)
        RECEIPT.write_text(encode(report), encoding="utf-8", newline="\n")
    else:
        saved = RECEIPT.read_text(encoding="utf-8")
        report = audit(json.loads(saved)["decisions"], probes)
        verify(saved == encode(report), "receipt differs from recomputed values")
    print(f"{len(SEEDS)} packs, {report['feasible']} feasible choices per pack, "
          f"{report['heldout']} held-out rules, random mean {float(report['mean_random_solved']):.2f}")
    for key, row in report["summary"].items():
        print(f"{key:30} optimal {row['optimal']:2}  solved {float(row['mean_solved']):7.2f}  "
              f"above random {row['above_random']:2}  mass wins {row['mass_wins']:2}  "
              f"joint wins {row['joint_wins']:2}")


if __name__ == "__main__":
    main()
