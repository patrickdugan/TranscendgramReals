"""Pure semantic decision game and a separate private randomized policy certificate."""

from fractions import Fraction as F
from functools import lru_cache

from omega_ambiguity import (Line, active, at, combine, cutoff, decision_groups,
                             pair_curve, pair_witness)
from omega_bounds import dot, require, tv
from omega_grammar import TESTS, choices, panel_counts
from omega_phase import deployment, optimum, values
from omega_recode import selected, supports
from omega_reference import compile_prior, coverage_error, normalize
from omega_transfer import FOLLOW, RADIUS, rates


def joint_prior(family, center):
    """A single positive prior for both layouts at the declared design radius."""
    prior = center["prior"]
    p, m = prior[0], prior[-1]
    if m > 2*p:
        # Mix L0 and C0 symmetrically. The missing macro is composable from
        # L0 and the hub R0. The runner-up all-macro ring then trails by p.
        raw = list(prior)
        raw[0] = raw[10] = (p+m)/2
        q = tuple(raw)
    else:
        # Broad family. Expose a best same-row curriculum on each layout.
        q = normalize([4, 4, 4, 3]+[1]*11)
    margins = {}
    for layout in ("individual", "ring"):
        scores = sorted((sum(q[j] for j in js) for js in supports(layout).values()), reverse=True)
        margins[layout] = scores[0]-scores[1]
        require(margins[layout] > 0, "ambiguous proposed prior")
    if m > 2*p:
        require(margins["ring"] == p and tv(q, prior) == (m-p)/2, "wrong TV tilt")
    return dict(**compile_prior(q), error=coverage_error(family, q),
                distance=tv(q, prior), margins=margins)


@lru_cache(None)
def maximal(layout):
    classes = {a.classes for a in choices(layout)}
    return {s for s in classes if not any(s < other for other in classes)}


def label(curve, a):
    return [Line(r.end, r.slope, r.intercept, (a, r.owner)) for r in curve]


def targeted(layout, a):
    """A full-support rational prior exposing one inclusion-maximal support."""
    require(a.classes in maximal(layout), "dominated support")
    js = supports(layout)[a]
    raw = [16 if i in js else 1 for i in range(15)]
    require(all(b.classes == a.classes for b in selected(layout, raw)), "not exposed")
    return normalize(raw)


def first_departure(best, policy):
    """Right endpoint of the first interval of equality, or zero if unequal at 0."""
    previous = F(0)
    for x in sorted({r.end for r in best+policy} | {F(0)}):
        gap = at(best, x)-at(policy, x)
        require(gap >= 0, "better feasible policy")
        if gap:
            return previous
        previous = x
    return F(1)


def game(family, layout, priors):
    """Continuous minimax curves. Controls are fixed before the source is chosen."""
    winners = {name: set(selected(layout, q)) for name, q in priors.items()}
    policies = {name: [] for name in winners}
    best, actions = [], []
    curves = {}
    for keys, group in decision_groups(layout):
        row = []
        for k in keys:
            if k not in curves:
                curves[k] = pair_curve(family, k)
            row = combine(row, curves[k])
        feasible = [a for a in group if a.classes in maximal(layout)]
        if feasible:
            action = label(row, feasible[0])
            best = combine(best, action, maximize=True)
            actions.append((len(feasible), action))
        for name, options in winners.items():
            representative = next((a for a in group if a in options), None)
            if representative:
                policies[name] = combine(policies[name], label(row, representative))
    return best, actions, policies


def witness(family, layout, rows, rho):
    a, key = active(rows, rho).owner
    result = pair_witness(family, layout, a, key, rho)
    require(at(rows, rho) == result["shifted"], "game payoff mismatch")
    return result


def serialize(rows):
    return [dict(end=r.end, intercept=r.intercept, slope=r.slope, omega=r.owner[0].ids)
            for r in rows]


def report_game(family, layout, priors):
    best, actions, policies = game(family, layout, priors)
    require(first_departure(best, policies["joint"]) == 1, "joint prior loses at some radius")
    rows = {}
    for name, lines in dict(minimax=best, **policies).items():
        limit = cutoff(lines)
        rows[name] = dict(nominal=at(lines, 0), first_nonpositive=limit,
                          optimal_through=first_departure(best, lines),
                          optimal_at_zero=at(lines, 0) == at(best, 0), curve=serialize(lines),
                          sample=witness(family, layout, lines, RADIUS),
                          boundary=witness(family, layout, lines, limit))
    # Each row is a feasible nature response to one entire equivalent group.
    responses = [dict(members=n, response=witness(family, layout, lines, RADIUS))
                 for n, lines in actions]
    require(max(x["response"]["shifted"] for x in responses) == at(best, RADIUS),
            "minimax upper mismatch")
    return dict(layout=layout, maximal_supports=len(maximal(layout)), groups=len(actions),
                responses=responses, policies=rows)


def private_draw(family):
    """Exact interval for an adversary observing the policy but not its draw.

    The individual 8:1 and 16:1 family with ±1 recoding has least ratio 2.
    Mix uniformly over the five four-macro curricula. Prove matching upper
    bounds against every randomized curriculum by a symmetric nature response.
    """
    require(family.headers == (2, 3) and family.factor == 4, "wrong game")
    opts = choices("individual")
    all_macro = optimum(opts, 8)
    primitive = optimum(opts, 0)
    straight = [b for b in primitive if panel_counts(b.solved)[0] == 12]
    require(len(all_macro) == 5 and len(straight) == 10, "symmetry")
    policy = tuple(F(sum((a.solved >> i) & 1 for a in all_macro), len(all_macro))
                   for i in range(len(TESTS)))
    require(policy == (F(0),)*40+(F(3, 5),)*20+(F(0),)*40, "wrong mixture")
    gap, width = F(3, 40), F(8, 5)
    crossing = gap/width
    shifts = (-family.shorten,)*10+(family.extend,)*5
    source = deployment(family.realize(2, shifts), FOLLOW)
    base = values(opts, source)
    # Centered coefficients prove the lower bound at every language.
    for b in primitive:
        c = tuple((F(9, 20) if i >= 10 else F(0))-F(v, 32)
                  for i, v in enumerate(rates(b, FOLLOW)))
        require(max(c[:10]) <= gap <= min(c[10:]), "coefficient sign")
        require(dot(c, (1,)*10+(2,)*5) >= 20*gap, "adverse corner")
    # Each response moves mass uniformly off all 20 joins onto a straight
    # comparator's twelve wins. Average over its ten possible orientations.
    receipts = []
    for rho in (F(0), RADIUS, crossing):
        laws = []
        for b in straight:
            q = tuple(v - (rho/20 if 40 <= i < 60 else 0)
                      + (rho/12 if b.solved >> i & 1 else 0) for i, v in enumerate(source))
            require(tv(q, source) == rho and min(q) >= 0 and sum(q) == 1, "invalid law")
            require(dot(policy, q)-base[b]-rho == gap-width*rho, "mixture payoff")
            laws.append(q)
        average = tuple(sum(col)/len(laws) for col in zip(*laws))
        scores = values(opts, average)
        upper = max(scores.values())-base[straight[0]]-rho
        require(upper == gap-width*rho, "private game dual failed")
        receipts.append(dict(radius=rho, value=upper))
    return dict(omega=[a.ids for a in all_macro], primitive=[b.ids for b in straight],
                shifts=shifts, header=2, first_nonpositive=crossing, samples=receipts)
