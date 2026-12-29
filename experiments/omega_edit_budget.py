"""Exact global count-edit frontiers for individual records in OMEGA-05."""

from fractions import Fraction as F
from functools import lru_cache

from omega_bounds import dot, require
from omega_grammar import N, WORDS, choices
from omega_phase import deployment, optimum, signs
from omega_recode import selected
from omega_transfer import FOLLOW, RADIUS, rates, transport

SCALE = 2*(N-1)*FOLLOW.denominator


@lru_cache(None)
def signatures():
    """Only coordinates with the same role, length and payoff are exchangeable."""
    options = choices("individual")
    primitive = [(b, rates(b, FOLLOW)) for b in optimum(options, 0)]
    groups = {}
    for a in options:
        types = tuple((i in a.ids, i >= 2*N) for i in range(len(WORDS)))
        av = rates(a, FOLLOW)
        for b, bv in primitive:
            key = tuple(sorted((role, u-v) for role, u, v in zip(types, av, bv)))
            if key not in groups:
                order = tuple(sorted(range(len(WORDS)), key=lambda i: (types[i], av[i]-bv[i])))
                groups[key] = (a, b, order)
    return groups


def endpoints(lang, role, t, unique):
    """For each count retain the least and greatest allowable mass at a cutoff."""
    covered, macro = role
    factor = lang.base[-1 if macro else 0]

    def allowed(x):
        if covered:
            return x >= t
        return x < t if unique else x <= t

    out = []
    for count, edits in lang.by_count.items():
        masses = [u for u in edits if allowed(u*factor)]
        if masses:
            out.append((abs(count-2), min(masses)*factor, max(masses)*factor))
    return tuple(out)


@lru_cache(None)
def regions(lang, unique, limit):
    """Discard only infeasible cutoffs or those already over the count budget."""
    out = []
    for t in sorted(set(lang.levels(0)+lang.levels(-1))):
        slots = {(s, m): endpoints(lang, (s, m), t, unique)
                 for s in (False, True) for m in (False, True)}
        required = {role: min((e for e, _, _ in vals), default=limit+1)
                    for role, vals in slots.items()}
        for key, representative in signatures().items():
            if sum(required[role] for role, _ in key) <= limit:
                out.append((key, slots, representative))
    require(out, "no feasible optimizer")
    return out


def minimize_linear(cases, budget, v):
    """Minimize sum_i (c_i - v) x_i. Integer payoffs scaled by SCALE.

    Ignoring Kraft is safe for the lower bound. The final optimizer must fit.
    """
    best = None
    for key, slots, representative in cases:
        states = {0: (0, 0, ())}
        for role, c in key:
            coefficient = c*v.denominator-v.numerator
            nxt = {}
            for cost, lo, hi in slots[role]:
                x = hi if coefficient < 0 else lo
                for used, (value, mass, path) in states.items():
                    e = used+cost
                    if e <= budget:
                        candidate = value+coefficient*x, mass+x, path+(x,)
                        if e not in nxt or candidate < nxt[e]:
                            nxt[e] = candidate
            states = nxt
            if not states:
                break
        if states:
            result = min(states.values())
            if best is None or result < best[0]:
                best = result, representative
    require(best is not None, "no budget-feasible optimizer")
    (value, mass, path), (a, b, order) = best
    raw = [0]*len(WORDS)
    for i, x in zip(order, path, strict=True):
        raw[i] = x
    # The preferred spelling of each mass never costs more than the DP choice.
    return v+F(value, mass*v.denominator), a, b, tuple(raw)


def constrained(lang, budget, unique=False):
    """Worst coupled transfer gap with a global count budget and free recoding."""
    require(type(budget) is int and budget >= 0, "bad edit budget")
    cases = regions(lang, unique, budget)
    v = F(SCALE)
    while True:
        new, a, b, raw = minimize_linear(cases, budget, v)
        if new == v:
            break
        require(new < v, "nondecreasing ratio")
        v = new
    _, edits = lang.materialize(raw)
    cost = sum(abs(len(ds)-2) for ds in edits)
    winners = selected("individual", raw)
    require(cost <= budget and a in winners, "invalid optimizer or count budget")
    require(not unique or len(winners) == 1, "tied optimizer")
    d, p = signs(a, b), deployment(raw, FOLLOW)
    gap = v/SCALE
    require(dot(p, d) == gap, "wrong payoff")
    first = transport(p, d, max(F(0), gap/2))
    sample = transport(p, d, RADIUS)
    require(first["shifted"] == min(F(0), gap), "cutoff not attained")
    require(sample["shifted"] == gap-2*RADIUS, "radius needs further optimization")
    return dict(budget=budget, unique=unique, cost=cost, gap=gap, omega=a.ids,
                primitive=b.ids, winners=len(winners), edits=edits, kraft=F(sum(raw), lang.cap),
                first_nonpositive=first, at_radius=sample)
