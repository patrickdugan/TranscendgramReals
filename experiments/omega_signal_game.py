"""OMEGA-08. Symmetry reduction, exact zero-sum game and record disclosure."""

from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, permutations
from math import comb, lcm

from omega_bounds import dot, rational, require
from omega_decision import maximal
from omega_grammar import N, TESTS, choices
from omega_posterior import respond


@lru_cache(None)
def symmetries(layout):
    if layout == "individual":
        return tuple(tuple(p[i % N]+N*((i//N)^swap) for i in range(2*N)) +
                     tuple(2*N+p[i] for i in range(N))
                     for swap in (0, 1) for p in permutations(range(N)))
    require(layout == "ring", "unknown layout")
    return (tuple(range(2*N)), tuple((-i) % N for i in range(N))+
            tuple(N+(-i-1) % N for i in range(N)))


def orbit(layout, ids):
    return tuple(sorted({tuple(sorted(g[i] for i in ids)) for g in symmetries(layout)}))


@lru_cache(None)
def actions(layout):
    """Every attainable record set, retaining distinct ties with the same support."""
    by_id = {x.ids: x for x in choices(layout) if x.classes in maximal(layout)}
    out = []
    while by_id:
        block = orbit(layout, min(by_id))
        out.append(tuple(by_id.pop(key) for key in block))
    return tuple(out)


@dataclass(frozen=True)
class Entry:
    row: int
    mass: F  # probability that the observed signal is in this orbit
    count: int
    hits: tuple  # nonzero (task, multiplicity) for this representative signal


@lru_cache(None)
def signals(layout, k):
    blocks = actions(layout)
    n = len(blocks[0][0].ids)
    require(type(k) is int and 0 <= k <= n, "bad disclosure size")
    observed = {s for block in blocks for a in block for s in combinations(a.ids, k)}
    result = []
    mass = [F(0)]*len(blocks)
    while observed:
        s = min(observed)
        copies = orbit(layout, s)
        observed.difference_update(copies)
        entries = []
        for row, block in enumerate(blocks):
            masks = [a.solved for a in block if all(i in a.ids for i in s)]
            if masks:
                hits = [sum((m >> j) & 1 for m in masks) for j in range(len(TESTS))]
                prob = F(len(copies)*len(masks), comb(n, k)*len(block))
                mass[row] += prob
                entries.append(Entry(row, prob, len(masks),
                                     tuple((j, x) for j, x in enumerate(hits) if x)))
        result.append((s, tuple(entries)))
    require(all(x == 1 for x in mass), "incomplete signal channel")
    return tuple(result)


def posterior(entries, mix):
    """Integer vector for success conditional on one representative signal."""
    weights = [mix[e.row]*e.mass for e in entries]
    total = sum(weights)
    if total == 0:
        # Off the equilibrium path any feasible response can be used.
        weights = [e.mass for e in entries]
        total = sum(weights)
    factors = [w/(total*e.count) for e, w in zip(entries, weights)]
    den = lcm(*(f.denominator for f in factors))
    counts = [0]*len(TESTS)
    for e, f in zip(entries, factors):
        if f:
            scale = int(f*den)
            for j, x in e.hits:
                counts[j] += x*scale
    return tuple(counts), den


def column(layout, k, family, rho, mix):
    """One response for each signal orbit. Average over its relabelings."""
    result = [F(0)]*len(mix)
    proof = []
    lower = F(0)
    for label, entries in signals(layout, k):
        hits, den = posterior(entries, mix)
        q, z, cost, answer = respond(family, layout, rho, hits, den)
        for e in entries:
            raw = sum(q[j]*x for j, x in e.hits)
            result[e.row] += e.mass*(F(raw, e.count*z)-F(cost, z))
        prob = sum(mix[e.row]*e.mass for e in entries)
        lower += prob*answer["value"]
        proof.append((label, answer))
    require(dot(mix, result) == lower, "posterior accounting")
    return tuple(result), tuple(proof)


def matrix_game(columns):
    """Exact primal/dual strategies by a positive-payoff packing simplex.

    Columns minimize, rows maximize. Use the +2 shift so every entry is positive.
    """
    n, m = len(columns[0]), len(columns)
    mat = [[F(col[i])+2 for col in columns]+[F(j == i) for j in range(n)]+[F(1)]
           for i in range(n)]
    mat.append([F(-1)]*m+[F(0)]*(n+1))
    basis = list(range(m, m+n))
    while True:
        j = next((j for j, x in enumerate(mat[-1][:-1]) if x < 0), None)
        if j is None:
            break
        i = min((i for i in range(n) if mat[i][j] > 0),
                key=lambda i: (mat[i][-1]/mat[i][j], basis[i]))
        pivot = mat[i][j]
        mat[i] = [x/pivot for x in mat[i]]
        support = [(b, x) for b, x in enumerate(mat[i]) if x]
        for r, row in enumerate(mat):
            if r != i and row[j]:
                scale = row[j]
                for b, x in support:
                    row[b] -= scale*x
        basis[i] = j
    z = mat[-1][-1]
    x = tuple(v/z for v in mat[-1][m:-1])
    y = [F(0)]*m
    for i, j in enumerate(basis):
        if j < m:
            y[j] = mat[i][-1]/z
    v = 1/z-2
    require(min(x) >= 0 and min(y) >= 0 and sum(x) == sum(y) == 1, "invalid strategies")
    require(min(dot(x, c) for c in columns) == v == max(dot(y, r) for r in zip(*columns)),
            "finite game duality")
    return x, tuple(y), v


@lru_cache(None)
def public(layout, family, rho):
    n = len(actions(layout))
    k = len(actions(layout)[0][0].ids)
    return column(layout, k, family, rho, (F(1, n),)*n)


def disclosure(layout, k, family, rho, reveal=F(0)):
    """Sample k records, or reveal all instead with independent probability reveal."""
    rho, reveal = rational(rho), rational(reveal)
    require(0 <= rho <= 1 and 0 <= reveal <= 1, "invalid game parameters")
    blocks = actions(layout)
    full, seen = public(layout, family, rho)
    highest = max(full)
    initial = tuple(F(int(v == highest), full.count(highest)) for v in full)
    require(type(k) is int and 0 <= k <= len(blocks[0][0].ids), "bad disclosure size")
    if k == len(blocks[0][0].ids):
        return dict(value=highest, mix=initial, dual=((F(1), seen),), proof=seen,
                    public=highest, hidden=highest, iterations=1)
    if reveal == 1:
        response, proof = column(layout, k, family, rho, initial)
        return dict(value=highest, mix=initial, dual=(), proof=proof,
                    public=highest, hidden=dot(initial, response), iterations=1)
    cols, plans = [], []
    mix = initial
    while True:
        response, plan = column(layout, k, family, rho, mix)
        payoffs = tuple((1-reveal)*v+reveal*p for v, p in zip(response, full))
        lower = dot(mix, payoffs)
        if cols and lower == upper:
            break
        require(payoffs not in cols, "repeated violating response")
        cols.append(payoffs)
        plans.append(plan)
        mix, y, upper = matrix_game(cols)
    dual = tuple((weight, plan) for weight, plan in zip(y, plans) if weight)
    return dict(value=lower, mix=mix, dual=dual, proof=plan,
                public=dot(mix, full), hidden=dot(mix, response), iterations=len(cols))
