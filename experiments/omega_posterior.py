"""OMEGA-08. Exact posterior best response over language mixtures and a TV ball."""

from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations
from math import lcm

from omega_bounds import dot, rational, require, tv
from omega_grammar import TESTS, WORDS, choices
from omega_phase import deployment, optimum
from omega_transfer import FOLLOW, rates

# The OMEGA-03 continuation kernel at s=3/4 in units of 1/32.
START = tuple(WORDS.index(w[:1] if i < 40 else w[:2]) for i, w in enumerate(TESTS))
KERNEL = (8,)*40+(6,)*20+(1,)*40


def conditional(d):
    out = [0]*len(WORDS)
    for i, k, v in zip(START, KERNEL, d, strict=True):
        out[i] += k*v
    return tuple(out)


def minimum(family, costs):
    """Minimize the conditional numerator divided by total mass, before /32."""
    best = None
    for h, p, m in family.bases:
        base = (p,)*10+(m,)*5
        n, z = max(costs), 1
        while True:
            hi = tuple(c*z < n for c in costs)
            raw = tuple(x*family.factor if flag else x for x, flag in zip(base, hi))
            value, mass = sum(c*x for c, x in zip(costs, raw)), sum(raw)
            if value*z == n*mass:
                break
            require(value*z < n*mass, "support ratio increased")
            n, z = value, mass
        if best is None or value*best[1] < best[0]*mass:
            best = value, mass, h, hi, raw
    value, mass, h, hi, raw = best
    shifts = tuple(-family.shorten if flag else family.extend for flag in hi)
    return F(value, 32*mass), (h, shifts, raw)


def source(code):
    raw = code[2]
    z = 32*sum(raw)
    return tuple(F(k*raw[i], z) for k, i in zip(KERNEL, START))


def lower_envelope(d, levels, laws, rho):
    """Maximize the minimum clipped payoff over a finite set of exposed laws."""
    best = None
    for lo, hi in zip(levels, levels[1:]):
        # Each law gives a line intercept + t * slope on this level interval.
        lines = []
        for p in laws:
            low = [(x, y) for x, y in zip(p, d) if y <= lo]
            lines.append((sum(x*y for x, y in low), 1-sum(x for x, _ in low)))
        points = [lo, hi]
        for (b, m), (a, n) in combinations(lines, 2):
            if m != n:
                t = (b-a)/(n-m)
                if lo < t < hi:
                    points.append(t)
        for t in points:
            v = min(b+m*t for b, m in lines)-rho*(t-levels[0])
            if best is None or v > best[0]:
                best = v, t
    return best


def weights_at(d, t, laws, rho):
    """At a maximizing cutoff, one law or two tied laws bracket the TV budget."""
    values = [dot(p, [min(x, t) for x in d]) for p in laws]
    target = min(values)
    before = after = None
    for i, (p, v) in enumerate(zip(laws, values)):
        if v != target:
            continue
        above = sum((x for x, y in zip(p, d) if y > t), F(0))
        at_least = sum((x for x, y in zip(p, d) if y >= t), F(0))
        if above <= rho <= at_least:
            return [(F(1), i)]
        if above > rho:
            before = above, i
        if at_least < rho:
            after = above, i
    require(before is not None and after is not None, "no bracketing mixture")
    w = (rho-after[0])/(before[0]-after[0])
    return [(w, before[1]), (1-w, after[1])]


def separate(family, d, rho, initial=None):
    """Return an exact lower bound and attaining source mixture for integer d."""
    rho = rational(rho)
    require(0 <= rho <= 1 and len(d) == len(TESTS) and all(type(x) is int for x in d),
            "invalid payoff or TV radius")
    val, code = initial if initial is not None else minimum(family, conditional(d))
    levels = sorted(set(d))
    laws, codes = [source(code)], [code]
    # If enough top probability is present, the ordinary range bound is sharp.
    if len(levels) == 1 or sum(x for x, y in zip(laws[0], d) if y == levels[-1]) >= rho:
        return val-rho*(levels[-1]-levels[0]), levels[-1], [(F(1), code)]
    while True:
        upper, t = lower_envelope(d, levels, laws, rho)
        t = F(t)
        clipped = [min(x*t.denominator, t.numerator) for x in d]
        value, code = minimum(family, conditional(clipped))
        lower = value/t.denominator-rho*(t-levels[0])
        if lower == upper:
            mix = weights_at(d, t, laws, rho)
            return lower, t, [(w, codes[i]) for w, i in mix]
        require(lower < upper and code not in codes, "posterior bounds did not close")
        laws.append(source(code))
        codes.append(code)


def materialize(family, d, rho, response):
    """Construct a complete task law and check equality to the clipping dual."""
    price, cutoff, mixture = response
    p = [F(0)]*len(d)
    sources = []
    for weight, (h, edits, raw) in mixture:
        ref = deployment(family.realize(h, edits), FOLLOW)
        require(ref == source((h, edits, raw)), "bad source")
        p = [v+weight*x for v, x in zip(p, ref)]
        sources.append(dict(header=h, shifts=edits, weight=weight))
    q = list(p)
    dest = d.index(min(d))
    moves, left = [], rho
    for i in sorted(range(len(q)), key=d.__getitem__, reverse=True):
        if not left or d[i] == d[dest]:
            break
        amount = min(q[i], left)
        if amount:
            moves.append((i, dest, amount))
            q[i] -= amount
            q[dest] += amount
            left -= amount
    require(min(q) >= 0 and sum(q) == 1 and tv(p, q) <= rho and dot(q, d) == price,
            "posterior upper witness failed")
    return tuple(q), dict(sources=sources, moves=moves, cutoff=cutoff)


@lru_cache(None)
def baselines(layout):
    return tuple((b, rates(b, FOLLOW)) for b in optimum(choices(layout), 0))


def payoff(prob, den, b):
    return tuple(x-den*((b.solved >> j) & 1) for j, x in enumerate(prob))


@lru_cache(8192)
def respond(family, layout, rho, prob, den):
    """Best primitive comparator and law for posterior success prob / den.

    Comparator search prunes only via a valid nominal-minus-range bound.
    """
    require(type(den) is int and den > 0 and len(prob) == len(TESTS) and
            all(type(x) is int and 0 <= x <= den for x in prob), "invalid posterior")
    avg = conditional(prob)
    order = []
    for b, costs in baselines(layout):
        c = tuple(x-den*y for x, y in zip(avg, costs))
        val, code = minimum(family, c)
        order.append((val-2*den*rho, b, val, code))
    best = None
    for bound, b, val, code in sorted(order, key=lambda item: item[0]):
        if best is not None and bound >= best[0]:
            break
        d = payoff(prob, den, b)
        lower = val-(max(d)-min(d))*rho
        if best is not None and lower >= best[0]:
            continue
        candidate = separate(family, d, rho, (val, code))
        if best is None or candidate[0] < best[0]:
            best = candidate[0], b, d, candidate
    score, b, d, result = best
    q, proof = materialize(family, d, rho, result)
    proof["cutoff"] = F(proof["cutoff"], den)
    proof.update(primitive=b.ids, value=score/den)
    scale = lcm(*(x.denominator for x in q))
    raw = tuple(int(x*scale) for x in q)
    cost = sum(x for j, x in enumerate(raw) if b.solved >> j & 1)
    return raw, scale, cost, proof
