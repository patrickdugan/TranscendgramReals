"""Adversarial information prices. Certify the entire half-line by rational inequalities."""

from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from math import log2

from omega_bounds import require
from omega_rate import log2_bounds
from omega_stop_witness import EPS, power_upper
from omega_stopping import P, Q, log_interval

SCALE = 10**15


@lru_cache(None)
def suffixes(remaining):
    if remaining == 1:
        return ((),)
    return ((),)+tuple(product(suffixes(remaining-1), repeat=2))


def durations(tree, b):
    if not tree:
        return (F(1),)
    row = [F(0)]
    for child, weight in zip(tree, (1-b, b), strict=True):
        for j, val in enumerate(durations(child, b), 1):
            if len(row) <= j:
                row.append(F(0))
            row[j] += weight*val
    return tuple(row)


@lru_cache(None)
def trees(g, arc=None):
    """Every deterministic first-block rule, including rules that stop immediately."""
    rows = []
    for rule in product(suffixes(g.n-1), repeat=2):
        l, h = (durations(rule, b)[1:] for b in g.passes)
        j = g.n-len(l)
        require(min(l[-1], h[-1])*j >= g.idle and sum(l) == sum(h) == 1,
                "insufficient probability of shortest final block")
        # Reserve idle/j probability on length j. The price cancels for all TV prices.
        def weights(v):
            if arc is not None:
                # For N=3 use a subinterval of the TV price range instead.
                require(g.n == 3 and 0 <= arc[0] <= arc[1] <= 1, "invalid pooled price arc")
                keep = 1-v[0]
                r = arc[0] if j == 1 else arc[1]
                return v[0]+r*(keep-g.idle)/2, (1-r)*(keep-g.idle)
            return tuple(x-(g.idle/j if i == len(v) else 0) for i, x in enumerate(v, 1))
        rows.append((weights(l), weights(h), sum(d*x for d, x in enumerate(h, 1))))
    require(len(rows) == {3: 4, 4: 25}[g.n], "missing binary tree")
    return tuple(rows)


@lru_cache(None)
def numeric(g, arc):
    return [(tuple(map(float, l)), tuple(map(float, h)), float(d)) for l, h, d in trees(g, arc)]


def proposal(g, t, arc):
    """Floating proposal for the probability of the favorable orientation."""
    poly = [0.]+[-log2(.6+.4*2**(-j*t)) for j in range(1, g.n)]
    lines = []
    for l, h, d in numeric(g, arc):
        def ev(v):
            return sum(r*poly[g.n-j] for j, r in enumerate(v, 1))
        base = ev(l)
        lines.append((base, ev(h)+d*t-base))
    lo, hi = 0., 1.
    for _ in range(50):
        y = (lo+hi)/2
        _, slope = max((u+y*v, v) for u, v in lines)
        if log2(1.5*y/(1-y))+slope > 0:
            hi = y
        else:
            lo = y
    return round(y*SCALE)


def divergence(y):
    return tuple(sum(v*log2_bounds(v/ref)[i] for v, ref in ((y, Q), (1-y, P)) if v)
                 for i in (0, 1))


@lru_cache(8192)
def prices(t):
    require(0 <= t <= 128, "price outside chart")
    if not t:
        return (F(0),)*4
    x = power_upper(-t)-EPS
    # For very large prices zero is also a safe lower bound.
    return (F(0),)+tuple(-log_interval(P+Q*max(x, 0)**i)[0] for i in range(1, 4))


def node(g, t, ticket, arc=None):
    """Upper bound at one price, using the same channel on every private history."""
    y = F(ticket, SCALE)
    require(0 <= y <= 1, "invalid channel")
    poly = prices(t)
    best = F(0)
    for l, h, d in trees(g, arc):
        # A negative coefficient only occurs for a singleton that is never played.
        def term(j, a, b):
            w = (1-y)*a+y*b
            if w < 0:
                require(g.n == 3 and j == 2 and a == b, "unexpected negative coefficient")
                return w*(-log_interval(P+Q*power_upper(-t))[1])
            return w*poly[g.n-j]
        val = y*d*t+sum(term(j, a, b) for j, (a, b) in enumerate(zip(l, h, strict=True), 1))
        best = max(best, val)
    return max(poly[g.n-1], divergence(y)[1]+best)


def allowance(n, step, change):
    # Chord plus a uniform curvature bound, also valid across switches of the best tree.
    return (n-1)**2*step**2/32+n*abs(change)*step/4


def cover(g, intercept, slope, end=None, supplied=None, arc=None):
    """Prove H(t) <= intercept + slope*t. Store only the accepted mesh and tickets."""
    if end is None:
        end = F(1)
        while intercept+slope*end < -2*log2_bounds(P)[0]:
            end *= 2
            require(end <= 128, "tail too long")
    rows = []

    def value(t, ticket):
        return node(g, t, ticket, arc)-intercept-slope*t

    def ok(a, b):
        return max(a[2], b[2])+allowance(g.n, b[0]-a[0], F(a[1]-b[1], SCALE)) <= 0

    if supplied is not None:
        last = None
        for key, ticket in supplied:
            t = F(key)
            require(type(ticket) is int and (0 <= t <= end), "invalid mesh")
            point = (t, ticket, value(t, ticket))
            require(t == 0 if last is None else (t > last[0] and ok(last, point)),
                    "price cell not certified")
            last = point
        require(last is not None and last[0] == end, "incomplete price range")
        return supplied

    def at(t):
        j = proposal(g, float(t), arc)
        val = value(t, j)
        require(val <= 0, f"price {float(t)} beats candidate by {float(val)}")
        return t, j, val

    def split(a, b):
        if ok(a, b):
            rows.append(b[:2])
            return
        require(b[0]-a[0] > F(1, 1 << 42), "mesh too deep")
        c = at((a[0]+b[0])/2)
        split(a, c)
        split(c, b)

    start = at(F(0))
    rows.append(start[:2])
    split(start, at(end))
    return rows
