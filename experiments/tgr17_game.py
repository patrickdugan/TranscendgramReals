"""Exact minimax spacing for heterogeneous semantic payoff intervals."""
from bisect import bisect_right
from fractions import Fraction as F
from itertools import accumulate

from omega_bounds import require
from tgr16_game import center, dot, lower, tie_mean


def curve(weights):
    require(weights and min(weights) >= 0 and sum(weights) > 0, "invalid mass")
    return list(accumulate(center(sorted(map(F, weights), reverse=True)), initial=F(0)))


def slopes(c):
    return [b-a for a, b in zip(c, c[1:])]


def envelopes(d):
    """Pointwise sharp concentration bounds with fixed mass, extrema, TV and peak index."""
    n = len(d)
    require(sorted(d, reverse=True) == d and sum(d) == 0 and n > 1, "bad deviations")
    y = list(accumulate(d, initial=F(0)))
    h = max(y)
    peak = y.index(h)
    cap = [min(i*d[0], (n-i)*-d[-1], h) for i in range(n+1)]
    knots = sorted({0, 1, peak, n-1, n})
    chord = [F(0)]
    for i, j in zip(knots, knots[1:]):
        chord.extend(y[i]+F(k-i, j-i)*(y[j]-y[i]) for k in range(i+1, j+1))
    require(all(a <= b <= c for a, b, c in zip(chord, y, cap)), "envelope")
    return slopes(chord), slopes(cap)


def shapes(zeta):
    """Keep the block mass and total variation from uniform fixed for all controls."""
    z = sorted(zeta, reverse=True)
    n = len(z)
    require(n >= 2 and min(z) > 0, "empty or singleton group")
    avg = sum(z, F(0))/n
    d = center(z)
    tv = sum(max(0, x) for x in d)
    low, high = envelopes(d)
    result = dict(zeta=z, chord=[avg+x for x in low], cap=[avg+x for x in high])
    for name, raw in (
        ("linear", [n-i for i in range(n)]),
        ("geometric", [F(n-1, n)**i for i in range(n)]),
        ("rank_reciprocal", [F(n, n+i) for i in range(n)]),
    ):
        v = center(raw)
        factor = tv/sum(x for x in v if x > 0)
        result[name] = [avg+factor*x for x in v]
    for name, w in result.items():
        require(w == sorted(w, reverse=True) and min(w) > 0 and sum(w) == sum(z)
                and max(curve(w)) == tv, "unmatched or infeasible "+name)
        if name in ("chord", "cap"):
            require((min(w), max(w)) == (min(z), max(z)), "changed extremes")
    return result


def thresholds(prefix, lo, hi):
    """Exact value via a layer integral and an attaining least-favorable utility."""
    l, h = sorted(lo), sorted(hi)
    ends = sorted(set(l+h))
    total = F(0)
    level = ends[0]
    switched = False
    for a, b in zip(ends, ends[1:]):
        left = prefix[len(l)-bisect_right(l, a)]
        right = prefix[len(h)-bisect_right(h, a)]
        total += (b-a)*min(left, right)
        if left < right:
            switched = True
        if right < left:
            require(not switched, "crossing order")
            level = b
    return total, [max(x, min(level, y)) for x, y in zip(lo, hi)], level


def solve(weights, lo, hi):
    """Private permutation mixture, with a constructive lower and upper certificate."""
    require(len(weights) == len(lo) == len(hi) and all(0 <= x <= y <= 1
            for x, y in zip(lo, hi)), "invalid calibration interval")
    n = len(weights)
    c = curve(weights)
    d = slopes(c)
    a = sorted(range(n), key=lo.__getitem__, reverse=True)
    b = sorted(range(n), key=hi.__getitem__)
    plus, minus = [F(0)]*n, [F(0)]*n
    i, j = 0, n-1
    while i < j and d[i] > 0 > d[j] and lo[a[i]] > hi[b[n-1-j]]:
        k = n-1-j
        step = min(d[i]-plus[i], -d[j]-minus[k])
        plus[i] += step
        minus[k] += step
        if plus[i] == d[i]:
            i += 1
        if minus[k] == -d[j]:
            j -= 1
    u, v = tie_mean(plus, [lo[k] for k in a]), tie_mean(minus, [hi[k] for k in b])
    x = [F(0)]*n
    for k in range(n):
        x[a[k]] += u[k]
        x[b[k]] -= v[k]
    value, adversary, level = thresholds(c, lo, hi)
    require(sum(x) == 0 and all(y <= z for y, z in
            zip(accumulate(sorted(x, reverse=True)), c[1:])), "infeasible policy")
    require(all(l <= q <= h for q, l, h in zip(adversary, lo, hi)) and
            lower(x, lo, hi) == value == dot(d, sorted(adversary, reverse=True)),
            "certificate gap")
    return dict(value=value, level=level, used=sum(plus), policy=x, adversary=adversary)


def worst_gap(w, v, radius=F(0)):
    """Sharp signed one-sided maximum over common-radius score boxes."""
    require(len(w) == len(v) and sum(w) == sum(v) and 0 <= radius <= 1, "bad comparison")
    return max(0, 1-2*radius)*max(a-b for a, b in zip(curve(w), curve(v)))


def tv_range(weights, lo, hi):
    """Sharp value range with only the mass and TV fixed. No endpoint constraints."""
    n = len(weights)
    mu = sum(weights, F(0))/n
    t = max(curve(weights))
    require(n >= 2 and len(lo) == len(hi) == n, "invalid block")
    up = [F(0)]+[min(t, (n-k)*mu) for k in range(1,n+1)]
    high = thresholds(up, lo, hi)[0]
    # For peak r the lower curve is the triangle through (0,0),(r,t),(n,0).
    l, h = sorted(lo), sorted(hi)
    ends = sorted(set(l+h))
    cuts = [(b-a, n-bisect_right(l, a), n-bisect_right(h, a))
            for a,b in zip(ends, ends[1:])]
    def triangle(r):
        return t*sum((width*min(F(i,r), F(n-j,n-r)) for width,i,j in cuts), F(0))
    low, peak = min((triangle(r), r) for r in range(1,n) if (n-r)*mu >= t)
    for c, target in ((up, high), ([t*min(F(k,peak),F(n-k,n-peak))
                                    for k in range(n+1)], low)):
        w = [mu+x for x in slopes(c)]
        require(curve(w) == c and max(c) == t and thresholds(c,lo,hi)[0] == target,
                "invalid TV extremizer")
    return dict(lower=low, upper=high, lower_peak=peak)
