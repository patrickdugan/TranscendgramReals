"""Sharp transfer under mixtures of normalized languages followed by one TV shift."""

from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache

from omega_bounds import dot, require
from omega_grammar import TESTS, choices
from omega_phase import deployment, optimum, signs
from omega_transfer import FOLLOW, conditional, transport

UNIT = 8*FOLLOW.denominator


def coefficients(a, b):
    w = conditional(a.solved & ~b.solved, FOLLOW)
    l = conditional(b.solved & ~a.solved, FOLLOW)
    return tuple(zip(w, l))


def signature(a, b):
    c = coefficients(a, b)
    return tuple(sorted(c[:10])+sorted(c[10:]))


@dataclass(frozen=True)
class Point:
    win: F
    loss: F
    header: int
    shifts: tuple


def price(family, key, t):
    """Minimize t*win-loss exactly over the discrete recodings of every base."""
    coeffs = tuple(t.numerator*w-t.denominator*l for w, l in key)
    best = None
    for h, p, m in family.bases:
        base = (p,)*10+(m,)*5
        num, den = max(coeffs), 1
        while True:
            high = tuple(c*den < num for c in coeffs)
            x = tuple(u*family.factor if flag else u for u, flag in zip(base, high))
            n, z = sum(u*c for u, c in zip(x, coeffs)), sum(x)
            if n*den == num*z:
                break
            require(n*den < num*z, "nondecreasing oracle")
            num, den = n, z
        if best is None or n*best[1] < best[0]*z:
            best = n, z, x, h, high
    n, z, x, h, high = best
    w = F(sum(u*a for u, (a, _) in zip(x, key)), UNIT*z)
    l = F(sum(u*b for u, (_, b) in zip(x, key)), UNIT*z)
    require(t*w-l == F(n, t.denominator*UNIT*z), "support mismatch")
    return Point(w, l, h, tuple(-family.shorten if f else family.extend for f in high))


@lru_cache(None)
def hull(family, key):
    """Upper concave boundary exposed by slopes in [0,1], in increasing win order."""
    first, last = price(family, key, F(1)), price(family, key, F(0))
    if first.win == last.win:
        require(first.loss == last.loss, "inconsistent endpoints")
        return (first,)

    def refine(left, right):
        slope = (right.loss-left.loss)/(right.win-left.win)
        require(0 <= slope <= 1, "invalid support slope")
        mid = price(family, key, slope)
        old = slope*left.win-left.loss
        new = slope*mid.win-mid.loss
        if new == old:
            return [left]
        require(new < old and left.win < mid.win < right.win, "invalid exposed point")
        return refine(left, mid)+refine(mid, right)

    return tuple(refine(first, last)+[last])


@dataclass(frozen=True)
class Line:
    end: F
    slope: F
    intercept: F
    owner: object

    def value(self, rho):
        return self.slope*rho+self.intercept


def append(rows, end, slope, intercept, owner):
    if end > (rows[-1].end if rows else 0):
        if rows and (slope, intercept, owner) == (rows[-1].slope, rows[-1].intercept, rows[-1].owner):
            rows.pop()
        rows.append(Line(end, F(slope), F(intercept), owner))


def pair_curve(family, key):
    points = hull(family, key)
    first, last = points[0], points[-1]
    rows = []
    if not any(l for _, l in key):
        append(rows, first.win, -1, first.win, key)
        append(rows, F(1), 0, 0, key)
        return rows
    append(rows, first.win, -2, first.win-first.loss, key)
    for a, b in zip(points, points[1:]):
        slope = (b.loss-a.loss)/(b.win-a.win)
        append(rows, b.win, -1-slope, slope*a.win-a.loss, key)
    append(rows, 1-last.loss, -1, -last.loss, key)
    append(rows, F(1), 0, -1, key)
    return rows


def combine(left, right, maximize=False):
    """Pointwise max or min of two continuous piecewise affine curves."""
    if not left:
        return right
    i = j = 0
    start = F(0)
    out = []
    while start < 1:
        a, b = left[i], right[j]
        end = min(a.end, b.end)
        split = []
        if a.slope != b.slope:
            cross = (b.intercept-a.intercept)/(a.slope-b.slope)
            if start < cross < end:
                split.append(cross)
        for stop in split+[end]:
            mid = (start+stop)/2
            row = (max if maximize else min)((a, b), key=lambda s: s.value(mid))
            append(out, stop, row.slope, row.intercept, row.owner)
            start = stop
        i += end == a.end
        j += end == b.end
    return out


def active(rows, rho):
    require(type(rho) in (int, F) and 0 <= rho <= 1, "rational TV radius in [0,1] required")
    return next(r for r in rows if rho <= r.end)


def at(rows, rho):
    return active(rows, rho).value(rho)


def cutoff(rows):
    """First nonpositive value. All game curves are continuous and nonincreasing."""
    if at(rows, 0) <= 0:
        return F(0)
    for r in rows:
        if r.value(r.end) <= 0:
            return -r.intercept/r.slope
    raise ValueError("no nonpositive value")


@lru_cache(None)
def decision_groups(layout):
    """Exchangeable conditional scores suffice. Keep all actual record choices."""
    opts = choices(layout)
    primary = optimum(opts, 0)
    groups = {}
    max_primary = max(b.solved.bit_count() for b in primary)
    for a in opts:
        require(a.solved.bit_count()+max_primary < len(TESTS), "neutral task required")
        keys = frozenset(signature(a, b) for b in primary)
        groups.setdefault(keys, []).append(a)
    return tuple((tuple(sorted(k)), tuple(v)) for k, v in groups.items())


def pair_witness(family, layout, a, key, rho):
    """Lift an exposed edge and a TV move to actual codes and held-out tasks."""
    b = next(b for b in optimum(choices(layout), 0) if signature(a, b) == key)
    c = coefficients(a, b)
    order = sorted(range(15), key=lambda i: (i >= 10, c[i]))
    points = hull(family, key)
    if rho <= points[0].win or len(points) == 1:
        mixture = [(F(1), points[0])]
    elif rho >= points[-1].win:
        mixture = [(F(1), points[-1])]
    else:
        lo, hi = next((x, y) for x, y in zip(points, points[1:]) if x.win <= rho <= y.win)
        share = (rho-lo.win)/(hi.win-lo.win)
        mixture = [(1-share, lo), (share, hi)]
    p = [F(0)]*len(TESTS)
    d = signs(a, b)
    sources = []
    for weight, point in mixture:
        if not weight:
            continue
        shifts = [None]*15
        for j, x in zip(order, point.shifts, strict=True):
            shifts[j] = x
        nominal = deployment(family.realize(point.header, shifts), FOLLOW)
        require(sum(v for v, s in zip(nominal, d) if s > 0) == point.win and
                sum(v for v, s in zip(nominal, d) if s < 0) == point.loss, "wrong code")
        p = [x+weight*y for x, y in zip(p, nominal)]
        sources.append(dict(weight=weight, header=point.header, shifts=shifts))
    result = transport(p, d, rho)
    require(result["shifted"] == at(pair_curve(family, key), rho), "pair bound not attained")
    return dict(omega=a.ids, primitive=b.ids, sources=sources, nominal=dot(p, d), **result)
