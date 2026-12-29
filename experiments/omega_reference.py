"""TGR-OMEGA-07. Reference families, minimax coverage and exact prefix realizations."""

from dataclasses import dataclass, replace
from fractions import Fraction as F
from functools import cached_property, lru_cache
from itertools import product
from math import lcm

from omega_bounds import rational, require
from omega_quotient import INDEX, groups, live_weights, pool, semantic_weights, suffix
from omega_recode import canonical


@lru_cache(None)
def lengths(h):
    """One common pad bit gives every language room for a one-bit shortening."""
    if h == -1:  # literal cycle
        return (9,)*10 + (13,)*5
    if h == 0:   # fixed-width semantic indices
        return (5,)*15
    require(h in (1, 2, 3), "unknown reference")
    return (6+h,)*10 + (5,)*5


@dataclass(frozen=True)
class Family:
    name: str
    headers: tuple
    shorten: int
    extend: int

    def __post_init__(self):
        require(self.headers and all(type(h) is int for h in self.headers), "empty or bad family")
        require(all(type(k) is int and k >= 0 for k in (self.shorten, self.extend)), "bad overhead")
        for h in self.headers:
            require(min(lengths(h)) > self.shorten, "empty prefix")
            canonical([x-self.shorten for x in lengths(h)])

    @property
    def factor(self):
        return 1 << (self.shorten+self.extend)

    @cached_property
    def bases(self):
        # Integer masses up to common scaling within each reference.
        return tuple((h, 1 << (max(lengths(h))-lengths(h)[0]),
                      1 << (max(lengths(h))-lengths(h)[-1]))
                     for h in sorted(set(self.headers)))

    def realize(self, h, shifts):
        require(h in self.headers and len(shifts) == 15, "unknown recoding")
        require(all(type(d) is int and -self.shorten <= d <= self.extend for d in shifts),
                "header change outside family")
        code = canonical([k+d for k, d in zip(lengths(h), shifts)])
        mass = semantic_weights(code)
        return tuple(x/sum(mass) for x in mass)

    @cached_property
    def events(self):
        """Upper probabilities for events containing i primitives and j macros."""
        out = []
        for i, j in product(range(11), range(6)):
            best = max((F(self.factor*(p*i+m*j), 10*p+5*m+(self.factor-1)*(p*i+m*j)), h)
                       for h, p, m in self.bases)
            out.append((best[0]-F(i, 10), F(i, 10)-F(j, 5), i, j, best[1]))
        return tuple(out)


FAMILIES = (
    Family("specialist", (2, 3), 0, 0),
    Family("specialist_pm1", (2, 3), 1, 1),
    Family("direct", (1, 2, 3), 0, 0),
    Family("direct_extend", (1, 2, 3), 0, 1),
    Family("direct_pm1", (1, 2, 3), 1, 1),
    Family("broad", (-1, 0, 1, 2, 3), 0, 0),
    Family("broad_pm1", (-1, 0, 1, 2, 3), 1, 1),
)


def normalize(weights):
    require(len(weights) == 15 and all(type(x) in (int, F) and x > 0 for x in weights),
            "positive rational semantic weights required")
    return tuple(F(x, sum(weights)) for x in weights)


def event_bounds(family, radius):
    """Event lines after an optional TV shift of the full deployment."""
    r = rational(radius)
    require(0 <= r <= 1, "TV radius outside [0,1]")
    return tuple((min(1-F(i, 10), c+r) if i+j else F(0), d, i, j, h)
                 for c, d, i, j, h in family.events)


def coverage_error(family, prior, radius=0):
    """Exact sup TV to a specified, possibly nonsymmetric, prior."""
    q = normalize(prior)
    p, m = sorted(q[:10]), sorted(q[10:])
    return max(c+F(i, 10)-sum(p[:i])-sum(m[:j]) for c, _, i, j, _ in event_bounds(family, radius))


def center(family, radius=0):
    """Minimax TV center over all priors. Output a matching dual lower bound."""
    lines = event_bounds(family, radius)
    # The optimum is the smallest attainable upper bound R on all lines.
    # Interpolate opposite slopes to eliminate the unknown macro mass.
    duals = [(c, ((i, F(1)),)) for i, (c, d, *_) in enumerate(lines) if not d]
    for i, (c, d, *_) in enumerate(lines):
        if d >= 0:
            continue
        for j, (e, f, *_) in enumerate(lines):
            if f > 0:
                weight = f/(f-d)
                duals.append((weight*c+(1-weight)*e, ((i, weight), (j, 1-weight))))
    error, dual = max(duals, key=lambda item: item[0])
    low = max([F(0)]+[(error-c)/d for c, d, *_ in lines if d < 0])
    high = min([F(1)]+[(error-c)/d for c, d, *_ in lines if d > 0])
    require(low <= high, "center dual did not close")
    t = (low+high)/2
    prior = ((1-t)/10,)*10+(t/5,)*5
    require(coverage_error(family, prior, radius) == error, "center mismatch")
    certificate = []
    for k, weight in dual:
        c, d, i, j, h = lines[k]
        require(c+d*t == error, "inactive dual event")
        shifts = tuple(-family.shorten if z < i or 10 <= z < 10+j else family.extend
                       for z in range(15))
        law = family.realize(h, shifts)
        value = sum(law[:i])+sum(law[10:10+j])
        require((min(1, value+radius) if i+j else 0) == c+F(i, 10), "event witness")
        certificate.append(dict(weight=weight, primitives=i, macros=j, header=h, shifts=shifts))
    return dict(prior=prior, macro_total=t, interval=(low, high), ratio=2*t/(1-t),
                error=error, dual=certificate)


def compile_prior(weights, live=None):
    """Use binary expansions to realize a rational normalized class prior exactly."""
    q = normalize(weights)
    den = lcm(*(x.denominator for x in q))
    depth = (den-1).bit_length()
    tags = [(i, depth-j) for i, x in enumerate(q) for j in range(depth)
            if int(x*den) >> j & 1]
    codes = canonical([n for _, n in tags])
    roots = [[] for _ in q]
    for (i, _), code in zip(tags, codes):
        roots[i].append(code)
    buckets = groups(pool().values() if live is None else live)
    result = [replace(p, code=code+suffix(j, len(row)))
              for row, prefixes in zip(buckets, roots, strict=True)
              for code in prefixes for j, p in enumerate(row)]
    mass = live_weights(groups(result))["sum"]
    require(normalize(mass) == q and sum(mass) == F(den, 1 << depth), "prefix realization")
    return dict(prior=q, prefixes=roots, kraft=sum(mass), programs=len(result))


def omega(covered_tables, compiled):
    """Covered raw prefix mass, with a common scale fixed for each prior."""
    seen = {tuple(t) for t in covered_tables}
    require(seen <= INDEX.keys(), "unknown semantic class")
    return compiled["kraft"]*sum((compiled["prior"][INDEX[t]] for t in seen), F(0))
