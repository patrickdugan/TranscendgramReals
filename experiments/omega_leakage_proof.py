"""OMEGA-09. Exact reduction of arbitrary information channels to five costs."""

from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations
from math import lcm

from omega_bounds import rational, require, tv
from omega_grammar import MACROS, TESTS, choices
from omega_phase import deployment
from omega_posterior import conditional
from omega_randomized import FOLLOW, LIMIT, MACRO
from omega_recode import selected
from omega_reference import FAMILIES
from omega_signal_check import primary, sign_test
from omega_signal_game import actions
from omega_transfer import rates


@dataclass(frozen=True)
class Response:
    base: F       # nominal cost when column 0 is missing
    premium: F    # additional cost for any other omission
    capacity: F   # total mass of the two directed 3,4 joins
    paired: bool  # comparator can compose C0 and C1


S = Response(F(3, 40), F(0), F(3, 80), False)
MODES = {
    "specialist": (Response(F(13, 50), F(0), F(3, 50), True),),
    "specialist_pm1": (S, Response(F(1, 26), F(27, 208), F(3, 104), True)),
    "direct": (Response(F(1, 5), F(0), F(1, 20), False),),
    "direct_extend": (S, Response(F(3, 44), F(9, 176), F(3, 88), False)),
    "direct_pm1": (Response(F(-1, 14), F(0), F(1, 28), False),),
}
GAMES = {f.name: f for f in FAMILIES if f.name in MODES}
RING = dict(zip(MODES, (F(3, 5), F(51, 160), F(19, 40), F(51, 160), F(13, 80)),
                strict=True))
PAIRS = [(i, j) for i in range(5) for j in range(5) if i != j]
DONORS = [TESTS.index(MACROS[i]+MACROS[j]) for i, j in ((3, 4), (4, 3), (2, 4), (4, 2))]


def costs(r, rho):
    first = min(rho, r.capacity)
    extra = rho-first
    u = r.base-2*rho
    v = u+r.premium
    return (u, v, v+extra, v+first, v+rho)


def spectra(name, rho):
    """Nondecreasing costs. Row 2, when present, is the pooled response."""
    rho = rational(rho)
    require(name in MODES and 0 <= rho <= LIMIT, "uncertified family or TV radius")
    rows = [costs(r, rho) for r in MODES[name]]
    if name == "direct_extend":
        a, b = (r.capacity for r in MODES[name])
        if b < rho < a:
            w = (rho-b)/(a-b)
            rows.append(tuple(w*x+(1-w)*y for x, y in zip(costs(S, a), costs(MODES[name][1], b))))
    return tuple(rows)


def simplex(discount):
    """Vertices of the ordered posterior simplex, optionally lifted by 0<=u<=w2-w3."""
    for n in range(1, 6):
        w = (F(1, n),)*n+(F(0),)*(5-n)
        d = w[2]-w[3]
        yield w+(d if discount == "full" else F(0),)
        if discount == "free" and d:
            yield w+(d,)


def split_vertices(discount, difference):
    vertices = list(simplex(discount))
    for x, y in combinations(vertices, 2):
        a, b = difference(x), difference(y)
        if a*b < 0:
            vertices.append(tuple((a*j-b*i)/(a-b) for i, j in zip(x, y)))
    return vertices


def clip_lines(name, paired, x):
    """Nominal lower planes for the clipped cost at cutoff 1-w3-w4-u."""
    rows = MODES[name]
    delta, u = x[2]-x[3], x[5]
    a, b = rows[0].capacity, rows[-1].capacity
    left = rows[0].base-a*u
    right = rows[-1].base+rows[-1].premium*(1-x[0])-b*u
    if name == "specialist_pm1":
        if paired:
            left += (a-b)*u
        else:
            right += (a-b)*(delta-u)
    return left, right


def lower(name):
    """All comparators and all posteriors via rational vertex inequalities."""
    checks = []
    for paired in (False, True):
        def planes(x):
            return clip_lines(name, paired, x)

        def difference(x):
            a, b = planes(x)
            return a-b

        group = [b for b in primary("individual").values()
                 if any(b.solved >> j & 1 for j in range(40, 60)) == paired]
        discounts = ("free",) if name == "direct_extend" else ("zero", "full")
        for discount in discounts:
            vertices = split_vertices(discount, difference)
            for x in vertices:
                den = lcm(*(v.denominator for v in x))
                t = int(den*(1-x[3]-x[4]-x[5]))
                hits = [0]*40+[int(den*(1-x[i]-x[j])) for i, j in PAIRS]+[0]*40
                target = den*min(planes(x))
                for b in group:
                    clipped = [min(t, n-den*((b.solved >> j) & 1)) for j, n in enumerate(hits)]
                    require(sign_test(GAMES[name], conditional(clipped), target),
                            "posterior plane is too high")
            checks.append(dict(paired=paired, discount=discount, vertices=vertices,
                               comparators=len(group)))
    return checks


def language(name, mode, ring=False):
    f = GAMES[name]
    edits = [-f.shorten]*10+[f.extend]*5
    if mode:
        edits[10] = -f.shorten
    if not ring and name == "direct_pm1":
        edits[4:10] = [f.extend]*6
    header = min(f.headers)
    return header, edits, deployment(f.realize(header, edits), FOLLOW)


def transport(p, donors, rho):
    q, left = list(p), rho
    for j in donors:
        moved = min(q[j], left)
        q[j] -= moved
        q[0] += moved
        left -= moved
    require(not left and tv(p, q) == rho and min(q) >= 0 and sum(q) == 1, "bad deployment")
    return tuple(q)


def scores(layout, q, b):
    den = lcm(*(x.denominator for x in q))
    units = [int(x*den) for x in q]

    def value(a):
        return sum(x for j, x in enumerate(units) if a.solved >> j & 1)

    cost = value(b)
    return tuple(tuple(F(value(a)-cost, den) for a in row) for row in actions(layout))


def check_buckets(rows, target, orders):
    for row, order in zip(rows, orders, strict=True):
        n = len(row)//5
        for j in range(1, 6):
            require(sum(row[k] for k in order[:n*j]) <= n*sum(target[:j]),
                    "competing action beats information bound")


def upper(name, mode):
    """A feasible response and five ordered groups for each input orbit."""
    r = MODES[name][mode]
    h, edits, p = language(name, mode)
    ids = (0, 1, 5, 6) if r.paired else (0, 1, 2, 3)
    b = primary("individual")[ids]
    require(all(p[j] == r.capacity/2 for j in DONORS), "wrong donor capacity")
    spans = []
    left = F(0)
    for right in sorted({min(r.capacity, LIMIT), LIMIT}):
        bounds = []
        for rho in (left, right):
            q = transport(p, DONORS, rho)
            values = scores("individual", q, b)
            expected = costs(r, rho)
            require(tuple(sorted(values[-1])) == expected, "wrong omission spectrum")
            bounds.append((values, expected))
        orders = []
        for i, block in enumerate(actions("individual")):
            n, rem = divmod(len(block), 5)
            require(n and not rem, "unequal buckets")
            order = sorted(range(len(block)),
                           key=lambda j: (bounds[1][0][i][j], bounds[0][0][i][j]))
            orders.append(order)
        for values, target in bounds:
            check_buckets(values, target, orders)
        spans.append(dict(start=left, end=right, orders=orders))
        left = right
    return dict(header=h, shifts=edits, primitive=ids, donors=DONORS, spans=spans)


def ring_bounds(name):
    """One deterministic selector. A zero-information response suffices."""
    target = RING[name]
    a = next(a for a in choices("ring") if a.ids == (0, 6, 8))
    require(a in selected("ring", MACRO), "not an Omega optimum")
    for b in primary("ring").values():
        diff = [x-y for x, y in zip(rates(a, FOLLOW), rates(b, FOLLOW))]
        require(sign_test(GAMES[name], diff, target), "ring nominal lower bound")
    h, edits, p = language(name, 0, ring=True)
    b = primary("ring")[(0, 1, 2)]
    q = transport(p, range(40, 60), LIMIT)
    for law, rho in [(p, 0), (q, LIMIT)]:
        bound = max(sum(row)/len(row) for row in scores("ring", law, b))
        require(bound == target-2*rho, "ring upper bound")
    return dict(value_at_zero=target, selected=a.ids, primitive=b.ids, header=h, shifts=edits,
                moves=[(j, 0, p[j]-q[j]) for j in range(40, 60) if p[j] != q[j]])


@lru_cache(None)
def prove(name):
    block = actions("individual")[-1]
    require(len(block) == 5 and set(block) == set(selected("individual", MACRO))
            and all(a.macros == 4 for a in block), "wrong semantic selector")
    responses = [upper(name, i) for i in range(len(MODES[name]))]
    if name == "direct_extend":
        # A pooled law is one signal. The same ranking must work at both
        # capacity endpoints before interpolating the laws and TV radii.
        shared = responses[1]["spans"][0]["orders"]
        for i, r in enumerate(MODES[name]):
            q = transport(language(name, i)[2], DONORS, r.capacity)
            b = primary("individual")[responses[i]["primitive"]]
            check_buckets(scores("individual", q, b), costs(r, r.capacity), shared)
    return dict(clipping=lower(name), responses=responses, ring=ring_bounds(name))
