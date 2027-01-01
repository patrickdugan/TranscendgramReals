"""OMEGA-10. Allocate information and TV across sequential curriculum blocks."""

from collections import Counter
from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction as F
from functools import lru_cache
from math import ceil

from omega_bounds import dot, rational, require
from omega_leakage_proof import GAMES, LIMIT, MODES, RING, spectra
from omega_rate import UNIFORM, decimal, distribution, information_upper, log2_bounds

TOL = F(1, 10**11)
GRID = 10**23


@dataclass(frozen=True)
class Block:
    family: str
    radius: F
    length: int = 1
    layout: str = "individual"

    def __post_init__(self):
        require(self.family in GAMES and self.layout in ("individual", "ring"), "unknown stage")
        require(0 <= rational(self.radius) <= LIMIT, "TV outside the certified range")
        require(type(self.length) is int and self.length > 0, "positive block length required")


@dataclass(frozen=True)
class Atom:
    radius: F
    mode: int
    costs: tuple


@lru_cache(256)
def atoms(block, pooled):
    """The finite responses generating the posterior cost, including TV endpoints."""
    name = block.family
    if block.layout == "ring":
        radii = (F(0), LIMIT) if pooled else (block.radius,)
        return tuple(Atom(r, -1, (RING[name]-2*r,)*5) for r in radii)
    if not pooled:
        return tuple(Atom(block.radius, i, row)
                     for i, row in enumerate(spectra(name, block.radius)))
    # Each pure response is affine on either side of its donor capacity.
    # The extra pooled response in direct_extend interpolates two such endpoints.
    return tuple(Atom(r, i, spectra(name, r)[i]) for i, mode in enumerate(MODES[name])
                 for r in sorted({F(0), min(mode.capacity, LIMIT), LIMIT}))


class Schedule:
    """Group equal blocks for the optimization, retaining temporal order for sampling."""

    def __init__(self, blocks, bits, pooled=False):
        self.blocks = tuple(blocks)
        require(self.blocks and all(isinstance(b, Block) for b in self.blocks), "empty or bad schedule")
        require(type(pooled) is bool and rational(bits) >= 0, "invalid budget")
        self.bits, self.pooled = F(bits), pooled
        self.rounds = sum(b.length for b in self.blocks)
        count = Counter(self.blocks)
        self.groups = tuple(count)
        self.counts = tuple(count.values())
        self.rows = tuple(atoms(b, pooled) for b in self.groups)
        self.tv = sum(b.length*b.radius for b in self.blocks)
        self.resources = [[n*b.length*a.radius for a in row]
                          for b, n, row in zip(self.groups, self.counts, self.rows)]


def allocate_tv(s, values):
    """Minimize separable linear costs with one TV cap via lower convex hulls.

    Return conditional atom weights and a nonnegative supporting TV price.
    Replay needs only the price, never the hull algorithm.
    """
    edges, plans = [], []
    left = s.tv
    for i, (r, v, n) in enumerate(zip(s.resources, values, s.counts, strict=True)):
        hull = []
        for x, y, j in sorted((x, n*value, j) for j, (x, value) in enumerate(zip(r, v, strict=True))):
            if hull and hull[-1][0] == x:
                continue
            while len(hull) > 1:
                a, b, _ = hull[-2]
                c, d, _ = hull[-1]
                if (d-b)*(x-c) < (y-d)*(c-a):
                    break
                hull.pop()
            hull.append((x, y, j))
        left -= hull[0][0]
        plans.append({hull[0][2]: F(1)})
        for (x, y, j), (z, w, k) in zip(hull, hull[1:]):
            if w < y:
                edges.append(((w-y)/(z-x), i, j, k, z-x))
    require(left >= 0, "insufficient TV budget")
    for slope, i, j, k, width in sorted(edges):
        if left < width:
            if left:
                plans[i] = {j: 1-left/width, k: left/width}
            return plans, -slope
        plans[i] = {k: F(1)}
        left -= width
    return plans, F(0)


def endpoint(s, private):
    refs, scores = [], []
    for row, b in zip(s.rows, s.groups):
        refs.append([UNIFORM if private else tuple(int(x == a.costs[0]) for x in a.costs)
                     for a in row])
        scores.append([b.length*(sum(a.costs)/5 if private else a.costs[0]) for a in row])
    plans, price = allocate_tv(s, scores)
    return refs, plans, price


def search(s):
    """Decimal search for proposals only. Adjacent solutions allow a jump in information."""
    with localcontext() as ctx:
        ctx.prec = 35
        two, five = Decimal(2).ln(), Decimal(5).ln()
        # Avoid a nearly singular slope for tiny allowances. The certificate
        # still checks both inequalities at the original exact budget.
        target = max(decimal(s.bits), Decimal("1e-24"))*two
        table = [[tuple(decimal(b.length*c)*two for c in a.costs) for a in row]
                 for b, row in zip(s.groups, s.rows)]

        def trial(t):
            vals, infos, raw = [], [], []
            for row in table:
                v, h, weights = [], [], []
                for costs in row:
                    p = [(-min(Decimal(110), t*(x-costs[0]))).exp() for x in costs]
                    mass = sum(p)
                    z = mass.ln()-five-t*costs[0]
                    v.append(F(-z))
                    h.append(-t*sum(x*y for x, y in zip(costs, p))/mass-z)
                    weights.append(p)
                vals.append(v)
                infos.append(h)
                raw.append(weights)
            mix, _ = allocate_tv(s, vals)
            info = sum(n*decimal(w)*h[j] for n, h, plan in zip(s.counts, infos, mix)
                       for j, w in plan.items())
            return info, mix, raw

        lo, hi = Decimal(0), Decimal(1)
        while trial(hi)[0] < target and hi < 2**56:
            hi *= 2
        for _ in range(68):
            mid = (lo+hi)/2
            if trial(mid)[0] < target:
                lo = mid
            else:
                hi = mid
        t = (lo+hi)/2
        refs = [[tuple(1+int(x*(1 << 96)) for x in p) for p in row] for row in trial(t)[2]]
        return F(t), refs, (trial(lo)[1], trial(hi)[1])


def lower_prices(s, t, refs):
    require(t > 0, "invalid information price")
    table = []
    for b, row, ref in zip(s.groups, s.rows, refs, strict=True):
        values = []
        for a, counts in zip(row, ref, strict=True):
            p = distribution(counts)
            require(min(p) > 0, "zero dual reference")
            values.append(min(b.length*c+log2_bounds(5*x)[0]/t for c, x in zip(a.costs, p)))
        table.append(values)
    return table


def channel(refs, plans):
    return [[dict(atom=j, weight=w, tickets=ref[j]) for j, w in plan.items()]
            for ref, plan in zip(refs, plans, strict=True)]


def account(s, policy):
    """Per-group information, TV and payoff for explicit channel tickets."""
    ledger = []
    for b, row, mix in zip(s.groups, s.rows, policy, strict=True):
        total = info = shift = cost = F(0)
        for part in mix:
            j, w = part["atom"], F(part["weight"])
            require(type(j) is int and 0 <= j < len(row) and w > 0, "bad mode or mixing weight")
            a = row[j]
            p = distribution(part["tickets"])
            if b.layout == "ring":
                require(len(set(p)) == 1, "unexpected ring message")
            total += w
            info += w*information_upper(p)
            cost += w*dot(p, a.costs)
            shift += w*a.radius
        require(total == 1, "channel probabilities do not sum to one")
        ledger.append((info, shift, cost))
    return ledger


def totals(s, ledger):
    return tuple(sum(n*(1 if j == 0 else b.length)*v[j]
                     for n, b, v in zip(s.counts, s.groups, ledger, strict=True))
                 for j in range(3))


def certify(s, proof):
    """Independent rational dual and achievable upper bound, with no search."""
    price, rule = F(proof["tv_price"]), proof["rule"]
    require(price >= 0, "negative TV price")
    penalty = F(0)
    if rule == "tilt":
        t = F(proof["inverse"])
        table = lower_prices(s, t, proof["reference"])
        penalty = s.bits/t
    else:
        require(rule == "public" or (rule == "private" and not s.bits), "wrong endpoint")
        table = [[b.length*(sum(a.costs)/5 if rule == "private" else a.costs[0])
                  for a in row] for b, row in zip(s.groups, s.rows)]
    dual = sum(min(n*x+price*r for x, r in zip(v, resources, strict=True))
               for v, n, resources in zip(table, s.counts, s.resources))
    lower = (dual-penalty-price*s.tv)/s.rounds
    ledger = account(s, proof["channel"])
    info, shift, cost = totals(s, ledger)
    require(info <= s.bits and shift <= s.tv, "channel exceeds cumulative budget")
    upper = cost/s.rounds
    require(0 <= upper-lower <= TOL, "joint certificate did not close")
    return lower, upper


def mix_channels(a, b, w):
    out = []
    for x, y in zip(a, b, strict=True):
        result = {}
        for row, weight in ((x, w), (y, 1-w)):
            for part in row:
                key = part["atom"], part["tickets"]
                result[key] = result.get(key, F(0))+weight*part["weight"]
        out.append([dict(atom=j, weight=v, tickets=t) for (j, t), v in result.items() if v])
    return out


def solve(s):
    refs, plans, price = endpoint(s, not s.bits)
    policy = channel(refs, plans)
    proof = dict(rule="public" if s.bits else "private", tv_price=price, channel=policy)
    if s.bits and totals(s, account(s, policy))[0] > s.bits:
        t, refs, sides = search(s)
        plans, price = allocate_tv(s, lower_prices(s, t, refs))
        offers = [policy, channel(*endpoint(s, True)[:2])]
        offers.extend(channel(refs, p) for p in (*sides, plans))
        feasible, expensive = [], []
        for p in offers:
            rate, _, cost = totals(s, account(s, p))
            # Round the resource up only to keep mixing denominators small.
            r = F(ceil(rate*GRID), GRID)
            (feasible if r <= s.bits else expensive).append((r, cost, p))
        candidates = [(c, x) for _, c, x in feasible]
        for a, c, x in feasible:
            for b, d, y in expensive:
                w = (b-s.bits)/(b-a)
                candidates.append((w*c+(1-w)*d, mix_channels(x, y, w)))
        proof = dict(rule="tilt", tv_price=price, inverse=t, reference=refs,
                     channel=min(candidates, key=lambda x: x[0])[1])
    low, high = certify(s, proof)
    return dict(lower=low, upper=high, proof=proof)
