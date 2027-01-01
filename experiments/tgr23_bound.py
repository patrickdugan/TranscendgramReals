"""Rational upper certificate for all private lotteries. No solver required."""
from bisect import bisect_left
from collections import defaultdict
from fractions import Fraction as F
from math import gcd, lcm

from omega_bounds import require
from tgr22_lp import FLOOR, model


def relaxation(data):
    m = model(data, "lottery")
    # Grant every item exposure by wave three, drop wave-three packing.
    for entries in m.skills.values():
        for (_, _, z), _, n in entries:
            m.bounds[z] = (n, n)
    del m.constraints[-6:-4]
    stop = len(m.constraints) - 8
    floors = set()
    for i in range(stop - 4*len(m.skills), stop, 4):
        floors.update((i, i+1))
        m.constraints[i+2:i+4] = [({}, 0), ({}, 0)]
    return m, floors


def rounding(row, bounds, D, k, flipped):
    """Cyclic distance inequality, with optional integer complements."""
    a, b = row
    require(0 < k < D and flipped <= a.keys(), "invalid cut")
    require(all(bounds[i][0] == 0 for i in a), "unexpected lower bound")
    h = (b - sum(a[i]*bounds[i][1] for i in flipped))*k % D

    def g(v):
        r = v % D
        return min(r*(D-h), (D-r)*h)

    out = {}
    rhs = g(k)*b - h*(D-h)
    for i, c in a.items():
        term = g(-k*c if i in flipped else k*c)
        out[i] = g(k)*c + (term if i in flipped else -term)
        if i in flipped:
            rhs += term*bounds[i][1]
    div = gcd(*out.values())
    require(div > 0, "empty cut")
    return {i:c//div for i,c in out.items() if c}, rhs//div


def price_one(entries, prices, floor):
    """Maximize payment subject only to the first wave floor."""
    scale = lcm(*(v.denominator for v in prices.values()))
    best = 0
    extra = []
    for (x, _, _), cost, n in entries:
        value = int(scale*prices.get(x, 0))
        if value >= 0:
            floor -= n*cost
            best += n*value
        else:
            size = 1
            while n:
                count = min(size, n)
                extra.append((cost*count, value*count))
                n -= count
                size *= 2
    if floor <= 0:
        return F(best, scale)
    impossible = sum(v for c,v in extra) - 1
    dp = [0] + [impossible]*floor
    for c, v in extra:
        for j in range(floor, 0, -1):
            dp[j] = max(dp[j], dp[max(0, j-c)] + v)
    require(dp[-1] > impossible, "infeasible floor")
    return F(best+dp[-1], scale)


def projections(jobs, axis, rate, gap):
    """Minimum suffix loss plus rate times projected cost, by minimum demand."""
    table = {0:0}
    result = []
    for options in reversed(jobs):
        keys = sorted(table)
        costs = [None]
        for y in reversed(keys):
            value = table[y] + rate*y
            costs.append(value if costs[-1] is None else min(costs[-1], value))
        result.append((keys, costs[::-1]))
        dist = {}
        for w, t, loss in options:
            y = (w, t, w+t)[axis]
            dist[y] = min(dist.get(y, gap+1), loss)
        nxt = {}
        for y, cost in dist.items():
            for x, r in table.items():
                if cost+r <= gap:
                    nxt[x+y] = min(nxt.get(x+y, gap+1), cost+r)
        table = nxt
    return result[::-1]


def price_two(entries, prices, floor, cap, rates):
    """Check tightness by searching all assignments able to reach cap."""
    require(len(rates) == 2 and min(rates) >= 0, "bad rates")
    scale = lcm(cap.denominator, *(v.denominator for v in (*rates, *prices.values())))
    A, B = (int(r*scale) for r in rates)
    gap = -(A+B)*floor - int(cap*scale)
    work = []
    for (x, y, _), c, n in entries:
        q = int(prices.get(y, 0)*scale)
        p = int(prices.get(x, 0)*scale) + q + c*A
        q += c*B
        high = max(0, p, q)
        gap += n*high
        work.append((c, n, high, p, q))
    require(gap >= 0, "loose cap")
    jobs = []
    for c, n, high, p, q in work:
        jobs.append([(c*i, c*j, high*n-p*i-q*j)
                     for i in range(n+1) for j in range(n-i+1)
                     if high*n-p*i-q*j <= gap])
    jobs.sort(key=lambda opts:(len(opts)>1, -min((z for _,_,z in opts if z), default=0),
                               len(opts)))
    penalties = (A, B, min(A, B))
    tables = [projections(jobs, k, r, gap) for k, r in enumerate(penalties)]
    states = {(0, 0):0}
    peak = 1
    for i, opts in enumerate(jobs):
        nxt = {}
        for x, y, loss in opts:
            for (w, t), cost in states.items():
                left = gap-loss-cost
                if left < 0:
                    continue
                u, v = floor-w-x, floor-t-y
                for table, r, need in zip(tables, penalties, (u, v, u+v)):
                    keys, values = table[i]
                    bound = values[bisect_left(keys, need)]
                    if bound is None or bound - r*need > left:
                        break
                else:
                    pair = (w+x, t+y)
                    nxt[pair] = min(nxt.get(pair, gap+1), loss+cost)
        states = nxt
        peak = max(peak, len(states))
    best = min((loss+A*(w-floor)+B*(t-floor) for (w,t),loss in states.items()
                if min(w,t) >= floor), default=None)
    require(best == gap, "two-wave price mismatch")
    return peak


def upper(data, proof):
    m, floors = relaxation(data)
    residual = [F(0)]*len(m.bounds)
    residual[0] = F(1)
    total = F(0)

    def charge(row, weight):
        nonlocal total
        require(weight >= 0, "negative multiplier")
        a, b = row
        total += weight*b
        for i,c in a.items():
            residual[i] -= weight*c

    for i,w in proof["multipliers"]:
        charge(m.constraints[i], F(w))
    for sources, D, k, flips, w in proof["cuts"]:
        require(set(sources) <= floors, "expected integer floor rows")
        coeff = defaultdict(int)
        rhs = 0
        for j in sources:
            a, b = m.constraints[j]
            rhs += b
            for i,c in a.items():
                coeff[i] += c
        row = ({i:c for i,c in coeff.items() if c}, rhs)
        charge(rounding(row, m.bounds, D, k, set(flips)), F(w))
    peak = 0
    for skill, raw in proof["prices"].items():
        entries = m.skills[skill]
        prices = {i:F(w) for i,w in raw}
        cap = prices.pop(0)
        two = skill == "terminal_tool_replay"
        valid = {j for ids,c,n in entries for j in ids[:2 if two else 1]}
        require(prices.keys() <= valid, "price outside skill")
        if two:
            peak = price_two(entries, prices, FLOOR[skill], cap, list(map(F, proof["rates"])))
        else:
            require(price_one(entries, prices, FLOOR[skill]) == cap, "price mismatch")
        charge((prices, cap), F(1))
    total += sum(r*box[int(r>0)] for r,box in zip(residual, m.bounds))
    return total, peak
