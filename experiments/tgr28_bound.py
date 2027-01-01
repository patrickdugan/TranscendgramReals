"""Unrestricted moment certificate on exact shared-root count ranges."""
from fractions import Fraction as F
from functools import lru_cache

from omega_bounds import require
from omega_rate import log2_bounds
from tgr26_bound import DEN, H, cut, positive, subtract
from tgr27_bound import (R, UNIT, ceil, cosine, design, exp_box, intercept,
                         layout, moments, selectors)

SIZE = (4, 9, 9, 5, 4, 43)
ONE = 175
N = ONE + 1 + len(SIZE)


@lru_cache(None)
def counts(groups):
    """For each first-five count tuple, all final counts from zero to K."""
    states = {(0,)*5: 0}
    for block in groups:
        nxt = {}
        choices = {j-37 for j, _ in block}
        require(choices <= set(range(6)), "unknown cycle")
        for h, k in states.items():
            nxt[h] = max(nxt.get(h, 0), k + int(5 in choices))
            for i in choices - {5}:
                key = h[:i] + (h[i]+1,) + h[i+1:]
                nxt[key] = max(nxt.get(key, 0), k)
        states = nxt
    return states


def partition(states, boxes):
    """Ensure that the intervals tile every feasible fiber exactly once."""
    cells = [[] for _ in boxes]
    for i, box in enumerate(boxes):
        require(len(box) == 6 and all(0 <= l <= r <= n
                for (l, r), n in zip(box, SIZE)), "bad box")
    for h, k in states.items():
        ranges = []
        for i, box in enumerate(boxes):
            low, high = box[-1]
            if low <= k and all(l <= x <= r for x, (l, r) in zip(h, box)):
                ranges.append((low, min(high, k)))
                cells[i].append((h, min(high, k)))
        start = 0
        for l, r in sorted(ranges):
            require(l == start, "gap or overlap")
            start = r+1
        require(start == k+1, "missing response")
    require(all(cells), "empty cell")
    return cells


@lru_cache(None)
def plane(groups, prices):
    """Price all six counts, including signed projections of cycle 42."""
    require(len(prices) == 6, "six prices")
    # Reuse the parent norm and direction checks.
    intercept(groups, (0,)*5)
    sec = F(100067, 100000)
    lower = UNIT
    for j in range(21):
        beta = F(j, 20)
        base = (1 + beta**2 - F(1, 1600))*UNIT//1
        gains = [prices[5]+ceil(2*beta*sec*cosine(i)/R) for i in range(86)]
        for phi in range(86):
            cost = sum(max([0]+[gains[(2*i-phi) % 86] if c == 42 else prices[c-37]
                                for c, i in block]) for block in groups)
            lower = min(lower, base-cost)
    return lower


def compressed(m, ref, k, s):
    b, rows, sets = design(m, ref, k, s)
    groups = selectors(m, ref, len(rows[0]))
    require(tuple(n for n, _ in groups) == SIZE, "cycle drift")
    chosen = {i for _, ids in groups for i in ids}
    require(min(chosen) == ONE and len(chosen) == sum(len(ids) for _, ids in groups),
            "column collision")
    unused = set(range(ONE, len(rows[0]))) - chosen
    isolated = []
    for u in rows:
        require(all(u[i] == 0 for i in unused), "nonzero dummy")
        require(all(len({u[i] for i in ids}) == 1 for _, ids in groups),
                "unequal count coefficients")
        isolated.append((u[:ONE], [u[ids[0]] for _, ids in groups]))
    require(all(r <= ONE or l >= ONE for l, r, _ in sets), "coupled quota")
    return b, isolated, [q for q in sets if q[1] <= ONE], layout(m, ref)


def linear_maximum(u, sets):
    high = sum(max(v, 0) for v in u)
    for l, r, count in sets:
        v = sorted(u[l:r], reverse=True)
        high += sum(v[:count])-sum(max(z, 0) for z in v)
    return high


def majorant(w, data, entries, cell, witness, restrictions=()):
    b, rows, sets, groups = data
    box, prices, centers, diag, cuts = witness
    require(len(diag) == N+len(cuts) and len(centers) == len(rows) == len(w)
            and min(diag[ONE+1:N]) >= 0, "invalid diagonal or shape")
    offset = plane(groups, tuple(prices))
    mids = [l+r for l, r in box]
    widths = [r-l for l, r in box]
    gram = [[0]*N for _ in range(N)]
    constant = 0
    discounts = [0]*6

    @lru_cache(None)
    def maximum(coeff):
        return max(sum(x*y for x, y in zip(h, coeff)) +
                   coeff[-1]*(k if coeff[-1] >= 0 else box[-1][0]) for h, k in cell)

    for t_index, (weight, base, (u, mix), center, ((delta, top, rates), gamma)) in enumerate(
            zip(w, b, rows, centers, entries, strict=True)):
        base += delta - gamma*offset//UNIT
        coeff = tuple(x-gamma*p//UNIT for x, p in zip(mix, prices))
        high = base + maximum(coeff)
        residual = u
        # On a projection branch l <= d.x <= r, move any multiple of d
        # from the quota maximization to the known interval.
        for d, l, r, slopes, _ in restrictions:
            price = slopes[t_index]
            residual = [x-price*y for x, y in zip(residual, d)]
            high += max(price*l, price*r)
        high += linear_maximum(residual, sets)
        radius = max(F(1, 10000), F(high-center, UNIT))
        t = F(center, UNIT)
        lo, hi = exp_box(t)
        curvature = (exp_box(radius)[0]-1-radius)/radius**2-F(1, 2)
        require(curvature > 0, "curvature")
        cap = F(top, UNIT)
        mu = weight*lo*max(0, 1-cap/2-cap/(4*curvature))
        for j, rate in enumerate(rates):
            discounts[j] += (mu*F(rate, UNIT)*DEN)//1
        slope = ceil(weight*hi*H)
        rem = ceil(weight*H*(exp_box(t+radius)[1]-lo*(1+radius))/radius**2)
        shift = 2*(base-center)+sum(u)+sum(x*y for x, y in zip(coeff, mids))
        a = u+[shift]+[x*y for x, y in zip(coeff, widths)]
        constant += slope+ceil((slope-weight*lo*H)*sum(map(abs, a))/(2*UNIT))
        for i, x in enumerate(a):
            if not x:
                continue
            row = gram[i]
            v = rem*x
            for j in range(i+1):
                row[j] += v*a[j]
            gram[max(ONE, i)][min(ONE, i)] += slope*UNIT*x
        gram[ONE][ONE] += slope*UNIT*shift
    for i in range(N):
        for j in range(i):
            gram[j][i] = gram[i][j]
        gram[i][i] -= diag[i]*(DEN//UNIT)
    for i, (n, price) in enumerate(zip(SIZE, discounts)):
        subtract(gram, [(ONE, mids[i]-n), (ONE+1+i, widths[i])], price)
        gram[ONE][ONE] += price*(n % 2)
    for ids, price in zip(cuts, diag[N:]):
        require(all(abs(i) <= ONE+1 for i in ids), "triple on continuous coordinate")
        cut(gram, ids, price)
    extra = 0
    for d, l, r, _, price in restrictions:
        require(price >= 0 and l < r, "projection price or range")
        vector = [(i, x) for i, x in enumerate(d) if x]+[(ONE, sum(d)-l-r)]
        # The square is at most (r-l)^2. Rounding down strengthens the PSD test.
        subtract(gram, vector, (price*(DEN//UNIT))//(r-l)**2)
        extra += price
    # The inherited quota elimination expects the homogenizing sign last.
    order = list(range(ONE))+list(range(ONE+1, N))+[ONE]
    positive([[-gram[i][j] for j in order] for i in order], sets)
    return F(constant, H)+F(sum(diag)+extra, UNIT)


def lower(m, parent, proof):
    s = F(parent["s"])
    w = [F(x, UNIT) for x in parent["weights"]]
    require(0 < s < 1 and min(w) > 0 and len(w) == len(m.support), "bad prices")
    entries = moments(m, s, parent["cycles"])
    bounds, totals = {}, {}
    for a in (0, 1, 3):
        for k in (19 if a == 1 else 18, 47):
            key = f"{a}-{k}"
            data = compressed(m, a, k, s)
            if a == 0:
                require(compressed(m, 2, k, s) == data, "reference equivalence")
            states = counts(data[-1])
            totals[key] = sum(x+1 for x in states.values())
            witnesses = proof[key]
            cells = partition(states, [witness[0] for witness in witnesses])
            bounds[key] = [majorant(w, data, entries, cell, witness)
                           for cell, witness in zip(cells, witnesses)]
    dual = sum(p*log2_bounds(v/p)[0] for v, (p, _) in zip(w, m.support))
    peak = max(map(max, bounds.values()))
    return dual-log2_bounds(peak)[1], bounds, totals
