"""Exact profile and curriculum lower bounds with shared, count-constrained labels."""
from collections import Counter, defaultdict
from fractions import Fraction as F
from functools import lru_cache

from omega_bounds import require
from tgr17_game import curve, slopes


def envelope(weights, scale):
    """Pointwise largest cumulative profile within the inherited score band."""
    n = len(weights)
    avg = sum(weights, F(0))/n
    tv = max(curve(weights))
    require(0 < scale < avg, "invalid slope budget")
    upper = [min(i*scale, tv, (n-i)*scale) for i in range(n+1)]
    result = [avg+x for x in slopes(upper)]
    require(max(upper) == tv and curve(result) == upper, "infeasible variation")
    return result


def durations(waves, count):
    """For each item return the number of checkpoints seeing it so far, at the end."""
    d = [0]*count
    for j, wave in enumerate(waves):
        for i in wave:
            if not d[i]:
                d[i] = len(waves)-j
    require(min(d) > 0, "incomplete rotation")
    return d


def indexing(rows, assignment, fold, records):
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        if not r.replay and assignment[r.root] == fold:
            groups[r.root].append((i, r.cls))
    sizes = Counter(k for block in groups.values() for k in {k for i,k in block})
    require(sizes == {k: n-m for k, (n,m,_,a,b) in records.items()}, "root count drift")
    return tuple(tuple(x) for x in groups.values())


@lru_cache(maxsize=8192)
def root_options(items):
    """All attainable (class-hit mask, best A duration, best B duration) triples."""
    states = {(0, 0, 0)}
    for bit, a, b in items:
        states |= {(mask | bit, max(x, a), max(y, b)) for mask,x,y in states}
    best = {}
    for mask, x, y in states:
        best[mask] = min(best.get(mask, x-y), x-y)
    return tuple(sorted(best.items()))


@lru_cache(maxsize=2048)
def component(limits, menus):
    """Min-plus convolution of the per-root menus, once per connected component."""
    if len(limits) == 1:
        lo, hi = limits[0]
        deltas = sorted(menu[1][1]-menu[0][1] for menu in menus)
        take = min(hi, max(lo, sum(x < 0 for x in deltas)))
        return sum(menu[0][1] for menu in menus)+sum(deltas[:take])
    dp = {(0,)*len(limits):0}
    for menu in menus:
        nxt = {}
        for mask, cost in menu:
            step = tuple((mask >> i) & 1 for i in range(len(limits)))
            for state, total in dp.items():
                dest = tuple(x+y for x,y in zip(state,step))
                if any(x > h for x,(_,h) in zip(dest,limits)):
                    continue
                if dest not in nxt or nxt[dest] > total+cost:
                    nxt[dest] = total+cost
        dp = nxt
    return min(cost for state,cost in dp.items()
               if all(x >= l for x,(l,_) in zip(state,limits)))


def minimum(groups, records, a, b=None):
    """Exact worst duration A or difference A-B over all feasible recorded joins."""
    if b is None:
        # Absolute cost is monotone in positives. Each class can use its lower count.
        keep = {k for k,v in records.items() if v[3]}
        blocks = [tuple((i,k) for i,k in g if k in keep) for g in groups]
        blocks = [g for g in blocks if g]
        limits = {k:(records[k][3],)*2 for k in keep}
        b = [0]*len(a)
    else:
        # Identical roots contribute zero for every labeling. They can fill residual counts.
        blocks = [g for g in groups if any(a[i] != b[i] for i,k in g)]
        sizes = Counter(k for g in blocks for k in {k for i,k in g})
        limits = {}
        for k, active in sizes.items():
            n,m,_,lo,hi = records[k]
            bounds = max(0, lo-(n-m-active)), min(hi, active)
            if bounds != (0,active):
                limits[k] = bounds

    clusters = {k:{k} for k in limits}
    residual, connected = 0, []
    for block in blocks:
        touched = {k for i,k in block if k in limits}
        if not touched:
            residual += root_options(tuple((0, a[i], b[i]) for i,k in block))[0][1]
            continue
        if len(touched) > 1:
            merged = set().union(*(clusters[k] for k in touched))
            for k in merged:
                clusters[k] = merged
        connected.append((min(touched), block))

    tables = defaultdict(list)
    for key,block in connected:
        names = tuple(sorted(clusters[key]))
        bits = {k:1 << j for j,k in enumerate(names)}
        tables[names].append(root_options(tuple((bits.get(k,0), a[i], b[i]) for i,k in block)))
    return residual+sum(component(tuple(limits[k] for k in names), tuple(sorted(menus)))
                        for names,menus in tables.items())
