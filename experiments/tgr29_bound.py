"""Split the binary isolated choices inside each shared-root count cell."""
from fractions import Fraction as F

from omega_bounds import require
from omega_rate import log2_bounds
from tgr28_bound import (ONE, UNIT, compressed, counts, linear_maximum, majorant,
                         moments, partition)


def children(sets, direction, pivot):
    """Cover all integral d.x values by two consecutive nontrivial intervals."""
    require(len(direction) == ONE, "projection dimension")
    low = -linear_maximum([-x for x in direction], sets)
    high = linear_maximum(direction, sets)
    require(low < pivot and pivot+1 < high, "invalid projection split")
    return (direction, low, pivot), (direction, pivot+1, high)


def leaves(sets, tree, path=()):
    if len(tree) == 4:
        direction, pivot, left, right = tree
        for branch, subtree in zip(children(sets, direction, pivot), (left, right)):
            yield from leaves(sets, subtree, path+(branch,))
    else:
        require(len(tree) == 6, "bad projection tree")
        prices, centers, diagonal, cuts, slopes, costs = tree
        require(len(slopes) == len(costs) == len(path)
                and all(len(v) == len(centers) for v in slopes), "projection shape")
        constraints = [(*interval, row, price)
                       for interval, row, price in zip(path, slopes, costs)]
        yield [prices, centers, diagonal, cuts], constraints


def lower(m, proof):
    s = F(proof["s"])
    w = [F(x, UNIT) for x in proof["weights"]]
    require(0 < s < 1 and min(w) > 0 and len(w) == len(m.support), "bad prices")
    entries = moments(m, s, proof["cycles"])
    bounds, totals = {}, {}
    for a in (0, 1, 3):
        for k in (19 if a == 1 else 18, 47):
            key = f"{a}-{k}"
            data = compressed(m, a, k, s)
            if a == 0:
                require(compressed(m, 2, k, s) == data, "reference equivalence")
            states = counts(data[-1])
            totals[key] = sum(v+1 for v in states.values())
            nodes = proof["boxes"][key]
            cells = partition(states, [box for box, _ in nodes])
            bounds[key] = []
            for cell, (box, tree) in zip(cells, nodes):
                vals = [majorant(w, data, entries, cell, [box]+witness, constraints)
                        for witness, constraints in leaves(data[2], tree)]
                bounds[key].append(vals)
    dual = sum(p*log2_bounds(v/p)[0] for v, (p, _) in zip(w, m.support))
    peak = max(x for group in bounds.values() for vals in group for x in vals)
    return dual-log2_bounds(peak)[1], bounds, totals
