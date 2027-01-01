"""Sample the OMEGA-09 adversarial channel, including its response on the task panel."""

from fractions import Fraction as F
from functools import lru_cache
from math import lcm

from omega_bounds import require
from omega_grammar import TESTS
from omega_leakage_proof import DONORS, MODES, language, prove, spectra, transport
from omega_rate import certify, distribution
from omega_signal_game import actions, symmetries


def pick(weights, rng):
    size = lcm(*(x.denominator for x in weights))
    t = rng.randrange(size)
    for j, w in enumerate(weights):
        t -= int(w*size)
        if t < 0:
            return j
    raise ValueError("bad tickets")


def blend(a, b, w):
    return tuple(w*x+(1-w)*y for x, y in zip(a, b, strict=True))


@lru_cache(128)
def canonical_response(name, rho, mode):
    """Return a canonical law, comparator and verified order for each action orbit."""
    responses = prove(name)["responses"]
    if mode == 2:
        require(name == "direct_extend", "invalid pooled source")
        a, b = (r.capacity for r in MODES[name])
        require(b < rho < a, "pooled law outside TV interval")
        qa, ids, _ = canonical_response(name, a, 0)
        qb, other, orders = canonical_response(name, b, 1)
        require(ids == other, "incompatible comparators")
        return blend(qa, qb, (rho-b)/(a-b)), ids, orders
    item = responses[mode]
    p = language(name, mode)[2]
    arc = next(r for r in item["spans"] if r["start"] <= rho <= r["end"])
    lo, hi = arc["start"], arc["end"]
    q = blend(transport(p, DONORS, lo), transport(p, DONORS, hi), (hi-rho)/(hi-lo))
    return q, item["primitive"], arc["orders"]


@lru_cache(None)
def lookup():
    return {a.ids: (i, j) for i, row in enumerate(actions("individual")) for j, a in enumerate(row)}


@lru_cache(4096)
def images(ids):
    """Indices of the relabeled input in its orbit, one per group element."""
    return tuple(lookup()[tuple(sorted(g[i] for i in ids))][1] for g in symmetries("individual"))


@lru_cache(None)
def test_permutation(g):
    # A macro maps as a unit. Exchange primitive rows only for isolated leaves.
    def relabel(w):
        prefix = () if len(w) == 2 else (g[w[0]-1] % 5+1, g[w[0]-1] % 5+6)
        if len(w) == 4:
            return prefix+(g[w[2]-1] % 5+1, g[w[2]-1] % 5+6)
        return prefix+tuple(g[j-1]+1 for j in w[len(prefix):])

    return tuple(TESTS.index(relabel(w)) for w in TESTS)


def respond_to_signal(name, radius, signal):
    """The adversary needs only (mode, relabeling), never the draw or bucket."""
    mode, label = signal
    q, ids, _ = canonical_response(name, radius, mode)
    g = symmetries("individual")[label]
    return tuple(sorted(g.index(i) for i in ids)), tuple(q[i] for i in test_permutation(g))


def leak(name, result, ids, rng):
    """Draw a feasible signal for any eligible input. The bucket stays private."""
    rho, bits = F(result["radius"]), F(result["bits"])
    certify(spectra(name, rho), bits, result["proof"])
    parts = result["proof"]["channel"]
    item = parts[pick(tuple(F(p["weight"]) for p in parts), rng)]
    mode = item["mode"]
    _, _, orders = canonical_response(name, rho, mode)
    ids = tuple(sorted(ids))
    order = orders[lookup()[ids][0]]
    size = len(order)//5
    j = pick(distribution(item["tickets"]), rng)
    bucket = set(order[j*size:(j+1)*size])
    labels = [k for k, image in enumerate(images(ids)) if image in bucket]
    require(len(labels) == 48, "nonuniform reference channel")
    return mode, labels[rng.randrange(len(labels))]
