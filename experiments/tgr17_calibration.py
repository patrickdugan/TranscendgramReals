"""Two-fold finite-population calibration for a fixed recorded-credit proxy."""
from collections import defaultdict
from fractions import Fraction as F
from functools import lru_cache
from math import comb

from omega_bounds import require
from tgr13_ingest import canonical, digest

ROOTS = "fadbcf0810c86ba8bdda8cff0dfb57d53e8baf689e3e2ff28efbba9be2354389"
MASK = "33e44d4ca435a4294383fb51c5052c9e97c40643ce01639233c4f92dd692f2b5"


def split(rows, path):
    roots = sorted({r.root for r in rows if not r.replay})
    bits = path.read_text(encoding="utf-8").strip()
    require(digest(canonical(roots)) == ROOTS and digest(bits.encode()) == MASK
            and len(roots) == len(bits) == 11915 and bits.count("1") == 5957, "split drift")
    return dict(zip(roots, map(int, bits)))


def tail(n, k, m, x):
    """Integer numerator of Pr(X >= x) with denominator C(n,m)."""
    return sum(comb(k, j)*comb(n-k, m-j) for j in range(max(x, m+k-n), min(m, k)+1))


@lru_cache(None)
def interval(n, m, x, divisor):
    """Invert both hypergeometric tails, returning remaining-success bounds."""
    require(0 <= x <= m <= n and divisor > 2, "invalid sample")
    den = comb(n, m)

    def low(hits):
        a, b = 0, n-m
        while a < b:
            t = (a+b)//2
            if divisor*tail(n, hits+t, m, hits) > den:
                b = t
            else:
                a = t+1
        return a
    return low(x), n-m-low(m-x)


def counts(rows):
    support = defaultdict(set)
    for r in rows:
        if not r.replay:
            support[r.cls].add(r.root)
    return support


def positives(observed):
    return {(r.cls, r.root) for r in observed if not r.replay and r.credit}


def calibrate(keys, support, assignment, fold, observed):
    """Only pass the non-evaluation labels. Class memberships are public."""
    require(fold in (0, 1) and all(assignment[r] != fold for k, r in observed),
            "evaluation leakage")
    bounds, records = {}, {}
    divisor = 20*2*2*len(support)  # 95%, two directions, two tails
    for k in keys:
        roots = support.get(k, set())
        sample = {r for r in roots if assignment[r] != fold}
        n, m = len(roots), len(sample)
        x = sum((k, r) in observed for r in sample)
        if n == m:
            bounds[k] = (F(0), F(1))
            continue
        a, b = interval(n, m, x, divisor)
        bounds[k] = (F(a, n-m), F(b, n-m))
        records[k] = [n, m, x, a, b]
    return bounds, records


def audit(records, assignment, fold, held_out):
    require(all(assignment[r] == fold for k, r in held_out), "mixed labels")
    by_class = defaultdict(int)
    for k, r in held_out:
        by_class[k] += 1
    failures = [k for k, (_, _, _, a, b) in records.items() if not a <= by_class[k] <= b]
    return dict(tested=len(records), failures=failures,
                nonvacuous=sum(a > 0 or b < n-m for n, m, x, a, b in records.values()),
                held_out_pairs=sum(n-m for n, m, x, a, b in records.values()))
