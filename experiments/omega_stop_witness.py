"""OMEGA-11. Finite action-aware stopping witnesses for fixed and pooled shift."""

from decimal import Decimal, localcontext
from fractions import Fraction as F
from functools import lru_cache

from omega_allocation import Block, atoms, certify, solve
from omega_adaptive import SPECIAL, experiment
from omega_bounds import rational, require
from omega_leakage_proof import actions
from omega_rate import decimal, log2_bounds
from omega_stopping import log_interval

EPS = F(1, 1 << 72)
# Inverse information price and TV price proposals. Exact checks below
# determine if a proposal certifies improvement.
EXAMPLES = (
    (False, F(1, 32), F(7, 4), F("35.25"), F(0)),
    (False, F(1, 32), F(2), F("35.25"), F(0)),
    (False, F(7, 200), F(6, 5), F("34.5"), F(0)),
    (True, F(1, 32), F(3, 2), F("32.25"), F("1.692")),
    (True, F(3, 100), F(7, 4), F("32.5"), F("1.702")),
)


@lru_cache(1024)
def power_upper(y):
    """Enclose 2**y from above with absolute error <= EPS for the witnesses."""
    y = rational(y)
    require(-200 <= y <= 48, "power outside response range")
    if y.denominator == 1:
        return F(2)**y.numerator
    with localcontext() as ctx:
        ctx.prec = 55
        result = (decimal(y)*Decimal(2).ln()).exp()
        v = F(result)+EPS/2
    require(log2_bounds(v)[0] >= y and (v <= EPS or log2_bounds(v-EPS)[1] <= y),
            "power enclosure failed")
    return v


def average(v):
    return sum(v)/len(v)


def split(w, a, b):
    """Minimize the upper bound on the exponential cost; b <= a."""
    require(0 < b <= a, "impossible continuation costs")
    return min((b*z+a*average([max(F(0), x-z) for x in w]), z)
               for z in (F(0), *w))


@lru_cache(32)
def coefficients(pooled, radius, inverse, price):
    require(inverse > 0 and price >= 0 and (pooled or price == 0), "inadmissible prices")
    rows = atoms(Block(SPECIAL, radius), pooled)
    exp = [tuple(power_upper(-inverse*(x+price*r.radius)) for x in r.costs) for r in rows]
    one = max(average(row) for row in exp)
    two = max(average([v*v for v in row]) for row in exp)
    keep = one*one
    # A second enclosure is used by the live stopping rule on observing an
    # arbitrary response. Its possible excess contributes at most two*EPS.
    risk = max(split(row, two, keep)[0] for row in exp)+two*EPS
    return two, keep, risk


def guaranteed(pooled, radius, bits, inverse, price):
    _, _, risk = coefficients(pooled, radius, inverse, price)
    return (-log_interval(risk)[1]-bits)/(3*inverse)-price*radius


def omission_scores(comparator, law):
    """All five counterfactual gaps. The only private input is the actual omission."""
    from omega_leakage_proof import primary
    require(len(law) == 100 and sum(law) == 1 and min(law) >= 0, "bad law")
    b = primary("individual")[tuple(comparator)]

    def score(a):
        return sum(x for j, x in enumerate(law) if (a.solved >> j) & 1)

    base = score(b)
    return tuple(score(a)-base for a in actions("individual")[-1])


def should_keep(example, scores, actual_index, charged_radius, rng):
    """After the first score, keep for one more use with this private coin."""
    pooled, radius, _, t, price = example
    two, keep, risk = coefficients(pooled, radius, t, price)
    w = tuple(power_upper(-t*(v+price*charged_radius)) for v in scores)
    value, z = split(w, two, keep)
    require(value <= risk, "response outside the certified envelope")
    p = min(F(1), z/w[actual_index])
    return rng.randrange(p.denominator) < p.numerator


def example_witness(args, supplied=None):
    pooled, rho, bits, t, price = args
    lower = guaranteed(*args)
    schedule = experiment((1, 2), bits, pooled, rho)
    proof = solve(schedule)["proof"] if supplied is None else supplied
    low, high = certify(schedule, proof)
    require(high < 0 < lower, "missing reversal")
    return dict(pooled=pooled, radius=rho, bits=bits, inverse=t, tv_price=price,
                lower=lower, balanced=(low, high), proof=proof)
