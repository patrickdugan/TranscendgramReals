"""A sharp affine region for the joint TV and leakage game, specialist +/-1."""

from decimal import Decimal, localcontext
from fractions import Fraction as F

from omega_allocation import Block, atoms
from omega_bounds import dot, require
from omega_leakage import SPECIAL
from omega_rate import decimal, distribution, information_upper, log2_bounds

ROWS = atoms(Block(SPECIAL, F(0)), True)
BASE = F(3, 40)
LEFT, RIGHT = F("46.04642060889"), F("46.04642060890")
PRICES = (F(45), LEFT, RIGHT, F(47))


def propose(t, costs):
    with localcontext() as ctx:
        ctx.prec = 40
        factor = -decimal(t)*Decimal(2).ln()
        return tuple(1+int((factor*decimal(c-costs[0])).exp()*(1 << 100)) for c in costs)


def enclose(t, row, counts):
    """Enclose min_p (p.cost + KL(p||uniform)/t) without exponentials."""
    p = distribution(counts)
    lo = min(c+log2_bounds(5*x)[0]/t for c, x in zip(row.costs, p))
    hi = dot(row.costs, p)+information_upper(p)/t
    require(0 <= hi-lo < F(1, 10**22), "loose partition bound")
    return lo, hi


def verify_face(refs):
    tables = [[enclose(t, r, p) for r, p in zip(ROWS, line, strict=True)]
              for t, line in zip(PRICES, refs, strict=True)]
    before, left, right, after = tables
    require([(r.mode, r.radius) for r in ROWS] ==
            [(0, 0), (0, F(3, 80)), (0, F(3, 64)),
             (1, 0), (1, F(3, 104)), (1, F(3, 64))], "unexpected modes")

    def price(table, i):
        lo, hi = table[i]
        return (BASE-hi)/ROWS[i].radius, (BASE-lo)/ROWS[i].radius

    require(price(left, 1)[0] > price(left, 5)[1]
            and price(right, 1)[1] < price(right, 5)[0], "no certified crossing")
    low, high = price(left, 1)[0], price(right, 1)[1]
    # phi is nonincreasing in t. The TV price supported by mode 1 increases.
    require(all(right[j][0]+low*ROWS[j].radius > BASE for j in (2, 3, 4)),
            "another mode can undercut the face")
    # As a function of 1/t, phi is concave with derivative equal to the
    # information of the minimizing posterior. Use two exterior secants.
    few = (right[1][1]-after[1][0])/(1/RIGHT-1/PRICES[-1])
    many = (before[5][0]-left[5][1])/(1/PRICES[0]-1/LEFT)
    require(few < F(1, 5) and many > 2, "insufficient spread in information")
    # The whole rectangle fits in the convex hull of the three contacts.
    lower = (BASE-F(6, 5)/LEFT)/high
    upper = (BASE-F(1, 2)/RIGHT)/low
    require(F(6, 5)*ROWS[5].radius/2 == F(9, 320) < lower
            and upper < ROWS[1].radius, "tie leaves the face")
    return dict(inverse=(LEFT, RIGHT), tv_price=(low, high),
                low_rate_upper=few, high_rate_lower=many, tie_range=(lower, upper))


def face():
    refs = [[propose(t, r.costs) for r in ROWS] for t in PRICES]
    return dict(tickets=refs, **verify_face(refs))
