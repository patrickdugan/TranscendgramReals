"""Primal channels and dual bounds for a finite information budget in bits.

Decimal arithmetic only proposes witnesses. Integer logarithm enclosures and
rational inequalities independently certify every reported value.
"""

from decimal import Decimal, localcontext
from fractions import Fraction as F
from functools import lru_cache

from omega_bounds import dot, rational, require

TOLERANCE = F(1, 10**12)
SCALE = 1 << 94
TERMS = 32
UNIFORM = (1,)*5


def ln_scaled(x):
    """Floor each term of 2*atanh((x-1)/(x+1)) separately, for 1<=x<=2."""
    require(1 <= x <= 2, "logarithm reduction failed")
    u, v = x.numerator-x.denominator, x.numerator+x.denominator
    n, d, total = 2*SCALE*u, v, 0
    for i in range(1, 2*TERMS, 2):
        total += n//(d*i)
        n *= u*u
        d *= v*v
    # Tail <= 2*(1/3)^65 / (65*(1-1/9)) < 1/SCALE.
    return total, total+TERMS+1


LN2_LO, LN2_HI = ln_scaled(F(2))


@lru_cache(4096)
def log2_bounds(x):
    x = rational(x)
    require(x > 0, "nonpositive logarithm")
    k = x.numerator.bit_length()-x.denominator.bit_length()
    y = x*F(2)**(-k)
    if y < 1:
        y *= 2
        k -= 1
    if y == 1:
        return F(k), F(k)
    lo, hi = ln_scaled(y)
    return k+F(lo, LN2_HI), k+F(hi, LN2_LO)


def distribution(counts):
    require(len(counts) == 5 and all(type(n) is int and n >= 0 for n in counts)
            and sum(counts) and list(counts) == sorted(counts, reverse=True), "invalid tickets")
    return tuple(F(n, sum(counts)) for n in counts)


def information_upper(p):
    return sum(x*log2_bounds(5*x)[1] for x in p if x)


def endpoints(rows):
    hidden = min(range(len(rows)), key=lambda i: sum(rows[i]))
    public = min(range(len(rows)), key=lambda i: (rows[i][0], -rows[i].count(rows[i][0])))
    tickets = tuple(int(v == rows[public][0]) for v in rows[public])
    return hidden, public, tickets


def certify(rows, bits, proof):
    """Check a rational inequality against every posterior and one feasible channel."""
    bits = rational(bits)
    require(bits >= 0 and all(tuple(sorted(v)) == v and len(v) == 5 for v in rows),
            "invalid information game")
    hidden, public, _ = endpoints(rows)
    lower = rows[public][0] if bits else sum(rows[hidden])/5
    if "inverse" in proof:
        t = F(proof["inverse"])
        require(t > 0 and len(proof["reference"]) == len(rows), "invalid dual")
        support = []
        for costs, counts in zip(rows, proof["reference"]):
            p = distribution(counts)
            require(min(p) > 0, "singular dual")
            support.extend(c+(log2_bounds(5*x)[0]-bits)/t for c, x in zip(costs, p))
        lower = max(lower, min(support))
    total = used = upper = F(0)
    require(1 <= len(proof["channel"]) <= 2, "invalid time sharing")
    for part in proof["channel"]:
        w, i = F(part["weight"]), part["mode"]
        require(w > 0 and type(i) is int and 0 <= i < len(rows), "invalid channel")
        p = distribution(part["tickets"])
        total += w
        used += w*information_upper(p)
        upper += w*dot(p, rows[i])
    require(total == 1 and used <= bits, "channel exceeds information budget")
    require(0 <= upper-lower <= TOLERANCE, "information bounds did not close")
    return lower, upper


def decimal(x):
    return Decimal(x.numerator)/x.denominator


def tilt(rows, bits):
    """Bisection on the active log-partition slope, including crossings."""
    with localcontext() as ctx:
        ctx.prec = 36
        ln2 = Decimal(2).ln()
        five = Decimal(5).ln()
        # Keep proposals away from singular endpoints. Only the exact
        # inequalities in certify() decide whether these proposals work.
        target = max(decimal(bits), Decimal("1e-24"))*ln2
        table = [tuple(decimal(c)*ln2 for c in row) for row in rows]

        def trial(t):
            candidates = []
            for row in table:
                raw = [(-min(Decimal(100), t*(c-row[0]))).exp() for c in row]
                z = sum(raw)
                log_z = z.ln()-five-t*row[0]
                cost = sum(c*x for c, x in zip(row, raw))/z
                candidates.append((log_z, -t*cost-log_z, raw))
            return max(candidates)[1], [r[-1] for r in candidates]

        lo, hi = Decimal(0), Decimal(1)
        while trial(hi)[0] < target and hi < 2**60:
            hi *= 2
        for _ in range(80):
            mid = (lo+hi)/2
            if trial(mid)[0] < target:
                lo = mid
            else:
                hi = mid
        t = (lo+hi)/2
        counts = [tuple(1+int(x*(1 << 96)) for x in raw) for raw in trial(t)[1]]
        return F(t), counts


def part(i, counts, weight=F(1)):
    return dict(mode=i, tickets=counts, weight=weight)


def solve(rows, bits):
    """Return an independently replayable upper channel and lower certificate."""
    bits = rational(bits)
    require(bits >= 0, "negative information")
    hidden, public, tickets = endpoints(rows)
    if not bits:
        proof = dict(channel=[part(hidden, UNIFORM)])
    elif information_upper(distribution(tickets)) <= bits:
        proof = dict(channel=[part(public, tickets)])
    else:
        t, refs = tilt(rows, bits)
        offers = []
        for i, counts in [(hidden, UNIFORM), (public, tickets), *enumerate(refs)]:
            p = distribution(counts)
            offers.append((information_upper(p), dot(rows[i], p), i, counts))
        candidates = []
        for a, x, i, first in offers:
            if a <= bits:
                candidates.append((x, [part(i, first)]))
                for b, y, j, second in offers:
                    if a < bits < b:
                        w = (b-bits)/(b-a)
                        candidates.append((w*x+(1-w)*y, [part(i, first, w), part(j, second, 1-w)]))
        proof = dict(inverse=t, reference=refs, channel=min(candidates, key=lambda c: c[0])[1])
    low, high = certify(rows, bits, proof)
    return dict(bits=bits, lower=low, upper=high, proof=proof)
