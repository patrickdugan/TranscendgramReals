"""OMEGA-11. Exact two-level stopping game and rational capacity brackets."""

from fractions import Fraction as F
from functools import lru_cache
from math import comb, log2

from omega_bounds import rational, require
from omega_channel import canonical_response
from omega_leakage_proof import LIMIT, MODES, primary, prove, scores
from omega_rate import log2_bounds

P = F(3, 5)
Q = 1-P
UNEDITED = ("direct", "specialist")
WIDTH = F(1, 10**11)


def inputs(n, k, bits):
    require(type(n) is type(k) is int and 1 <= k <= n and rational(bits) >= 0,
            "need 1 <= draws <= rounds and a nonnegative bit budget")


@lru_cache(None)
def check_lift(name):
    """Lift the adverse strategy to every eligible input, not just the five omissions."""
    require(name in UNEDITED, "expected an unedited two-level family")
    prove(name)
    r, = MODES[name]
    require(r.capacity >= LIMIT and r.premium == 0, "two-level range")
    checks = []
    for rho in (F(0), LIMIT):
        law, ids, _ = canonical_response(name, rho, 0)
        vals = scores("individual", law, primary("individual")[ids])
        floor = r.base-2*rho
        require(sorted(vals[-1]) == [floor]*3+[floor+rho]*2, "wrong omission scores")
        other = max(max(row) for row in vals[:-1])
        require(other <= floor, "response leaves an unprotected competitor")
        checks.append(dict(radius=rho, lowest_macro=floor, best_other=other))
    return checks


def moment(n, k, x):
    """C and its elasticity x C'/C, without cancellation at either endpoint."""
    c = slope = 0
    for j in range(n+1):
        mass = comb(n, j)*x**(n-j)*(1-x)**j
        c += mass*P**min(j, k)
        if j < k:
            slope += mass*P**j*(n-j)*Q
    return c, slope/c


def log_interval(x):
    """Outward round large rationals before invoking the 09 integer log checker."""
    require(x > 0, "log domain")
    scale = 1 << max(108, 108+x.denominator.bit_length()-x.numerator.bit_length())
    a = int(x*scale)
    return log2_bounds(F(a, scale))[0], log2_bounds(F(a+1, scale))[1]


def price_interval(n, k, x):
    c, e = moment(n, k, x)
    a, b = log_interval(x)
    l, h = log_interval(c)
    return e*a-h, e*b-l, e


def reference(n, k, bits):
    """Floating proposals are accepted only after checking the exact information signs."""
    inputs(n, k, bits)
    if not bits:
        return dict(endpoint="private")
    if bits >= k*log2_bounds(1/P)[1]:
        return dict(endpoint="public")
    low, high = 0., 1.
    for _ in range(54):
        mid = (low+high)/2
        c, e = moment(n, k, mid)
        if e*log2(mid)-log2(c) > float(bits):
            low = mid
        else:
            high = mid
    center = F((low+high)/2)
    for j in range(49, 36, -1):
        eps = F(1, 1 << j)
        a, b = center-eps, center+eps
        if (a > 0 and b < 1 and price_interval(n, k, a)[0] >= bits
                and price_interval(n, k, b)[1] <= bits):
            return dict(left=a, right=b)
    # Near a saturation endpoint a bracketing point can be indistinguishable
    # from 0 or 1 in binary64. Fall back to exact sign checks.
    a, b = F(0), F(1)
    for _ in range(64):
        x = (a+b)/2
        l, u, _ = price_interval(n, k, x)
        if l >= bits:
            a = x
        elif u <= bits:
            b = x
        elif b-a < F(1, 10**12):
            break
        else:
            # Retry at two neighboring points in a near-flat region.
            for y in ((a+x)/2, (x+b)/2):
                l, u, _ = price_interval(n, k, y)
                if l >= bits:
                    a = y
                if u <= bits:
                    b = y
    return dict(left=a, right=b)


def policy_parameter(proof):
    """Use the priced lower bound's interior point even if the bracket touches 1."""
    if "right" not in proof:
        return None
    b = F(proof["right"])
    return b if b < 1 else F(proof["left"])


def bound(n, k, bits, proof):
    """Return a bracket for the fraction of favorable (one-unit) scores."""
    inputs(n, k, bits)
    if proof.get("endpoint") == "private":
        require(not bits, "positive allowance")
        return Q, Q
    if proof.get("endpoint") == "public":
        require(bits >= k*log2_bounds(1/P)[1], "cannot saturate yet")
        return F(0), F(0)
    a, b = F(proof["left"]), F(proof["right"])
    require(0 <= a < b <= 1, "bad price bracket")
    if a:
        l, _, _ = price_interval(n, k, a)
        require(l >= bits, "left information too small")
    if b < 1:
        _, h, t = price_interval(n, k, b)
        require(h <= bits, "right information too large")
    else:
        t = n*Q
    # At the right endpoint the responding channel also fits the bit budget.
    x = policy_parameter(proof)
    if x:
        lo = (log_interval(moment(n, k, x)[0])[1]+bits)/log_interval(x)[0]
        lo = max(F(0), lo)
    else:
        lo = F(0)
    require(0 <= lo <= t and 0 <= t-lo <= n*WIDTH, "unresolved stopping price")
    return lo/n, t/n


def stop_game(n, k, bits):
    proof = reference(n, k, bits)
    low, high = bound(n, k, bits, proof)
    return dict(rounds=n, draws=k, bits=bits, lower=low, upper=high, proof=proof)


def transfer(name, rho, fraction):
    require(name in UNEDITED and 0 <= rational(rho) <= LIMIT, "outside two-level family")
    return MODES[name][0].base-2*rho+rho*fraction


def compare_coin(x, score, base, rho, rng, idle=0):
    """Refresh unless a uniform draw falls below x**power / (P+Q*x)**idle."""
    require(0 < rational(x) < 1 and rational(rho) > 0, "need an interior price and shift")
    power = 1-(rational(score)-rational(base))/rho
    require(0 <= rational(idle) <= 1, "invalid idle exponent")
    if power <= 0:
        return False
    if power == 1 and not idle:
        return rng.randrange(x.denominator) >= x.numerator
    # Compare a uniform binary expansion with x**power. The logarithmic
    # intervals avoid huge integer exponents for large rational scores.
    from decimal import Context, Decimal, ROUND_HALF_EVEN
    a, b = x.numerator, x.denominator
    z = P+Q*x
    j = prefix = 0
    while True:
        j += 1
        bits = 64*j
        prefix = (prefix << 64) + rng.getrandbits(64)
        ctx = Context(prec=32*j, rounding=ROUND_HALF_EVEN)

        def bounds(v, d):
            z = ctx.ln(Decimal(v))
            return F(ctx.next_minus(z))*d, F(ctx.next_plus(z))*d

        al, ah = bounds(a, power)
        bl, bh = bounds(b, power)
        if idle:
            ul, uh = bounds(z.numerator, idle)
            vl, vh = bounds(z.denominator, idle)
            al, ah, bl, bh = al+vl, ah+vh, bl+ul, bh+uh
        ll, lh = bounds(2, bits)
        if prefix and bounds(prefix, 1)[0]-lh > ah-bl:
            return True
        if bounds(prefix+1, 1)[1]-ll < al-bh:
            return False
