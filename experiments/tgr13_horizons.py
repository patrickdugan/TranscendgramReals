"""Check transferable noisy stopping policies and the budget-rescaling counterexample."""
from fractions import Fraction as F
from math import log2

from omega_bounds import require
from omega_noise_game import Game, P, Q, pwr, verify_tasks
from omega_noise_phase import transition
from omega_refresh import baseline
from omega_stopping import log_interval


def short_ratio(x, d, count):
    """Outward bounds on the factor for one use missing from count equal blocks."""
    require(0 < x < 1 and d >= 2 and count >= 1, "invalid short-block state")
    lo = hi = F(0)
    base = P+Q*x**d
    for j in range(1, count+1):
        a, b = pwr(x, d-F(1, j))
        lo += j*log_interval((P+Q*a)/base)[0]
        hi += j*log_interval((P+Q*b)/base)[1]
    return pwr(F(2), lo/count)[0], pwr(F(2), hi/count)[1]


def certify(d, k, total, x, stored=None):
    """Extend after d passes, hiding one short block in the remaining schedule."""
    require(d >= 2 and k >= 2 and 0 < x < 1, "interior horizon required")
    g = Game("direct", 4, F(1, 32), F(0))
    b, c = g.passes
    u, v = b**d, c**d
    left, right = short_ratio(x, d, k-1)
    require(1 < left <= right < 1/x, "bad continuation")
    t0, t1 = (-z for z in reversed(log_interval(x)))
    require(F(69, 100)*t0*(1-g.radius)**2 > g.radius**2, "mixed derivative")
    require(u*pwr(left, u)[0] >= v*x**(d-1)*pwr(x*right, v)[1], "retention orientation")
    risk = P*pwr(right, u)[1]+Q*x**d*pwr(x*right, v)[1]
    numerator = -(k-1)*log_interval(P+Q*x**d)[1]-log_interval(risk)[1]-total
    require(numerator > 0, "unhelpful price")
    gain = numerator/t1
    lower = F(1, 5)-2*g.radius+g.radius*gain/(d*k)
    control = baseline("direct", d*k, k, total, g.radius, False, stored)
    require(lower > control["balanced"][1], "no certified gain")
    return dict(n=d*k, draws=k, bits=total, x=x, shorten=(left, right),
                lower=lower, **control)


def blind_price(n, k, t):
    """Numerical view of the exact blind recurrence. Values are illustrative only."""
    require(1 <= k <= n and t > 0, "bad price")
    def value(d):
        return -log2(.6+.4*2**(-t*d))
    old = {i: value(i) for i in range(1, n+1)}
    for j in range(2, k+1):
        new = {}
        for count in range(j, n+1):
            best = value(count-j+1)+old[j-1]
            for i in range(j-1, count-1):
                slope = min(.4, max(0., (old[i+1]-old[i])/t))
                target = log2(2*(1-slope)/(3*slope))/t if slope else count
                s = min(count-i, max(count-i-1, target))
                best = max(best, value(s)+old[i]+(count-i-s)*(old[i+1]-old[i]))
            new[count] = best
        old = new
    return old[n]


def examples(saved=None):
    verify_tasks("direct")
    g = Game("direct", 4, F(1, 32), F(0))
    threshold = transition(g, None if saved is None else saved["transition"])
    require(threshold["bits"][1] < F(1, 4), "four-use control still adaptive")
    rows = []
    for i, (d, k, bits, x) in enumerate([
            (2, 3, F(3, 8), F(311, 500)),
            (2, 6, F(3, 4), F(311, 500)),
            (2, 12, F(3, 2), F(311, 500)),
            (3, 4, F(1, 2), F(729, 1000))]):
        rows.append(certify(d, k, bits, x, None if saved is None else saved["examples"][i]))
    return dict(transition=threshold, examples=rows)
