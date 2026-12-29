"""Four uses, two draws. Certify a single transition over every leakage budget."""

from fractions import Fraction as F

from omega_bounds import require
from omega_noise_upper import cover, divergence
from omega_rate import log2_bounds
from omega_stop_witness import EPS, power_upper
from omega_stopping import P, Q, log_interval


def tilted(x, j):
    return Q*x**j/(P+Q*x**j)


def update(y, factor):
    return y*factor/(1-y+y*factor)


def sign(g, x):
    """Sign of t times the incentive to extend on two passes."""
    b, c = g.passes
    high = update(tilted(x, 2), (c/b)**2)
    l, h = log_interval(x)
    a, d = log_interval((P+Q*x)/(P+Q*x*x))
    return -h*high-d, -l*high-a


def bracket(g):
    lo, hi = F(0), F(1)
    for _ in range(48):
        mid = (lo+hi)/2
        low, high = sign(g, mid)
        if low > 0:
            hi = mid
        elif high < 0:
            lo = mid
        else:
            break
    return lo, hi


def transition(g, stored=None):
    require(g.n == 4 and not g.idle and g.flip < F(1, 2), "expected informative fixed cap")
    if stored is None:
        lo, hi = bracket(g)
    else:
        lo, hi = map(F, stored["x"])
    require(0 < lo < hi < 1 and sign(g, lo)[1] < 0 < sign(g, hi)[0],
            "bad threshold bracket")
    b, c = g.passes
    fail = (1-c)/(1-b)
    # To the right in price, even a failure cannot favor stopping at the first use.
    require((1+tilted(hi, 3)/tilted(hi, 2))/2 <= fail, "large-price early stop")
    y0, y1 = tilted(lo, 2), tilted(hi, 2)
    low, high = 2*divergence(y1)[0], 2*divergence(y0)[1]
    require(high-low < F(1, 10**12), "threshold unresolved")
    # Below the transition hold the initial channel fixed on a short interval.
    end = -log2_bounds(hi)[1]*F(19, 20)
    x = power_upper(-end)
    early = log_interval((P+Q*x**2)/(P+Q*(x-EPS)**3))[1]/end
    require(early <= update(y0, fail), "intermediate-price early stop")
    mesh = cover(g, low, 4*y0, end, None if stored is None else stored["mesh"])
    return dict(x=(lo, hi), bits=(low, high), end=end, mesh=mesh)
