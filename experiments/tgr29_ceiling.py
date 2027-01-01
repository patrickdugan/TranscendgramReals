"""A universal ceiling on lower certificates that tilt only the template."""
from collections import Counter
from fractions import Fraction as F

from omega_bounds import require
from omega_rate import LN2_HI, LN2_LO, SCALE, log2_bounds
from tgr25_channel import prepare, prices
from tgr26_gibbs import G, isolated, log_box


def full_average(m, d, z, entry):
    """Average the exponential over ALL phases of this one legal action."""
    factor, cost = isolated(m, d, z, entry)
    for j, offsets in entry[-1]:
        if 37 <= j <= 42:
            ids = m.cycles[j]
            hist = Counter(sum(d[ids[(i+k) % len(ids)]] for i in offsets)
                           for k in range(len(ids)))
            mean, _, ratio, low = prices(z, tuple(sorted(hist.items())))
            factor *= ratio*z**(-low)
            cost += mean
    return factor, cost


def ceiling(m, channel):
    """Upper-bound sup_s -E_t log2 E_{a,phase} exp(-s f) by a tangent."""
    entries = prepare(m, channel)
    z = F(channel["tilt"])
    weights = [v for v, _, _ in channel["responses"]]
    require(z > 1 and weights, "positive tilt and nonempty family")
    q = [F(v, sum(weights)) for v in weights]
    lo = hi = elo = ehi = F(0)
    for p, d in m.support:
        row = [full_average(m, d, z, a) for a in entries]
        mass = sum(v*u for v, (u, _) in zip(q, row))
        mean = sum(v*u*x for v, (u, x) in zip(q, row))/mass
        den = mass*G//1
        l, h = log_box(den)
        lo -= p*(h+1+G//den)
        hi -= p*l
        elo += p*(mean*G//1)
        ehi += p*(1+mean*G//1)
    require(elo <= ehi <= 0 and 0 < lo <= hi, "tangent must slope down")
    left = lo*SCALE/(G*LN2_HI)
    right = hi*SCALE/(G*LN2_LO)-elo*log2_bounds(z)[1]/G

    def down(x):
        return F(x*10**15//1, 10**15)

    return dict(upper=-down(-right), at_tilt_lower=down(left),
                derivative=[down(elo/G), -down(-ehi/G)], tilt=channel["tilt"],
                responses=len(q))
