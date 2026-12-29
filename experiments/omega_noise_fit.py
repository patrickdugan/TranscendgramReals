"""Small floating search for policy parameters. The verifier uses no optimizer."""

from fractions import Fraction as F
from math import exp, log

from omega_noise_upper import SCALE


def propose(g, bits):
    h, m = g.n-2, float(g.idle)
    b, c = (float(v)**h for v in g.passes)
    p, q = .6, .4

    def at(a):
        x = exp(-a)
        z, w = p+q*x, p+q*x*x
        r = log(z/w)
        d = r-a

        def evaluate(base, extra):
            u, v = base+extra*b, base+extra*c
            low, high = p*exp(r*u), q*exp(-h*a+d*v)
            val = -log(w*(low+high))+m*log(z)
            y = high/(low+high)
            s, t = q*x/z, 2*q*x*x/w
            use = t+(s-t)*((1-y)*u+y*v)+y*(h+v)-m*s
            return val, val-a*use, base, extra

        def segment(a0, a1, db, de):
            # The logarithmic derivative along an edge has at most one zero.
            u, v = a0+a1*b, a0+a1*c
            du, dv = db+de*b, db+de*c
            step = (log(q*(-d)*dv/(p*r*du))-h*a+d*v-r*u)/(r*du-d*dv)
            step = min(1., max(0., step))
            return evaluate(a0+step*db, a1+step*de)

        best = segment(0., 0., 0., 1.)
        if h == 1:
            best = max(best, segment(0., 1., 1., -1.))
        return best

    lo, hi = 1e-6, 6.
    for _ in range(55):
        mid = (lo+hi)/2
        _, info, base, extra = at(mid)
        if info > float(bits)*log(2):
            hi = mid
        else:
            lo = mid
    if b == c:
        # Completely randomized bits give no evidence. Use a private coin alone.
        base, extra = base+extra*b, 0.

    def ticket(v):
        return F(round(v*SCALE), SCALE)

    return dict(x=ticket(exp(-mid)), base=ticket(base), extra=ticket(extra))
