"""Direct bound on margin for a specified phase-dependent channel."""
from collections import defaultdict
from fractions import Fraction as F

from omega_bounds import require
from omega_rate import LN2_LO, LN2_HI, SCALE, log2_bounds
from tgr25_channel import prepare
from tgr26_gibbs import G, histograms, row_tables, log_box


def at_budget(m,channel,budget):
    """Upper bound for any family and lower bound only for this family."""
    actions = prepare(m,channel)
    weights = [w for w,a,r in channel["responses"]]
    q = [F(w,sum(weights)) for w in weights]
    n = len(q)
    z = F(channel["tilt"])
    require(z>1, "tilt")
    grouped = defaultdict(list)
    for p,d in m.support:
        grouped[tuple(bytes(d[i] for i in ids) for ids in m.cycles[37:43])].append((p,d))
    lo = hi = elo = ehi = F(0)
    totals = [F(0)]*n
    for group in grouped.values():
        hist = histograms(m,group[0][1],actions)
        values = [set(x[i] for x,_ in hist) for i in range(n)]
        mult = sum(k for _,k in hist)
        for p,d in group:
            tables = row_tables(m,d,z,actions,q,values)
            ll = hh = low = high = 0
            out = [0]*n
            for row,k in hist:
                terms = [a[x] for a,x in zip(tables,row)]
                den = sum(v for v,_ in terms)
                num = sum(x for _,x in terms)
                l,h = log_box(den)
                ll -= k*(h+1+n*G//den)
                hh -= k*l
                low += k*(num*G//(den+n if num>=0 else den))
                high += k*(1+(num+n)*G//(den if num+n>=0 else den+n))
                for i,(v,_) in enumerate(terms):
                    out[i] += k*(1+(v+1)*G//den)
            scale = p/(mult*G)
            lo += scale*ll
            hi += scale*hh
            elo += scale*low
            ehi += scale*high
            for i,v in enumerate(out):
                totals[i] += scale*v
    ratio = max(v/p for v,p in zip(totals,q))
    require(ratio>=1 and lo>0 and 0<=elo<=ehi, "expected positive excess")
    jlo,jhi = lo*SCALE/LN2_HI, hi*SCALE/LN2_LO
    sl,sh = log2_bounds(z)
    rate = jhi-elo*sl
    gap = jlo-log2_bounds(ratio)[1]-budget
    lower = gap/(sh if gap>=0 else sl)
    require(rate<=budget and lower<=ehi, "infeasible budget")
    def down(x):
        return F(x*10**15//1,10**15)
    return dict(family_excess_lower=down(lower),excess_upper=-down(-ehi),
                rate_upper=-down(-rate),max_ratio=-down(-ratio))


def boundary(m,channel):
    weights = [19320135862171,12623218733262,3922360013304,5538601792736,13500959144899,
               8676224611832,21816709646179,6900330718207,7701459477411]
    witness = dict(tilt="1.0385817741586723",
                   responses=[[w,a,r] for w,(_,a,r) in zip(weights,channel["responses"],strict=True)])
    return at_budget(m,witness,F(7,20))
