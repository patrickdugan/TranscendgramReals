from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from omega_rate import LN2_LO, SCALE

from omega_bounds import require
from omega_rate import log2_bounds
from tgr19_game import unpack_hits
from tgr21_bounds import deviation

GRID = 10**12


def ceil(x):
    return -(-x*GRID//1)


@lru_cache(None)
def prices(z, hist):
    """Uniform translations tilted by z to the negative selected duration."""
    low = min(v for v,n in hist)
    w = [(v,n*z**(low-v)) for v,n in hist]
    norm = sum(p for v,p in w)
    mean = sum(v*p for v,p in w)/norm
    n = sum(c for v,c in hist)
    bits = (low-mean)*log2_bounds(z)[0] + log2_bounds(n/norm)[1]
    return mean, bits, norm/n, low


def prepare(m, channel):
    blocks = m.mixed + [b for group in m.iso.values() for b in group]
    compiled = []
    for weight,j,raw in channel["responses"]:
        require(type(weight) is int and weight>0 and j in range(4), "invalid response")
        hits = unpack_hits(raw,len(m.mu))
        require(deviation(blocks,m.records,hits)==0, "pooled counts")
        base = -3663
        selected = set()
        for b in blocks:
            on = [i for i,k in b if i in hits]
            if not on:
                continue
            hits.difference_update(on)
            base -= max(m.refs[j][i] for i in on)
            if any(i in m.active for i in on):
                require(len(on)==1, "multiple moving hits")
                selected.add(on[0])
            else:
                base += max(m.mu[i] for i in on)
        require(not hits, "non-task labels")
        cycles = [(j,[k for k,i in enumerate(ids) if i in selected])
                  for j,ids in enumerate(m.cycles)]
        compiled.append((base,selected-m.index.keys(),[(j,o) for j,o in cycles if o]))
    return compiled


def components(m,d,z,entry):
    base,free,cycles = entry
    cost = power = base+sum(d[i] for i in free)
    bits = F(0)
    factor = F(1)
    extra = [0]*43
    for j,offsets in cycles:
        ids = m.cycles[j]
        n = len(ids)
        values = [sum(d[ids[(k+s)%n]] for k in offsets) for s in range(n)]
        if j == 42:
            extra = values
        elif 37 <= j <= 41:
            avg = F(sum(values),n)
            cost += avg
            power += avg
        else:
            mean,info,ratio,low = prices(z,tuple(sorted(Counter(values).items())))
            cost += mean
            power += low
            bits += info
            factor *= ratio
    return cost,bits,power,factor,extra


def corrections(m,d,actions):
    """Second moments and uniform range for the five remaining mixed shifts."""
    values = []
    for _,_,selection in actions:
        offsets = dict(selection)
        row = []
        for j in range(37,42):
            ids = m.cycles[j]
            n = len(ids)
            pay = [sum(d[ids[(k+s)%n]] for k in offsets.get(j,())) for s in range(n)]
            row.append([180*v-180*sum(pay)//n for v in pay])
        values.append(row)
    pair,limit = [],0
    for a,x in enumerate(values):
        for b,y in enumerate(values[:a]):
            diff = [[u-v for u,v in zip(xx,yy)] for xx,yy in zip(x,y)]
            limit = max(limit,sum(map(max,diff)),-sum(map(min,diff)))
            pair.append((a,b,sum(sum(u*u for u in g)*(180//len(g)) for g in diff)))
    return pair,F(limit,180)


def upper(m,channel):
    """Bound KL to the published law on response types and independent translations."""
    from decimal import Decimal, localcontext
    z = F(channel["tilt"])
    require(z>1, "tilt")
    actions = prepare(m,channel)
    weights = [w for w,_,_ in channel["responses"]]
    prior = [F(w,sum(weights)) for w in weights]
    cost = rate = variance = limit = F(0)
    with localcontext() as ctx:
        ctx.prec = 38
        def dec(x):
            return Decimal(x.numerator)/Decimal(x.denominator)
        for p,d in m.support:
            pairs,bound = corrections(m,d,actions)
            limit = max(limit,bound)
            tables = [components(m,d,z,a) for a in actions]
            # Proposal only. The channel uses the resulting integer weights.
            bases = [dec(q*f)*dec(z)**(-dec(power))
                     for q,(_,_,power,f,_) in zip(prior,tables)]
            for s in range(43):
                tickets = [max(1,round(GRID*b*dec(z)**(-extra[s])))
                           for b,(_,_,_,_,extra) in zip(bases,tables)]
                total = sum(tickets)
                variance += p*F(sum(tickets[a]*tickets[b]*v for a,b,v in pairs)*GRID
                                // (total*total*180**3),GRID)
                c = r = 0
                for w,q,(pay,info,_,_,extra) in zip(tickets,prior,tables):
                    c += w*ceil(pay+extra[s])
                    r += w*ceil(info+log2_bounds(F(w,total)/q)[1])
                cost += p*ceil(F(c,total*GRID))
                rate += p*ceil(F(r,total*GRID))
    cost,rate,variance = cost/(43*GRID),rate/(43*GRID),variance/43
    # Use a lower bound on variance to choose a safe tilt. The KL debit
    # requires the matching upper bound, at most one grid unit higher.
    require(variance>0 and cost>0, "correction direction")
    gamma = cost/variance
    radius = gamma*limit
    require(radius<1, "negative response probability")
    rate += (variance+F(1,GRID))*gamma**2*(F(1,2)+radius/(6*(1-radius)))*F(SCALE,LN2_LO)
    return dict(rate=F(ceil(rate),GRID),margin_upper=3663,correction=gamma,
                variance_lower=variance, maximum_change=radius)
