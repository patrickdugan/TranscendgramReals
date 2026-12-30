"""Rigorous log-moment bounds for all posterior responses to the pinned draw."""
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations

from omega_bounds import require
from omega_rate import LN2_HI, LN2_LO, SCALE, log2_bounds

UNIT = 10**14
PREC = 10**30


def ceil(x):
    return -(-x//1)


@lru_cache(20000)
def exp_box(x):
    """Rational enclosure of exp(x). Reduce to [0,1] before a positive series."""
    x = F(x)
    if x < 0:
        lo,hi = exp_box(-x)
        return F(1,hi),F(1,lo)
    require(x <= 32, "argument outside series")
    p,q = x.numerator,32*x.denominator
    term = total = PREC
    for j in range(1,30):
        term = term*p//(q*j)
        total += term
    # Each floor costs less than two final units, and 2/30! < 1/PREC.
    a,b = total,total+61
    for _ in range(5):
        a,b = a*a//PREC, -(-b*b//PREC)
    return F(a,PREC),F(b,PREC)


@lru_cache(30000)
def log_up(v):
    # Cap denominator size before using the inherited rigorous log routine.
    u = F(ceil(v*PREC), PREC)
    hi = log2_bounds(u)[1]
    return ceil(hi*UNIT*(LN2_HI if hi>=0 else LN2_LO)/SCALE)


def shifts(row, offsets):
    n = len(row)
    return [sum(row[(a+b)%n] for b in offsets) for a in range(n)]


@lru_cache(10000)
def moment(row, k, s):
    """Upper log MGF on a 1/UNIT grid. Maximize over item subsets of size k."""
    n = len(row)
    if not k:
        return 0
    if n>11:
        require(n in (47,190) and max(row)-min(row)<=1
                and tuple(sorted(row,reverse=True)) == row, "large orbit")
        subsets = [range(k)]
    else:
        subsets = ((0,)+tail for tail in combinations(range(1,n),k-1))
    best = max(sum(exp_box(-s*x)[1] for x in shifts(row,ids)) for ids in subsets)
    return log_up(best/n)


@lru_cache(2000)
def bonus(row,s):
    """Upper log MGF of the centered contribution for any cyclic subset."""
    n = len(row)
    if n <= 11:
        return max(moment(row,k,s)+ceil(UNIT*s*k*sum(row)/n) for k in range(n+1))
    require(n==43, "unexpected moving mixed cycle")
    avg = F(sum(row),n)
    corr = [sum(v*row[(i+j)%n] for i,v in enumerate(row)) for j in range(22)]
    kernel = [max(corr[j:]) for j in range(22)]
    bound = 0
    for k in range(1,22):
        # Even nonincreasing majorant of the autocorrelation on the circle.
        peak = k*kernel[0]+2*sum((k-i)*kernel[i] for i in range(1,k))
        var = s*s*(F(peak,n)-(k*avg)**2)
        vals = sorted(row)
        top = s*max(k*avg-sum(vals[:k]),sum(vals[-k:])-k*avg)
        require(var>=0 and top>0, "variance bound")
        upper = (var*exp_box(top)[1]+top*top*exp_box(-var/top)[1])/(var+top*top)
        bound = max(bound,log_up(upper))
    return bound


def endpoints(rows,s,quota):
    """Two extreme allocations dominate the other exponentiated LM columns."""
    pairs = sorted(set(rows))
    require(len(pairs)==2, "two-state reduction")
    def vector(k):
        return tuple(moment(x,k,s)+moment(y,quota-k,s) for x,y in pairs)
    low,high = quota-190,47
    points = [vector(k) for k in range(low,high+1)]
    for v in points[1:-1]:
        # Chord domination, with a separate interval for each exponential.
        left,right = F(0),F(1)
        for x,y,z in zip(points[0],points[-1],v):
            a,b = exp_box(F(x,UNIT))[0],exp_box(F(y,UNIT))[0]
            c = exp_box(F(z,UNIT))[1]
            require(a!=b, "degenerate chord")
            if a < b:
                left = max(left,(c-a)/(b-a))
            else:
                right = min(right,(c-a)/(b-a))
        require(left<=right, "interior LM allocation needed")
    return {low:points[0],high:points[-1]},pairs


def design(m, ref, k14, s):
    """Return rows b[t], U[t] and exact cardinalities for b + U h, h binary."""
    r = m.refs[ref]
    ds = [d for _,d in m.support]
    fixed = [(m.fixed[ref]-3663)*UNIT*s for d in ds]
    require(all(c.denominator==1 for c in fixed), "coefficient grid")
    b = [-int(c) for c in fixed]
    cols,sets = [],[]
    def add_part(ids):
        rows = [tuple(d[i]-r[i] for i in ids) for d in ds]
        prev = [0]*len(ds)
        for k in range(1,len(ids)+1):
            now = [moment(row,k,s) for row in rows]
            cols.append([a-c for a,c in zip(now,prev)])
            prev = now
    def fixed_add(values):
        for t,v in enumerate(values):
            b[t] += ceil(-s*UNIT*v)
    def base(ids, take, constants):
        fixed_add([sum(d[i]-r[i] for i in ids)+sum(constants[:take]) for d in ds])

    for j,(lo,hi,blocks,prices) in enumerate(m.classes):
        ids = [i for block in blocks for i,k in block]
        c = prices[ref]
        require(all(len(bl)==1 for bl in blocks) or j==23, "moving nonsingleton")
        if j in (0,1,2,3,5,8,12,14,19,20):
            start = len(cols)
            seen = set()
            for i in ids:
                if i in seen:
                    continue
                z = m.cycles[m.index[i][0]] if i in m.index else [i]
                require(set(z)<=set(ids), "cycle crosses class")
                add_part(z)
                seen.update(z)
            if j==0:
                require(lo==0 and not c and sum(all(d[u]<=r[u] for d in ds
                        for u in (m.cycles[m.index[i][0]] if i in m.index else [i]))
                        for i in ids)>=hi, "fill")
                sets.append((start,len(cols),hi))
            elif j==5:
                require(c==[-1] and all(-1<=d[i]-r[i]<=0 for i in ids for d in ds),
                        "anchor")
                base([],1,c)
                sets.append((start,len(cols),hi-1))
            elif j in (19,20):
                require(set(c)<={0,1} and c.count(0)<=lo<=len(ids)+c.count(0)
                        and all(0<=d[i]-r[i]<=1 for d in ds for i in ids), "unit costs")
                sets.append((start,len(cols),lo-c.count(0)))
            continue
        if j==17:
            u,v = m.cycles[14:16]
            require(set(ids)==set(u+v) and set(c)<={0,1,2} and all(
                d[i]-r[i] in (1,2) for i in ids for d in ds), "LM costs")
            quota = lo-c.count(0)-c.count(1)
            base([],lo-quota,c)
            rows = [(tuple(d[i]-r[i] for i in u),tuple(d[i]-r[i] for i in v)) for d in ds]
            limits,pairs = endpoints(rows,s,quota)
            for t,row in enumerate(rows):
                b[t] += limits[k14][pairs.index(row)]
            continue
        if j==23:
            require(len(blocks)==1 and set(ids)==set(m.cycles[43]) and set(c)=={0}
                    and all(d[i]<=r[i] for i in ids for d in ds), "west choice")
            for t,d in enumerate(ds):
                b[t] += moment(tuple(d[i]-r[i] for i in ids),1,s)
            continue
        if j==18 and ref==1:
            require(lo==0 and set(c)=={0} and all(d[i]>=r[i] for i in ids for d in ds),
                    "zero option")
            continue
        take = max(lo-len(ids),min(hi-len(ids),sum(x<0 for x in c)))
        require(0<=take<=len(c) and take+len(ids)<=hi, "fixed count")
        require(all(d[i]-r[i] <= (c[take] if take+len(ids)==lo and take<len(c) else 0)
                    for i in ids for d in ds), "exchange")
        base(ids,take,c)
    # Each mixed root can take one moving member or its fixed outside option.
    # Roots with no cycle can be minimized pointwise in the template.
    for ids,cap in m.shared+m.special:
        if isinstance(cap,list):
            cap = cap[ref]
        moving = [i for i in ids if i in m.index]
        if not moving:
            fixed_add([min([cap]+[d[i]-r[i] for i in ids]) for d in ds])
            continue
        require(all(d[i]-r[i]>=cap for i in ids if i not in moving for d in ds),
                "outside option")
        fixed_add([cap]*len(ds))
    for j in range(37,43):
        for t,d in enumerate(ds):
            b[t] += bonus(tuple(d[i]-3 for i in m.cycles[j]),s)
    for ids,cap in m.shared+m.special:
        if isinstance(cap,list):
            cap = cap[ref]
        indices = sorted(m.index[i][0] for i in ids if i in m.index and r[i]+cap==3)
        require(all(37<=m.index[i][0]<=42 and r[i]+cap<=3 for i in ids if i in m.index),
                "mixed mean")
        require(all(d[u]>=r[i]+cap for i in ids if i in m.index and r[i]+cap<3
                    for u in m.cycles[m.index[i][0]] for d in ds), "ignored alternative")
        start = len(cols)
        for j in indices:
            z = m.cycles[j]
            cols.append([ceil(-UNIT*s*F(sum(d[i]-3 for i in z),len(z))) for d in ds])
        if len(indices)>1:
            cols.append([0]*len(ds))
            sets.append((start,len(cols),1))
    return b,list(map(list,zip(*cols))),sets
