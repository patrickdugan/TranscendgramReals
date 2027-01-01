"""Cycle 42 harmonic bounds for a fixed legal response, with exact enclosures."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product

from omega_bounds import require
from omega_rate import log2_bounds
from tgr25_moments import UNIT, bonus, ceil, design, exp_box, log_up
from tgr26_bound import majorant
from tgr26_triples import powers, selectors, small, triples

R = F(137,10)
PI = F(314159265358979323846,10**20)


@lru_cache(None)
def cosine(i):
    """Upper bound on cos(i*pi/43) in UNIT ticks, for integer i."""
    t = min(i%86,86-i%86)*PI/43
    term = total = F(1)
    for j in range(1,19):
        term *= -t*t/(2*j*(2*j-1))
        total += term
    return ceil(UNIT*total)


def certify(d,s,certificate):
    """Cubic bound plus nonnegative prices on count and harmonic losses."""
    keys,rows = triples()
    a,b = powers(d)
    h = s*sum(max(0,x-F(sum(d),43)) for x in d)
    require(h>0, "constant cycle")
    l,u = exp_box(h)
    v,w = exp_box(-h)
    alpha = ((u+w)/2-1)/h**2
    beta_lo = ((l-w)/2-h)/h**3
    beta_hi = ((u-v)/2-h)/h**3
    counts = [1848,-168*43]+[8*43]*21+[0]*(len(keys)-23)
    # Upper coefficients of 1 - |sum y_j exp(2 pi i j/43)|^2 / R^2.
    # cos(pi-x) bounds -cos(x) from above.
    loss = [1,-43/R**2]+[86*F(cosine(43-2*i),UNIT)/R**2 for i in range(1,22)]
    loss += [0]*(len(keys)-23)
    lam,prices,gamma = certificate
    require(lam>=0 and gamma>=0, "negative price")
    coeff = [ceil(UNIT*(alpha*i*(s/43)**2+max(beta_lo*j,beta_hi*j)*(s/43)**3)
                  +gamma*g)+lam*k for i,j,k,g in zip(a,b,counts,loss)]
    for index,weight in prices:
        require(weight>=0 and 0<=index<len(rows), "pattern price")
        for i,x in rows[index].items():
            coeff[i] += weight*x
    limit = 1+F(coeff[0]+sum(max(0,x) for x in coeff[1:]),UNIT)
    require(limit>=1, "invalid moment bound")
    return log_up(limit),int(lam/limit),int(gamma/limit)


def layout(m,ref):
    """Return eligible cycle members at each shared root."""
    groups = []
    for ids,cap in m.shared+m.special:
        if isinstance(cap,list):
            cap = cap[ref]
        members = tuple(m.index[i] for i in ids if i in m.index and m.refs[ref][i]+cap==3)
        if members:
            groups.append(members)
    return tuple(groups)


@lru_cache(None)
def intercept(groups,prices):
    """Certify a lower affine bound on the harmonic loss via radial bins."""
    require(len(prices)==5, "five cycle prices")
    angles = [[max(0,cosine(2*i-j)) for i in range(43)] for j in range(86)]
    # Distance from a closest direction is <= pi/86. Its secant is < 1.00067.
    sec = F(100067,100000)
    require(sec*(1-(F(22,7)/86)**2/2)>1, "direction inflation")
    require(max(map(sum,angles))*sec<UNIT*R, "norm bound")
    lower = UNIT
    for j in range(21):
        beta = F(j,20)
        base = (1+beta**2-F(1,1600))*UNIT//1
        scale = 2*beta*sec/R
        gains = [ceil(scale*max(0,cosine(i))) for i in range(86)]
        for phi in range(86):
            cost = 0
            for block in groups:
                cost += max([0]+[gains[(2*i-phi)%86] if c==42 else prices[c-37]
                                 for c,i in block])
            lower = min(lower,base-cost)
    return lower


def moments(m,s,certs):
    info = {}
    entries = []
    for _,d in m.support:
        delta = top = 0
        rates = []
        for j in range(37,43):
            row = tuple(d[i]-3 for i in m.cycles[j])
            if j==42:
                if row not in info:
                    info[row] = certify(row,s,certs["".join(str(v+3) for v in row)])
                value,rate,gamma = info[row]
            else:
                value,rate = small(row,s)
            delta += value-bonus(row,s)
            top += value
            rates.append(rate)
        entries.append(((delta,top,rates),gamma))
    return entries


def adjusted(m,a,k,s,entries,prices,offset):
    b,rows,sets = design(m,a,k,s)
    groups = selectors(m,a,len(rows[0]))
    certified = intercept(layout(m,a),tuple(prices))
    debt = 0
    for t,(_,gamma) in enumerate(entries):
        b[t] -= gamma*offset//UNIT
        debt = max(debt,ceil(F(gamma*(offset-certified),UNIT)))
        for (_,ids),price in zip(groups,prices):
            for i in ids:
                rows[t][i] -= gamma*price//UNIT
    return (b,rows,sets),groups,debt


def lower(m,proof):
    s = F(proof["s"])
    w = [F(x,UNIT) for x in proof["weights"]]
    require(0<s<1 and min(w)>0 and len(w)==len(m.support), "bad prices")
    entries = moments(m,s,proof["cycles"])
    moments_only = [e for e,g in entries]
    bounds = {}
    for a in range(4):
        for k in (19 if a==1 else 18,47):
            key = str(0 if a==2 else a)+"-"+str(k)
            prices,offset,cells = proof["boxes"][key]
            row,groups,debt = adjusted(m,a,k,s,entries,prices,offset)
            if a==2:
                require((row,groups,debt)==adjusted(m,0,k,s,entries,prices,offset),
                        "reference equivalence")
                bounds["2-"+str(k)] = bounds[key]
                continue
            require(len(cells) in (1,2,4), "incomplete partition")
            branches = product((-1,1),repeat=len(cells).bit_length()-1)
            vals = [majorant(w,*row,*cell,moments_only,groups,branch)
                    for cell,branch in zip(cells,branches,strict=True)]
            bounds[key] = max(vals)*exp_box(F(debt,UNIT))[1]
    dual = sum(p*log2_bounds(v/p)[0] for v,(p,d) in zip(w,m.support))
    return dual-log2_bounds(max(bounds.values()))[1],bounds
