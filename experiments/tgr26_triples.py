"""Bound rotation moments by probabilities of triples in a cyclic subset."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, product

from omega_bounds import require
from tgr25_moments import UNIT, bonus, ceil, exp_box, log_up, moment


def canon(items):
    return min(tuple(sorted((i-j)%43 for i in items)) for j in items)


@lru_cache(None)
def triples():
    """Each row evaluates the probability of one pattern on three positions."""
    pairs = [(0,i) for i in range(1,22)]
    trips = sorted({canon((0,i,j)) for i,j in combinations(range(1,43),2)})
    keys = [(),(0,)]+pairs+trips
    index = {u:i for i,u in enumerate(keys)}
    rows = []
    for t in trips:
        for bits in product([0,1],repeat=3):
            on = {i for i,v in zip(t,bits) if v}
            off = set(t)-on
            row = {}
            for j in range(len(off)+1):
                for zeros in combinations(off,j):
                    i = index[canon(on|set(zeros)) if on or zeros else ()]
                    row[i] = row.get(i,0)+(-1)**j
            rows.append(row)
    return keys,rows


def powers(d):
    """Coefficients of E X^2, E X^3 before scaling by (s/43)^degree."""
    a = [sum(d)-43*x for x in d]
    second,third = [],[]
    for key in triples()[0]:
        sq = cu = 0
        for j in range(43):
            x = [a[(j+i)%43] for i in key]
            if len(x)==1:
                sq += x[0]**2
                cu += x[0]**3
            elif len(x)==2:
                sq += 2*x[0]*x[1]
                cu += 3*x[0]*x[1]*sum(x)
            elif len(x)==3:
                cu += 6*x[0]*x[1]*x[2]
        second.append(sq)
        third.append(cu)
    return second,third


def certify(d,s,certificate):
    """Return a uniform intercept and a coefficient for the count discount."""
    keys,rows = triples()
    a,b = powers(d)
    h = s*sum(max(0,x-F(sum(d),43)) for x in d)
    require(h>0, "constant cycle")
    l,u = exp_box(h)
    v,w = exp_box(-h)
    alpha = ((u+w)/2-1)/h**2
    beta_lo = ((l-w)/2-h)/h**3
    beta_hi = ((u-v)/2-h)/h**3
    # Empty, singleton, then 21 pair distances. Expectation equals (43-2k)^2-1.
    counts = [1848,-168*43]+[8*43]*21+[0]*(len(keys)-23)
    lam,prices = certificate
    require(lam>=0, "negative count price")
    coeff = [ceil(UNIT*(alpha*i*(s/43)**2+max(beta_lo*j,beta_hi*j)*(s/43)**3))+lam*k
             for i,j,k in zip(a,b,counts)]
    for index,weight in prices:
        require(weight>=0, "negative pattern price")
        for i,x in rows[index].items():
            coeff[i] += weight*x
    # Every pattern probability is nonnegative. Every remaining coordinate
    # lies in [0,1], with empty product identically one.
    limit = 1+F(coeff[0]+sum(max(0,x) for x in coeff[1:]),UNIT)
    require(limit>=1, "invalid moment bound")
    return log_up(limit), int(lam/limit)


@lru_cache(None)
def small(d,s):
    n = len(d)
    values = [moment(d,k,s)+ceil(UNIT*s*k*sum(d)/n) for k in range(n+1)]
    top = max(values)
    slope = min((top-x)//loss for k,x in enumerate(values)
                if (loss:=(n-2*k)**2-n%2)>0)
    return top,slope


def mixed(m,s,certs):
    """Tighten the constant bonuses used by the parent and save curvature."""
    table = {}
    for _,d in m.support:
        row = tuple(d[i]-3 for i in m.cycles[42])
        if row not in table:
            table[row] = certify(row,s,certs["".join(str(v+3) for v in row)])
    result = []
    for _,d in m.support:
        delta = top = 0
        rates = []
        for j in range(37,43):
            row = tuple(d[i]-3 for i in m.cycles[j])
            value,rate = table[row] if j==42 else small(row,s)
            delta += value-bonus(row,s)
            top += value
            rates.append(rate)
        result.append((delta,top,rates))
    return result


def selectors(m,ref,n):
    """Map the final blocks of the parent design to 2k minus cycle size."""
    rows = [[] for _ in range(6)]
    i = 175
    for ids,cap in m.shared+m.special:
        if isinstance(cap,list):
            cap = cap[ref]
        indices = sorted(m.index[u][0] for u in ids if u in m.index and m.refs[ref][u]+cap==3)
        for j in indices:
            rows[j-37].append(i)
            i += 1
        if len(indices)>1:
            i += 1
    require(i==n, "selection layout drift")
    return [(len(m.cycles[37+j]),ids) for j,ids in enumerate(rows)]
