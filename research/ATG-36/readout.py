"""Exact one-coordinate support cuts + reanalysis of archived paired times."""
from fractions import Fraction as F
from itertools import product
from collections import defaultdict
from math import ceil
import random


def require(ok, message='fixture failure'):
    if not ok:
        raise ValueError(message)


def dot(x,y):
    return sum(a*b for a,b in zip(x,y,strict=True))


def build(weights, block, axis=0):
    """Store B times each center and exact residual summary, including ragged tails."""
    require(type(block) is int and block > 0 and len(weights)>0)
    d = len(weights[0])
    require(0<=axis<d and all(len(w)==d and all(type(t) is int for t in w) for w in weights))
    result = []
    for start in range(0,len(weights),block):
        g = weights[start:start+block]
        m = len(g)
        c = tuple(map(sum,zip(*g)))
        diffs = [tuple(m*a-b for a,b in zip(w,c)) for w in g]
        u = [w[axis] for w in diffs]
        result.append((start,m,c,max(dot(w,w) for w in diffs),axis,min(u),max(u)))
    return result


def support(s, x, cut, norm2=None):
    """Return integers a,b for upper bound (a+sqrt(b))/m."""
    _,m,c,r,j,lo,hi = s
    z = dot(x,x) if norm2 is None else norm2
    v = x[j]
    base = dot(c,x)
    if not cut or not z:
        return base,r*z
    # Test whether the unconstrained ball maximizer violates the slab.
    u = hi if v>0 else lo
    if r*v*v<=u*u*z:
        return base,r*z
    return base+v*u,(r-u*u)*(z-v*v)


def skip(s,x,top,prior,cut,norm2=None):
    a,b = support(s,x,cut,norm2)
    gap = s[1]*(top-prior)-a
    return gap>0 and gap*gap>b


def search(w,groups,x,prior,b,cut):
    # Inputs are scaled integers. The common signed weight coefficient is in x.
    require(len(prior)==len(w) and all(type(t) is int for t in (*x,*prior,b)))
    q = max(b*min(prior), b*max(prior))
    top = None
    count = 0
    z = dot(x,x)
    for s in groups:
        start,m = s[:2]
        if top is not None and skip(s,x,top[0],q,cut,z):
            continue
        for j in range(start,start+m):
            v = (dot(w[j],x)+b*prior[j],-j)
            if top is None or top<v:
                top = v
            count += 1
    return top,count


def synthetic():
    # Vary within-block geometry at fixed width, row count and query count.
    out = []
    for mode in ('isotropic','thin','rotated','repeated'):
        rng = random.Random(38636)
        d,rows,B = 64,512,16
        w = []
        for g in range(rows//B):
            center = [rng.randrange(-4,5) for _ in range(d)]
            for j in range(B):
                noise = [rng.randrange(-5,6) for _ in range(d)]
                if mode=='thin':
                    noise[0]=0
                if mode=='rotated':
                    noise[1]=0
                if mode=='repeated':
                    noise = [0]*d
                w.append([a+b for a,b in zip(center,noise)])
        groups = build(w,B)
        coarse = fine = 0
        queries = 128
        for i in range(queries):
            x = [rng.randrange(-3,4) for _ in range(d)]
            if mode!='isotropic':
                x[0]=128*(-1)**i
            prior = [rng.randrange(-5,6) for _ in range(rows)]
            b = (i%3)-1
            truth = max((dot(r,x)+b*prior[j],-j) for j,r in enumerate(w))
            a,k = search(w,groups,x,prior,b,False)
            t,l = search(w,groups,x,prior,b,True)
            require(truth==a==t and l<=k)
            coarse += k
            fine += l
        # Traffic proxy. Lower bound for int8 rows plus incremental slab metadata.
        # No credit for reuse. The exact Python prototype uses unbounded integers.
        out.append(dict(mode=mode,queries=queries,rows=rows,old=coarse,new=fine,
                        incremental_proxy_bytes=queries*len(groups)*8-(coarse-fine)*d))
    return out


def archive(data):
    # Sums within books eliminate common encoding costs. Conditional sign reference
    # assumes independent symmetric book effects, not independent tokens/windows.
    by = defaultdict(dict)
    for k,w,a,n,t,e in data['timings']:
        require(e==0 and n==2560 and a not in by[k,w])
        by[k,w][a]=t
    arms = sorted(next(iter(by.values())))
    books = sorted({k for k,w in by})
    require(len(by)==21 and len(books)==7 and all(sorted(r)==arms for r in by.values()))
    delta = {a:[sum(v['dense']-v[a] for (book,_),v in by.items() if book==k)
                for k in books] for a in arms if a!='dense'}
    require(all(sum(book==k for book,_ in by)==3 for k in books))

    def statistic(v,signs):
        total = dot(v,signs)
        return F(total*abs(total),dot(v,v)) if any(v) else F(0)
    signs = list(product((-1,1),repeat=len(books)))
    stats = {a:[statistic(x,s) for s in signs] for a,x in delta.items()}
    maxima = list(map(max,zip(*stats.values())))
    result = {}
    for a,v in delta.items():
        result[a] = dict(book_savings_ns=v,wins=sum(t>0 for t in v),
                         sign_tail=sum(t>=stats[a][-1] for t in stats[a]),
                         max_tail=sum(t>=stats[a][-1] for t in maxima))
    setups = {}
    for name,arms0 in data['heads'].items():
        u,t = arms0['min_bytes'],arms0['adaptive']
        require(all(row[3]==0 for row in arms0.values()))
        setups[name] = ceil(F(u[0]-t[0])/(F(t[1])-F(u[1])))
    return dict(books=books,baseline='dense',sign_patterns=len(signs),
                arms=result,setup_queries_vs_adaptive=setups)
