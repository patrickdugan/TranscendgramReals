"""ATG-36. Scalar certificate using only the first two Gram moments.
Run next to the original ATG-34 implementation in a repository checkout.
"""
import math
from fractions import Fraction as F
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'dg-atg-rl'/'atg13'))
import hybrid34 as h


def scalar_bound(n, r, purity_upper):
    """Return an outward dyadic bound or None if positivity is unproved."""
    r, p = F(r), F(purity_upper)
    if not (n >= 1 and 0 < r < n and F(1,n) <= p <= 1):
        raise ValueError('invalid moment data')
    if r*p >= 1:
        return None
    return h.su(r*(p-F(1,n)))/(1+h.sd(1-r*p))


def shortcut(prep, r=None):
    """Reuse h.Prepared. FP64 assumptions match ATG-34. Reject on uncertainty."""
    r = F(prep.n,4) if r is None else F(r)
    if not 0 < r < prep.n:
        return None, {'status':'target'}
    gamma = h.gamma(2*prep.x.a.size+2)
    tlo, thi = prep.t/(1+gamma), prep.t/(1-gamma)
    p = min(F(1), ((prep.g.n+prep.g.e)*(1+gamma))**2)
    b = scalar_bound(prep.n, r, p)
    if b is None or b > h.TOL:
        return None, {'status':'rank' if b is None else 'spread'}
    # Compute a slightly shrunken dyadic coefficient. Account for the rounded
    # result relative to the ideal direction of length sqrt(r).
    scale = h.sd(r/thi * (1-4*gamma)**2)
    y = prep.x.a*float(scale)
    if not np.isfinite(y).all() or np.any((prep.x.a != 0) & (np.abs(y) < np.finfo(float).tiny)):
        return None, {'status':'range'}
    actual = h.norm(y)**2
    shrink = 1-scale*h.sd(tlo/r)
    total = b+shrink+h.U
    if total > h.TOL or actual > r:
        return None, {'status':'numeric'}
    return (y.T if prep.trans else y), dict(status='pass',bound=float(h.up(total)),
            purity_upper=float(h.up(p)),scale=float(scale),norm2_upper=float(h.up(actual)))


def route(x, r=None):
    """Drop-in experimental cascade. Preserve the original proposal sequence."""
    try:
        prep = h.Prepared(x)
        y,rec = shortcut(prep,r)
        if y is not None:
            return y, dict(method='moment',**rec)
    except (OverflowError,ValueError,ZeroDivisionError,FloatingPointError):
        return None, {'status':'invalid'}
    # Reuse the Gram on a miss, including across ATG-34 fallbacks.
    n = prep.n
    r = F(n,4) if r is None else F(r)
    if not 0 < r < n:
        return None, {'status':'target'}
    purity = float(prep.g.n**2*n)
    if purity < 1.01:
        paths = [(0,0),(0,4),(n,0)]
    elif purity > 2.5:
        paths = [(1,0),(1,8),(n,0)]
    else:
        paths = [(0,4),(0,8),(n,0)]
    for k,d in paths:
        y,record = h.run(prep,k,d,r)
        if y is not None:
            return y, dict(method='fallback',k=k,d=d,**record)
    return None, dict(status='reject',method='fallback')


def integer_certificate(x,r):
    """Reference using exact Gram for integer inputs, no BLAS or eigensolver."""
    if not x or not x[0] or not all(len(row)==len(x[0]) for row in x):
        raise ValueError('shape')
    if not all(type(v) is int for row in x for v in row):
        raise ValueError('integer only')
    if len(x)<len(x[0]):
        x = list(zip(*x))
    t = sum(v*v for row in x for v in row)
    if t == 0:
        return None
    cols = list(zip(*x))
    t2 = sum(sum(i*j for i,j in zip(a,b))**2 for a in cols for b in cols)
    p = F(t2,t*t)
    b = scalar_bound(len(cols),r,p)
    if b is None or b > h.TOL:
        return None
    return p,b


def inputs():
    for n in (32,64,128):
        for kind in ('flat','rough','broad','spike','iid','rank1'):
            yield 'upstream',n,kind,h.fixture(4*n,n,kind,34010+n)
        for span in (0.015,0.04,0.08,0.12,0.15,0.18,0.25,0.35):
            for seed in range(3):
                rng = np.random.default_rng(36000+seed+10*n)
                u = np.linalg.qr(rng.normal(size=(4*n,n)),mode='reduced')[0]
                v = np.linalg.qr(rng.normal(size=(n,n)))[0]
                x = (u*np.linspace(1-span,1+span,n))@v.T
                yield 'stress',n,f'{span}/{seed}',x


def compare():
    rows = []
    for suite,n,kind,x in inputs():
        r = F(n,4)
        h.GEMMS = 0
        a,old = h.route(x,r)
        old_cost = h.GEMMS
        h.GEMMS = 0
        b,new = route(x,r)
        new_cost = h.GEMMS
        if (a is None)!=(b is None) or (kind=='rank1')!=(b is None):
            raise AssertionError((n,kind,old,new))
        row = dict(panel=suite,n=n,kind=kind,before=old_cost,after=new_cost,
                   method=new['method'],status=new['status'])
        if b is not None:
            y = h.oracle(x,float(r))
            error = np.linalg.norm(b-y)/math.sqrt(float(r))
            if error > new['bound']+1e-10 or h.norm(b)**2>r or new['bound']>.05:
                raise AssertionError((kind,error,new))
            if new['method']=='fallback' and not np.array_equal(a,b):
                raise AssertionError('fallback drift')
            row.update(error_ppm=round(1e6*error),bound_ppm=math.ceil(1e6*new['bound']))
        rows.append(row)
    return rows
