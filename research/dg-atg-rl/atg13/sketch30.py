"""ATG-30: matrix-free damping brackets under an explicit FP64 error model."""
import json
import math
import time
from dataclasses import dataclass
from fractions import Fraction as F

import numpy as np
from scipy.linalg import hadamard

U = F(1, 1 << 53)
PROBES = 128
ETA = F(3, 4)
LADDER = (0, 1, 2, 4, 8)


def gamma(n):
    x = n * U
    if x >= 1:
        raise ValueError('rounding bound exhausted')
    return x / (1-x)


def sqrt_up(x):
    if x < 0:
        raise ValueError('negative square')
    y = math.sqrt(float(x))
    while F(y)**2 < x:
        y = math.nextafter(y, math.inf)
    return F(y)


def norm(x):
    if not x.size:
        return F(0)
    v = float(np.sum(x*x))
    if not math.isfinite(v) or (not v and np.any(x)):
        raise ValueError('norm overflow/underflow')
    return sqrt_up(F(v)/(1-gamma(2*x.size+2)))


def mm(a, b):
    x = a @ b
    return x, gamma(2*a.shape[1]+2)*norm(a)*norm(b)


def sub(a, b):
    return a-b, U*(norm(a)+norm(b))


class Gram:
    """Matrix-free G=X.T X/tr(X.T X), for the represented input X."""
    def __init__(self, x):
        self.x = np.asarray(x, dtype=np.float64)
        if self.x.ndim != 2 or not np.isfinite(self.x).all():
            raise ValueError('finite matrix required')
        if self.x.shape[0] < self.x.shape[1]:
            self.x = self.x.T.copy()
        m, n = self.x.shape
        self.total = float(np.sum(self.x*self.x))
        if not 0 < self.total < math.inf:
            raise ValueError('invalid norm')
        g = gamma(2*self.x.size+2)
        if g >= 1:
            raise ValueError('trace error too large')
        self.factor = (1+gamma(2*n+2))*(1+gamma(2*m+2))*(1+U)/(1-g)-1
        self.n = n

    def apply(self, z):
        return (self.x.T @ (self.x @ z))/self.total, self.factor*norm(z)


def defect(v):
    k = v.shape[1]
    g, eg = mm(v.T, v)
    d, ed = sub(g, np.eye(k))
    delta = norm(d)+eg+ed
    if delta >= F(1, 2):
        raise ValueError('unqualified basis')
    return delta


def eig_intervals(a, error):
    """Verify an approximate eigendecomposition by its residual and defect."""
    w, v = np.linalg.eigh(a)
    d = defect(v)
    radius = max(map(abs, map(F, w)))
    scaled = v*w
    approx, e = mm(scaled, v.T)
    resid, er = sub(a, approx)
    total = error+norm(resid)+er+e+2*U*norm(v)*radius+3*d*radius
    return (tuple(max(F(0), F(x)-total) for x in w),
            tuple(min(F(1), F(x)+total) for x in w))


@dataclass(frozen=True)
class Summary:
    n: int
    alo: tuple
    ahi: tuple
    alpha_lo: F
    alpha_hi: F
    cross2: F
    residual2: F

    def bounds(self, lam):
        m = self.n-len(self.alo)
        low = sum(x/(x+lam) for x in self.alo)+m*self.alpha_lo/(self.alpha_lo+lam)
        high = sum(x/(x+lam) for x in self.ahi)+m*self.alpha_hi/(self.alpha_hi+lam)
        gap = self.residual2/(self.alpha_lo+lam)**2
        if self.alo:
            gap += self.cross2/(min(self.alo)+lam)**2
        return max(F(0), 1/(self.purity()+lam), low-gap), min(high, F(self.n)/(1+self.n*lam))

    def purity(self):
        return min(F(1), sum(x*x for x in self.ahi)+self.cross2+self.residual2
                   +(self.n-len(self.alo))*self.alpha_hi**2)


def summarize(g, v, omega, gomega, egomega):
    """Fixed sketch, independent validation signs; reuse the same G*omega."""
    n, k = v.shape
    if n != g.n or not 0 <= k < n or omega.shape != (n, PROBES):
        raise ValueError('invalid sketch')
    on = norm(omega)
    if k:
        d = defect(v)
        gv, egv = g.apply(v)
        raw, ea = mm(v.T, gv)
        a = (raw+raw.T)*.5
        alo, ahi = eig_intervals(a, ea+2*egv+3*d+U*norm(raw))
        # ||(I-P)GQ||_F, where Q is the exact polar correction of V.
        proj, ep = mm(v.T, gv)
        vv, ev = mm(v, proj)
        c, ec = sub(gv, vv)
        cross = norm(c)+ec+ev+2*ep+d*norm(gv)+egv+d
        # Compute residual probes with one cached Gram application.
        coef, ecoef = mm(v.T, omega)
        vc, evc = mm(v, coef)
        w, ew0 = sub(omega, vc)
        ew = ew0+evc+2*ecoef+d*on
        gvc, egvc = mm(gv, coef)
        y, ey0 = sub(gomega, gvc)
        ey = ey0+egomega+egvc+egv*norm(coef)+2*ecoef+d*on
    else:
        alo = ahi = ()
        cross = F(0)
        w, y, ew, ey = omega, gomega, F(0), egomega
    m = n-k
    al = max(F(0), (1-sum(ahi))/m)
    ah = min(F(1), (1-sum(alo))/m)
    if al > ah or any(a>b for a,b in zip(alo,ahi,strict=True)):
        raise ValueError('invalid spectral enclosure')
    alpha = float((al+ah)/2)
    scale = alpha*w
    r, er = sub(y, scale)
    error = (ey+abs(F(alpha))*ew+max(abs(F(alpha)-al),abs(F(alpha)-ah))*on
             +U*abs(F(alpha))*norm(w)+er)
    residual2 = (norm(r)+error)**2/(PROBES*(1-ETA))
    return Summary(n, alo, ahi, al, ah, cross**2, residual2)


def bracket(s, target, steps=32):
    target = F(target)
    if not 0 < target < s.n:
        raise ValueError('invalid target')
    a0, b0 = max(F(0),1/target-s.purity()), 1/target-F(1,s.n)
    a, h = a0, b0
    for _ in range(steps):
        mid = (a+h)/2
        if mid and s.bounds(mid)[0]>=target:
            a = mid
        else:
            h = mid
    l, b = a0, b0
    for _ in range(steps):
        mid = (l+b)/2
        if s.bounds(mid)[1]<=target:
            b = mid
        else:
            l = mid
    assert a<=b and (not a or s.bounds(a)[0]>=target) and s.bounds(b)[1]<=target
    return a,b


def qualifies(a,b):
    return a>0 and a>=F(361,400)*b


def select(x, seed):
    g = Gram(x)
    rng = np.random.default_rng(seed)
    # Independent basis and validation random arrays. Rank ladder fixed in advance.
    train = 2.*rng.integers(0,2,size=(g.n,8))-1
    omega = 2.*rng.integers(0,2,size=(g.n,PROBES))-1
    gy, egy = g.apply(omega)
    a,b = F(0), F(3,g.n)
    attempts = []
    for k in LADDER:
        if k>=g.n:
            continue
        start = time.perf_counter()
        if k==0:
            v = np.zeros((g.n,0))
        else:
            if k==1:
                y,_ = g.apply(train)
                y,_ = g.apply(y)
                basis,_ = np.linalg.qr(y,mode='reduced')
            v = basis[:,:k]
        s = summarize(g,v,omega,gy,egy)
        lo,hi = bracket(s,F(g.n,4))
        a,b = max(a,lo), min(b,hi)
        attempts.append(dict(k=k,lo=float(a),hi=float(b),residual=float(s.residual2),
                             ms=1000*(time.perf_counter()-start)))
        if qualifies(a,b):
            break
    return a,b,attempts


def fixture(m,n,kind):
    if kind=='flat':
        w=np.ones(n)
    elif kind=='moderate':
        w=np.r_[2*math.sqrt(n-1),np.ones(n-1)]
    elif kind=='spike':
        w=np.r_[8*n,np.ones(n-1)]
    elif kind=='twolevel':
        w=np.r_[np.full(2,n),np.ones(n-2)]
    elif kind=='geometric':
        w=np.geomspace(64,1,n)
    else:
        raise ValueError(kind)
    x=np.tile(w[:,None]*hadamard(n,dtype=np.float64),(m//n,1))
    p=w*w
    return x,p/p.sum()


def experiment(m,n,kind,seed=3000):
    x,p=fixture(m,n,kind)
    start=time.perf_counter(); a,b,attempts=select(x,seed); cert=1000*(time.perf_counter()-start)
    start=time.perf_counter()
    g=x.T@x; g/=np.trace(g); eig=np.linalg.eigvalsh(g)
    lo,hi=0.,3/n
    for _ in range(60):
        mid=(lo+hi)/2
        if np.sum(eig/(eig+mid))>n/4:
            lo=mid
        else:
            hi=mid
    baseline=1000*(time.perf_counter()-start)
    lo,hi=0.,3/n
    for _ in range(80):
        mid=(lo+hi)/2
        if np.sum(p/(p+mid))>n/4:
            lo=mid
        else:
            hi=mid
    root=(lo+hi)/2
    ideal=np.sqrt(p/(p+root)); safe=np.sqrt(p/(p+float(b)))
    observed=float(np.linalg.norm(safe-ideal)/np.linalg.norm(ideal))
    bound=1-math.sqrt(float(a/b))
    assert float(a)-1e-14<=root<=float(b)+1e-14 and observed<=bound+1e-12
    ok=qualifies(a,b)
    return dict(m=m,n=n,kind=kind,seed=seed,qualified=ok,k=attempts[-1]['k'],bound=bound,error=observed,
                rank_ratio=float(safe@safe/(n/4)),cert_ms=cert,baseline_ms=baseline,
                route_ms=cert+(0 if ok else baseline),attempts=attempts)


def test_exact_reference():
    import sympy as sp
    rng=np.random.default_rng(3001)
    x=rng.integers(-3,4,size=(7,4)).astype(float)
    exact=sp.Matrix(x.astype(int).tolist()); exact=exact.T*exact; exact/=sp.trace(exact)
    g=Gram(x); omega=2.*rng.integers(0,2,size=(4,PROBES))-1
    gy,egy=g.apply(omega)
    y,_=g.apply(rng.normal(size=(4,2))); v,_=np.linalg.qr(y)
    for basis in (v[:,:0],v[:,:1],v):
        s=summarize(g,basis,omega,gy,egy)
        for lam in (F(1,100),F(1,4),F(2)):
            a,b=s.bounds(lam)
            ref=sp.trace(exact*(exact+sp.Rational(lam)*sp.eye(4)).inv())
            assert a<=F(ref)<=b
        a,b=bracket(s,F(1))
        if a:
            assert sp.trace(exact*(exact+sp.Rational(a)*sp.eye(4)).inv())>=1
        assert sp.trace(exact*(exact+sp.Rational(b)*sp.eye(4)).inv())<=1


def test_structured_and_defect():
    for kind in ('flat','moderate','twolevel','geometric'):
        row=experiment(64,16,kind)
        if kind=='flat':
            assert row['qualified'] and row['k']==0
    try:
        defect(np.ones((4,2)))
    except ValueError:
        pass
    else:
        raise AssertionError('bad basis accepted')


if __name__=='__main__':
    import sys
    shapes=((512,128),(2048,512),(4096,1024))
    if len(sys.argv)>1:
        shapes=(shapes[int(sys.argv[1])],)
    print(json.dumps([experiment(m,n,k) for m,n in shapes
                      for k in ('flat','moderate','spike','twolevel','geometric')],indent=2))
