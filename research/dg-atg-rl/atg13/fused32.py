"""Shared Chebyshev trace/direction basis, with conditional FP64 certificates."""
import json
import math
import time
from fractions import Fraction as F

import numpy as np

from sketch30 import U, fixture, gamma, norm, sqrt_up

TOL = F(1, 20)
DEGREES = (4, 8, 12, 16)


def sqrt_down(x):
    y = math.sqrt(float(x))
    while F(y)**2 > x:
        y = math.nextafter(y, 0.)
    return F(y)


def rounded_down(x):
    y = float(x)
    while F(y) > x:
        y = math.nextafter(y, 0.)
    return y


class Basis:
    """Trace-one Gram of represented X; normal finite FP64 operations assumed."""
    def __init__(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or not np.isfinite(x).all():
            raise ValueError('finite matrix required')
        self.transposed = x.shape[0] < x.shape[1]
        self.x = x.T.copy() if self.transposed else x
        m, n = self.x.shape
        self.n = n
        self.t = F(float(np.sum(self.x*self.x)))
        self.g = gamma(2*m*n+2)
        if self.t <= 0 or self.g >= 1:
            raise ValueError('invalid trace')
        self.tlo, self.thi = self.t/(1+self.g), self.t/(1-self.g)
        raw = (self.x.T @ self.x)/float(self.t)
        eg = (1+gamma(2*m+2))*(1+U)/(1-self.g)-1
        # Symmetrization is one rounded addition and exact scaling by 1/2.
        a = (raw+raw.T)*.5
        eg += U*norm(raw)
        an = norm(a)
        rows = F(float(np.max(np.sum(np.abs(a), axis=1))))/(1-gamma(n+1))
        self.c = min(F(1), F(float(sqrt_up((min(an, rows)+eg)**2))))
        self.purity = min(F(1), (an+eg)**2)
        center = F(float(F(1,n)))
        sn = sqrt_up(F(n))
        dev = (norm(a-float(center)*np.eye(n))+eg+sn*abs(center-F(1,n))
               +U*(an+sn*center))
        self.floor = max(F(0),F(1,n)-dev)
        mult = F(float(2/self.c))
        eye = np.eye(n)
        tmp = float(mult)*a
        t = tmp-eye
        et = 2*eg/self.c + abs(mult-2/self.c)*an + U*abs(mult)*an + U*(norm(tmp)+sqrt_up(F(n)))
        self.tmat, self.et, self.tnorm = t, et, norm(t)
        self.arrays = [eye, t]
        self.errors = [F(0), et]
        self.norms = [sqrt_up(F(n)), self.tnorm]
        self.forces = [F(0), F(0)]
        self.moments = [(F(n), F(0)), (2/self.c-n, F(0))]

    def extend(self, degree):
        while len(self.arrays) <= degree:
            j = len(self.arrays)
            prev, cur = self.arrays[-2:]
            p = self.tmat @ cur
            pn = norm(p)
            new = 2*p-prev
            local = (2*self.et*self.norms[-1]+2*gamma(2*self.n+2)*self.tnorm*self.norms[-1]
                     +U*(2*pn+self.norms[-2]))
            self.forces.append(local)
            # Forced exact Chebyshev recurrence: ||U_l(T)||op <= l+1.
            e = j*self.et+sum((j-i+1)*self.forces[i] for i in range(2,j+1))
            v = F(float(np.trace(new)))
            err = self.norms[0]*e+gamma(self.n+1)*self.norms[0]*norm(np.diag(new))
            self.arrays.append(new)
            self.errors.append(e)
            self.norms.append(norm(new))
            self.moments.append((v, err))

    def doubled(self, d):
        out = self.moments[:d+1]
        for k in range(1,d+1):
            v = F(float(np.sum(self.arrays[d]*self.arrays[k].T)))
            e = (self.errors[d]*self.norms[k]+self.norms[0]*self.errors[k]
                 +gamma(2*self.n*self.n+2)*self.norms[d]*self.norms[k])
            u, eu = self.moments[d-k]
            out.append((2*v-u,2*e+eu))
        # Intersect with [-n,n], then quantize outward to keep arithmetic small.
        scale = 1<<40
        bounds = []
        for v,e in out:
            lo,hi = max(-self.n,v-e),min(self.n,v+e)
            if lo>hi:
                raise ValueError('inconsistent moment')
            bounds.append((F(math.floor(lo*scale),scale),F(math.ceil(hi*scale),scale)))
        return bounds


def damping(c,q):
    return c*(1-q)**2/(4*q)


def rank_bounds(c,purity,moments,q):
    n = moments[0][0]
    if not 0<q<1:
        raise ValueError('interior q required')
    lo=hi=n
    coeff=F(2)
    for a,b in moments[1:]:
        coeff *= -q
        x,y = sorted((coeff*a,coeff*b))
        lo+=x; hi+=y
    factor=(1-q)/(1+q)
    tail=2*n*q**len(moments)/(1+q)
    lam=damping(c,q)
    return max(F(0),1/(purity+lam),n-factor*hi-tail),min(n/(1+n*lam),n-factor*lo+tail)


def bracket(c,purity,moments,target,steps=24):
    # q grows as damping falls. Each accepted interior endpoint is checked.
    good,high=F(0),F(1)
    for _ in range(steps):
        q=(good+high)/2
        if rank_bounds(c,purity,moments,q)[1]<=target:
            good=q
        else:
            high=q
    low,bad=F(0),F(1)
    for _ in range(steps):
        q=(low+bad)/2
        if rank_bounds(c,purity,moments,q)[0]>=target:
            bad=q
        else:
            low=q
    if not good or bad==1 or good>bad:
        return None
    return good,damping(c,bad),damping(c,good)


def coefficients(q,d):
    a=[F(math.comb(2*j,j),4**j)*(-q)**j for j in range(d+1)]
    co=[sum(a[j]*a[j+l] for j in range(d-l+1))*(1 if l==0 else 2) for l in range(d+1)]
    e=q**(d+1)*sqrt_up((1+q)/(1-q))
    return co,2*e+e*e


def emit(basis,q,co,target):
    """Bound absolute error against the exact polynomial, including scaling."""
    p=np.zeros_like(basis.tmat)
    err=F(0)
    for c,a,e,an in zip(co,basis.arrays,basis.errors,basis.norms):
        f=F(float(c))
        v=float(f)*a
        err += (abs(c-f)*basis.norms[0]+abs(f)*e+U*abs(f)*an
                +U*(norm(p)+norm(v)))
        p+=v
    y=basis.x@p
    yn=norm(y)
    xe=sqrt_up(basis.thi)
    ye=gamma(2*basis.n+2)*xe*norm(p)+xe*err
    scale=F(math.sqrt(float(4*q/(basis.c*basis.t))))
    sl=sqrt_down(4*q/(basis.c*basis.thi))
    sh=sqrt_up(4*q/(basis.c*basis.tlo))
    out=float(scale)*y
    numeric=(sh*ye+max(abs(scale-sl),abs(scale-sh))*yn+U*abs(scale)*yn)/sqrt_down(target)
    # Direct represented-output norm guard. If needed, shrink conservatively.
    on=norm(out)
    adjust=F(0)
    if on**2>target:
        reserve=1-4*gamma(2*out.size+2)
        if reserve<=0:
            raise ValueError('norm guard reserve exhausted')
        factor=F(rounded_down(reserve*sqrt_down(target)/(on*(1+U))))
        out*=float(factor)
        adjust=(1-factor+U*factor)*on/sqrt_down(target)
    if norm(out)**2>target:
        raise ValueError('represented norm failed')
    return (out.T if basis.transposed else out),numeric,adjust


def isotropic(basis,target):
    """Degree-zero direction using trace/purity and a spectral floor."""
    a=max(F(0),1/target-basis.purity)
    b=1/target-F(1,basis.n)
    if not a:
        return None
    err=max(1-sqrt_down(target*(basis.floor+a)),sqrt_up(target*(basis.c+b))-1)
    if err>TOL:
        return None
    lo=sqrt_down(target/basis.thi)
    hi=sqrt_up(target/basis.tlo)
    reserve=1-4*gamma(2*basis.x.size+2)
    if reserve<=0:
        return None
    s=F(rounded_down(lo*reserve/(1+U)))
    out=float(s)*basis.x
    numeric=(max(abs(s-lo),abs(s-hi))+U*s)*sqrt_up(basis.thi)/sqrt_down(target)
    if err+numeric>TOL or norm(out)**2>target:
        return None
    row=dict(degree=0,a=float(a),b=float(b),bound=float(err+numeric),numeric=float(numeric),status='isotropic')
    return (out.T if basis.transposed else out),row


def preflight(c,n,target,degree):
    """Exclude cases this degree-limited analytic error gate cannot accept."""
    bmax=(1/target-F(1,n))/(1-TOL)**2
    lo,hi=F(0),F(1)
    for _ in range(24):
        q=(lo+hi)/2
        if damping(c,q)>=bmax:
            lo=q
        else:
            hi=q
    e=lo**(degree+1)*sqrt_down((1+lo)/(1-lo))
    return 2*e+e*e<=TOL


def fused(x,target=None,degrees=DEGREES,route=True):
    basis=Basis(x)
    target=F(basis.n,4) if target is None else F(target)
    if not 0<target<basis.n:
        raise ValueError('invalid target')
    if not degrees or min(degrees)<1 or tuple(sorted(set(degrees)))!=tuple(degrees):
        raise ValueError('strictly increasing positive degrees required')
    history=[]
    iso=isotropic(basis,target)
    if iso is not None:
        out,row=iso
        return out,dict(qualified=True,cap=float(basis.c),history=[row])
    if route and not preflight(basis.c,basis.n,target,max(degrees)):
        return None,dict(qualified=False,cap=float(basis.c),history=[dict(degree=0,status='preflight')])
    for d in degrees:
        basis.extend(d)
        moments=basis.doubled(d)
        b=bracket(basis.c,basis.purity,moments,target)
        if b is None:
            history.append(dict(degree=d,status='no_bracket'))
            continue
        q,a,b=b
        damp=1-sqrt_down(a/b)
        co,poly=coefficients(q,d)
        row=dict(degree=d,a=float(a),b=float(b),q=float(q),damp=float(damp),poly=float(poly))
        history.append(row)
        if damp+poly>TOL:
            row['status']='approximation'
            continue
        try:
            out,numeric,adjust=emit(basis,q,co,target)
        except ValueError:
            row['status']='norm_reject'
            continue
        total=damp+poly+numeric+adjust
        row.update(numeric=float(numeric),adjust=float(adjust),bound=float(total),status='pass' if total<=TOL else 'numeric')
        if total<=TOL:
            return out,dict(qualified=True,cap=float(basis.c),history=history)
    return None,dict(qualified=False,cap=float(basis.c),history=history)


def dense(x,target):
    """FP64 numerical comparator, not a qualified fallback."""
    trans=x.shape[0]<x.shape[1]
    x=x.T.copy() if trans else x
    total=np.sum(x*x)
    w,v=np.linalg.eigh((x.T@x)/total)
    w=np.maximum(w,0)
    lo,hi=0.,1/float(target)-1/len(w)
    for _ in range(64):
        mid=(lo+hi)/2
        if np.sum(w/(w+mid))>target:
            lo=mid
        else:
            hi=mid
    d=(x@((v*(1/np.sqrt(w+hi)))@v.T))/math.sqrt(total)
    return d.T if trans else d


def experiment(m,n,kind,transpose=False):
    x,p=fixture(m,n,kind)
    if transpose:
        x=x.T.copy()
    target=F(n,4)
    start=time.perf_counter(); out,receipt=fused(x,target,route=False); ms=1000*(time.perf_counter()-start)
    start=time.perf_counter(); routed,route_receipt=fused(x,target); gated_ms=1000*(time.perf_counter()-start)
    assert (routed is None)==(out is None)
    if out is not None:
        assert np.array_equal(out,routed)
    start=time.perf_counter(); ref=dense(x,target); dense_ms=1000*(time.perf_counter()-start)
    # Independent known-spectrum direction for weighted repeated Hadamard blocks.
    lo,hi=0.,3/n
    for _ in range(80):
        mid=(lo+hi)/2
        if np.sum(p/(p+mid))>float(target):
            lo=mid
        else:
            hi=mid
    lam=(lo+hi)/2
    s=np.sqrt(p/(p+lam))
    from scipy.linalg import hadamard
    ideal=np.tile(s[:,None]*hadamard(n,dtype=float)/math.sqrt(m),(m//n,1))
    if transpose:
        ideal=ideal.T
    err=None if out is None else float(np.linalg.norm(out-ideal)/np.linalg.norm(ideal))
    if out is not None:
        assert err<=receipt['history'][-1]['bound']+1e-10
        assert norm(out)**2<=target
    return dict(m=m,n=n,kind=kind,transpose=transpose,receipt=receipt,ms=ms,dense_ms=dense_ms,
                route_ms=ms+(dense_ms if out is None else 0),gated_ms=gated_ms,
                gated_status=route_receipt['history'][-1]['status'],
                gated_route_ms=gated_ms+(dense_ms if out is None else 0),error=err,
                dense_error=float(np.linalg.norm(ref-ideal)/np.linalg.norm(ideal)),
                norm_ratio=None if out is None else float(np.sum(out*out)/float(target)))



def random_panel():
    rows=[]
    for m,n in ((128,32),(256,64)):
        for kind in ('iid','broad'):
            for seed in (3200,3201,3202):
                rng=np.random.default_rng(seed)
                x=rng.normal(size=(m,n))
                if kind=='broad':
                    u,_=np.linalg.qr(x)
                    v,_=np.linalg.qr(rng.normal(size=(n,n)))
                    x=(u*np.geomspace(16,1,n))@v.T
                target=F(n,4)
                out,rec=fused(x,target)
                u,s,vh=np.linalg.svd(x,full_matrices=False)
                p=s*s/np.sum(s*s)
                lo,hi=0.,3/n
                for _ in range(64):
                    mid=(lo+hi)/2
                    if np.sum(p/(p+mid))>float(target):
                        lo=mid
                    else:
                        hi=mid
                ref=(u*np.sqrt(p/(p+hi)))@vh
                err=None if out is None else float(np.linalg.norm(out-ref)/np.linalg.norm(ref))
                if out is not None:
                    assert err<=rec['history'][-1]['bound']+1e-10
                    assert norm(out)**2<=target
                rows.append(dict(m=m,n=n,kind=kind,seed=seed,error=err,receipt=rec))
    return rows

def test_moments_and_trace():
    import sympy as sp
    x=np.array([[1.,2.],[3.,-1.],[0.,1.]])
    b=Basis(x); b.extend(4)
    g=sp.Matrix(x.astype(int).tolist()); g=g.T*g; g/=sp.trace(g)
    t=2*g/sp.Rational(b.c)-sp.eye(2)
    cur,prev=t,sp.eye(2)
    exact=[F(2),F(sp.trace(t))]
    for _ in range(2,9):
        prev,cur=cur,2*t*cur-prev
        exact.append(F(sp.trace(cur)))
    for (a,z),v in zip(b.doubled(4),exact,strict=True):
        assert a<=v<=z
    for q in (F(1,8),F(1,2),F(7,8)):
        a,z=rank_bounds(b.c,b.purity,b.doubled(4),q)
        r=F(sp.trace(g*(g+sp.Rational(damping(b.c,q))*sp.eye(2)).inv()))
        assert a<=r<=z


def test_polynomial_and_output():
    from numpy.polynomial.chebyshev import chebval
    for q in (F(1,8),F(1,2),F(7,8)):
        co,e=coefficients(q,12)
        t=np.linspace(-1,1,4097)
        r=chebval(t,list(map(float,co)))*np.sqrt(1+2*float(q)*t+float(q)**2)
        assert np.max(np.abs(r-1))<=float(e)+1e-12
    for transpose in (False,True):
        row=experiment(64,16,'flat',transpose)
        assert row['receipt']['qualified'] and row['error']<.05
    assert experiment(64,16,'spike')['receipt']['qualified'] is False
    row=experiment(64,16,'geometric')
    assert row['receipt']['qualified'] and row['receipt']['history'][-1]['degree']>0
    x=np.zeros((16,8)); x[0,0]=1
    assert fused(x)[0] is None


def test_random_panel():
    rows=random_panel()
    assert any(r['receipt']['qualified'] for r in rows)


if __name__=='__main__':
    import sys
    if len(sys.argv)>1 and sys.argv[1]=='random':
        print(json.dumps(random_panel(),indent=2))
        sys.exit(0)
    m,n=((512,128),(2048,512),(4096,1024))[int(sys.argv[1]) if len(sys.argv)>1 else 0]
    print(json.dumps([experiment(m,n,k) for k in ('flat','moderate','spike','twolevel','geometric')],indent=2))
