"""ATG-29: exact rational projection/shift certificates for scalar damping."""
import json
import math
import time
from dataclasses import dataclass

import numpy as np
import sympy as sp
from scipy.linalg import hadamard

Q = sp.Rational


def gram(m):
    m = sp.Matrix(m)
    if not all(x.is_Rational for x in m):
        raise ValueError('rational matrix required')
    if m.rows < m.cols:
        m = m.T
    g = m.T*m
    if not sp.trace(g):
        raise ValueError('zero momentum')
    return g/sp.trace(g)


@dataclass
class Summary:
    n: int
    purity: object
    a: object
    cross: object
    alpha: object
    residual: object

    @property
    def k(self):
        return self.a.rows


def summarize(g, z):
    """g must be the trace-one PSD Gram from gram(); z is rational/full rank."""
    n, k = g.rows, z.cols
    if g.shape != (n,n) or z.rows != n or not 0 <= k < n or sp.trace(g) != 1 or g != g.T:
        raise ValueError('invalid shape or Gram')
    if not all(v.is_Rational for v in z):
        raise ValueError('rational sketch required')
    purity = sum(v*v for v in g)
    if not k:
        return Summary(n, purity, sp.zeros(0), sp.zeros(0), Q(1,n), purity-Q(1,n))
    gz = g*z
    metric = z.T*z
    inv = metric.inv()  # fails closed on rank deficiency
    a = inv*(z.T*gz)
    cross = inv*(gz.T*gz)-a*a
    tail = n-k
    alpha = (1-sp.trace(a))/tail
    # residual = ||C||_F^2 + ||B-alpha I||_F^2.
    residual = purity-sp.trace(a*a)-sp.trace(cross)-tail*alpha**2
    if alpha < 0 or residual < 0 or sp.trace(cross) < 0:
        raise ValueError('inconsistent projection moments')
    return Summary(n,purity,a,cross,alpha,residual)


def exact_bounds(s, lam):
    if not lam.is_Rational or lam <= 0:
        raise ValueError('positive rational damping required')
    tail = s.n-s.k
    upper = tail*s.alpha/(s.alpha+lam)
    gap = s.residual/(s.alpha+lam)**2
    if s.k:
        inv = (s.a+lam*sp.eye(s.k)).inv()
        upper += s.k-lam*sp.trace(inv)
        gap += sp.trace(inv*inv*s.cross)
    if gap < 0:
        raise ValueError('invalid residual bound')
    return max(Q(0),1/(s.purity+lam),upper-gap), min(upper,Q(s.n)/(1+s.n*lam))


def float_bounds(s):
    # Floating proposal only. Exact rational verification determines acceptance.
    k, n = s.k,s.n
    a,c = (np.asarray(x.tolist(),dtype=float).reshape(k,k) for x in (s.a,s.cross))
    alpha,purity,residual = map(float,(s.alpha,s.purity,s.residual))
    def f(lam):
        upper = (n-k)*alpha/(alpha+lam)
        gap = residual/(alpha+lam)**2
        if k:
            inv = np.linalg.inv(a+lam*np.eye(k))
            upper += k-lam*np.trace(inv)
            gap += np.trace(inv@inv@c)
        return max(0.,1/(purity+lam),upper-gap), min(upper,n/(1+n*lam))
    return f


def bracket(s, target, bits=32):
    """Exact endpoint checks, with an FP64 proposal and conservative fallback."""
    target = Q(target)
    if not 0 < target < s.n:
        raise ValueError('invalid target')
    lo0 = max(Q(0),1/target-s.purity)
    hi0 = 1/target-Q(1,s.n)
    def search(f, which):
        lo,hi = float(lo0),float(hi0)
        for _ in range(40):
            x = (lo+hi)/2
            if x <= 0:
                break
            value = f(x)[which]
            if not math.isfinite(value):
                raise ValueError('nonfinite proposal')
            if value >= float(target):
                lo=x
            else:
                hi=x
        return lo if which==0 else hi
    scale=1<<bits
    try:
        f = float_bounds(s)
        a = max(lo0,Q(math.floor(search(f,0)*scale)-1,scale))
        b = min(hi0,Q(math.ceil(search(f,1)*scale)+1,scale))
    except (ValueError, OverflowError, np.linalg.LinAlgError):
        a,b = lo0,hi0
    if a <= 0 or exact_bounds(s,a)[0] < target:
        a=lo0
    if b <= 0 or exact_bounds(s,b)[1] > target:
        b=hi0
    if a>b:
        raise AssertionError('inconsistent bracket')
    # lo=0 is a domain bound, not a positive-root existence witness.
    assert not a or exact_bounds(s,a)[0]>=target
    assert exact_bounds(s,b)[1]<=target
    return a,b


def qualifies(a,b,tolerance=Q(1,20)):
    # 1-sqrt(a/b) <= tolerance, with no irrational arithmetic.
    return a>0 and a>=(1-tolerance)**2*b


def fixture(n,kind):
    if kind=='flat':
        w=np.ones(n,dtype=int)
    elif kind=='spike':
        w=np.r_[8*n,np.ones(n-1,dtype=int)]
    elif kind=='moderate':
        w=np.r_[round(2*math.sqrt(n-1)),np.ones(n-1,dtype=int)]
    elif kind=='twolevel':
        w=np.r_[np.full(2,n,dtype=int),np.ones(n-2,dtype=int)]
    elif kind=='geometric':
        w=np.maximum(1,np.rint(np.geomspace(64,1,n))).astype(int)
    else:
        raise ValueError(kind)
    # Integer M, exactly known eigenvalues proportional to w_i^2.
    m=sp.Matrix((w[:,None]*hadamard(n)).tolist())
    p=w.astype(float)**2
    return m,p/p.sum()


def panel():
    rows=[]
    for n in (16,32):
        for kind in ('flat','moderate','spike','twolevel','geometric'):
            m,p=fixture(n,kind)
            start=time.perf_counter(); g=gram(m); gram_ms=(time.perf_counter()-start)*1000
            for root in (2900,2901):
                rng=np.random.default_rng(root)
                omega=sp.Matrix(rng.integers(-3,4,size=(n,4)).tolist())
                target=Q(n,4)
                start=time.perf_counter()
                a,b=bracket(summarize(g,sp.zeros(n,0)),target)
                moments_ms=(time.perf_counter()-start)*1000
                initial=float(b-a)/float(b)
                attempts=[]; used=0
                for k in (1,2,4):
                    if qualifies(a,b):
                        break
                    t0=time.perf_counter()
                    # Integer/rational Krylov sketch, no true eigenbasis used.
                    z=g*(g*omega[:,:k])
                    if z.rank()!=k:
                        attempts.append({'k':k,'status':'rank_deficient','ms':1000*(time.perf_counter()-t0)})
                        continue
                    s=summarize(g,z)
                    x,y=bracket(s,target)
                    a,b=max(a,x),min(b,y)
                    used=k
                    attempts.append({'k':k,'ms':1000*(time.perf_counter()-t0),'width':float(b-a)/float(b)})
                # Known spectrum is evaluator only.
                reflo,refhi=0.,4/n
                for _ in range(60):
                    mid=(reflo+refhi)/2
                    if np.sum(p/(p+mid))>float(target):
                        reflo=mid
                    else:
                        refhi=mid
                ref=(reflo+refhi)/2
                assert float(a)-1e-14<=ref<=float(b)+1e-14
                direction=np.sqrt(p/(p+ref)); safe=np.sqrt(p/(p+float(b)))
                err=float(np.linalg.norm(safe-direction)/np.linalg.norm(direction))
                bound=1-math.sqrt(float(a/b))
                assert err<=bound+1e-12
                rows.append(dict(n=n,kind=kind,root=root,k=used,qualified=bool(qualifies(a,b)),
                                 initial_width=initial,relative_width=float(b-a)/float(b),
                                 bound=bound,error=err,rank_ratio=float(safe@safe/float(target)),
                                 lo=str(a),hi=str(b),gram_ms=gram_ms,moments_ms=moments_ms,attempts=attempts))
    return rows


def test_exact_bounds():
    m=sp.Matrix([[1,2,0],[0,1,3],[1,0,1],[0,1,0]])
    g=gram(m)
    z=sp.Matrix([[1,2],[2,-1],[0,1]])
    for sketch in (sp.zeros(3,0),z[:,:1],z):
        s=summarize(g,sketch)
        for lam in (Q(1,100),Q(1,3),Q(2)):
            a,b=exact_bounds(s,lam)
            r=sp.trace(g*(g+lam*sp.eye(3)).inv())
            assert a<=r<=b
        a,b=bracket(s,Q(1))
        if a:
            assert sp.trace(g*(g+a*sp.eye(3)).inv())>=1
        assert sp.trace(g*(g+b*sp.eye(3)).inv())<=1
    # A basis change leaves both scalar bounds invariant.
    assert exact_bounds(summarize(g,z),Q(1,3))==exact_bounds(summarize(g,z*sp.Matrix([[2,1],[1,1]])),Q(1,3))


def test_flat_and_invariant_tail():
    g=sp.eye(4)/4
    s=summarize(g,sp.zeros(4,0))
    assert bracket(s,Q(1))==(Q(3,4),Q(3,4))
    g=sp.diag(Q(7,10),Q(1,10),Q(1,10),Q(1,10))
    s=summarize(g,sp.Matrix([1,0,0,0]))
    for lam in (Q(1,10),Q(1,4)):
        a,b=exact_bounds(s,lam)
        assert a==b==sp.trace(g*(g+lam*sp.eye(4)).inv())
    assert qualifies(*bracket(s,Q(1)))
    # Low rank is permitted, but a zero lower endpoint proves no root existence.
    g=gram(sp.Matrix([[1,1],[0,0]]))
    assert not qualifies(*bracket(summarize(g,sp.zeros(2,0)),Q(3,2)))


if __name__=='__main__':
    print(json.dumps(panel(),indent=2))
