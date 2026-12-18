"""ATG-31: residual-checked shifted Krylov trace tests and dense fallback."""
import json
import math
import time
from fractions import Fraction as F

import numpy as np

from sketch30 import Gram, U, defect, fixture, gamma, mm, norm, sqrt_up, sub

CAP_PROBES = 64
CAP_POWERS = 4
ETA = F(3, 4)
PILOT = 16
STEPS = 16
T = F(4)  # 4*exp(-6)+2*exp(-4) < .05


def root_up(x, degree):
    if x < 0:
        raise ValueError('negative radicand')
    y = float(x)**(1/degree)
    while F(y)**degree < x:
        y = math.nextafter(y, math.inf)
    return F(y)


def signs(rng, n, k):
    return 2.*rng.integers(0, 2, size=(n, k))-1


def cap(g, z):
    """On the joint lower-tail event, a spectral upper bound for G."""
    assert z.shape == (g.n, CAP_PROBES)
    y, e, c = z, F(0), F(1)
    for j in range(1, CAP_POWERS+1):
        y, eg = g.apply(y)
        e = eg+c*e
        c = min(c, root_up((norm(y)+e)**2/(CAP_PROBES*(1-ETA)), 2*j))
    return c


def dot(a, b):
    value = F(float(np.sum(a*b)))
    err = gamma(2*a.size+2)*norm(a)*norm(b)
    return value, err


def lanczos(g, z, steps=STEPS, gz=None):
    """Batched independent scalar Lanczos proposals; no orthogonality claim."""
    n, k = z.shape
    prev = np.zeros_like(z)
    v = z/math.sqrt(n)
    old = np.zeros(k)
    vs, ds, es = [], [], []
    for j in range(steps):
        vs.append(v)
        gv = gz/math.sqrt(n) if j==0 and gz is not None else g.apply(v)[0]
        w = gv-prev*old
        d = np.sum(v*w, axis=0)
        w -= v*d
        beta = np.linalg.norm(w, axis=0)
        ds.append(d)
        if j+1 < steps:
            es.append(beta)
        prev = v
        v = np.divide(w, beta, out=np.zeros_like(w), where=beta>1e-15)
        old = beta
    tri = np.zeros((k,steps,steps))
    idx = np.arange(steps)
    tri[:,idx,idx] = np.asarray(ds).T
    tri[:,idx[:-1],idx[1:]] = tri[:,idx[1:],idx[:-1]] = np.asarray(es).T
    return np.asarray(vs), tri


def proposal(g, z, c, target, steps):
    _, tri = lanczos(g,z,steps)
    w,v = np.linalg.eigh(tri)
    w = np.clip(w,0,float(c)); weights = v[:,0,:]**2
    mean_g = g.n*np.mean(np.sum(weights*w,axis=1))
    lo, hi = 0., 1/float(target)-1/g.n
    for _ in range(48):
        mid = (lo+hi)/2
        beta = 1/(float(c)+mid)
        r = g.n*np.mean(np.sum(weights*w/(w+mid),axis=1))+beta*(1-mean_g)
        if r>float(target):
            lo=mid
        else:
            hi=mid
    return (lo+hi)/2


def endpoints(root, target, n):
    return F(.95*root), min(1/target-F(1,n), F(1.05*root))


def solve(vs, tri, lam):
    k, d, _ = tri.shape
    rhs = np.zeros((k,d,1)); rhs[:,0,0] = math.sqrt(vs.shape[1])
    coef = np.linalg.solve(tri+float(lam)*np.eye(d),rhs)[...,0]
    return np.einsum('dnk,kd->nk',vs,coef)


def quadratic_bounds(g, z, y, lam):
    """Enclose mean z^T G(G+lam I)^-1 z for represented signs."""
    if F(float(lam)) != lam or lam <= 0:
        raise ValueError('positive representable damping required')
    gy, eg = g.apply(y)
    zy, ezy = dot(z,y); yg, eyg = dot(y,gy); yy, eyy = dot(y,y)
    eyg += norm(y)*eg
    v = 2*zy-yg-lam*yy
    ev = 2*ezy+eyg+lam*eyy
    r, er = sub(z,gy)
    r, er2 = sub(r,float(lam)*y)
    error = norm(r)+er+er2+eg+U*lam*norm(y)
    k = z.shape[1]
    return (F(g.n)-lam*(v+ev)/k-error**2/k,
            F(g.n)-lam*(v-ev)/k, error**2/k)


def secant(c, lam):
    beta = 1/(c+lam)
    x = lam*beta
    # Downward square root by exact comparison of the represented float.
    a = math.sqrt(float(x))
    while F(a)**2 > x:
        a = math.nextafter(a, -math.inf)
    return beta, (1-F(a))**2


def threshold_test(n, k, interval, h, threshold, side):
    if side not in ('lower','upper'):
        raise ValueError('bad side')
    if (side=='lower' and threshold<=0) or (side=='upper' and threshold>=n*h):
        return True, 0.
    if (side=='lower' and threshold>=n*h) or (side=='upper' and threshold<=0):
        return False, 0.
    lo,hi = interval
    mass = threshold if side=='lower' else n*h-threshold
    margin = 2*sqrt_up(h*mass*T/k)+2*h*T/k
    slack = lo-threshold-margin if side=='lower' else threshold-hi-margin
    return slack>=0, float(slack)


def trace_test(g, z, vs, tri, gquad, c, lam, target, side):
    y = solve(vs,tri,lam)
    lo,hi,gap = quadratic_bounds(g,z,y,lam)
    beta,h = secant(c,lam)
    gl,gu = gquad
    ok,slack = threshold_test(g.n,z.shape[1],(lo-beta*gu,hi-beta*gl),h,target-beta,side)
    plain,plain_slack = threshold_test(g.n,z.shape[1],(lo,hi),c/(c+lam),target,side)
    return ok,slack,float(gap),plain,plain_slack


def qualified(a,b):
    return 0<a<=b and a>=F(361,400)*b


def select(x, seed, probes=256, steps=STEPS):
    g=Gram(x); target=F(g.n,4)
    rng=np.random.default_rng(seed)
    z=signs(rng,g.n,CAP_PROBES)
    c=cap(g,z)
    root=proposal(g,z[:,:PILOT],c,target,steps)
    a,b=endpoints(root,target,g.n)
    receipt=dict(cap=float(c),a=float(a),b=float(b),a_exact=str(a),b_exact=str(b),
                 probes=probes,steps=steps,qualified=False)
    if not qualified(a,b):
        return receipt
    # Independent validation after the pilot fixes both damping endpoints.
    z=signs(rng,g.n,probes)
    gz,eg=g.apply(z)
    q,e=dot(z,gz); e+=norm(z)*eg
    gquad=((q-e)/probes,(q+e)/probes)
    vs,tri=lanczos(g,z,steps,gz=gz)
    l,ls,lg,pl,pls=trace_test(g,z,vs,tri,gquad,c,a,target,'lower')
    if b==1/target-F(1,g.n):
        h,hs,hg,ph,phs=True,0.,0.,True,0.  # deterministic trace-one moment upper bound
    else:
        h,hs,hg,ph,phs=trace_test(g,z,vs,tri,gquad,c,b,target,'upper')
    receipt.update(qualified=bool(l and h),lower=bool(l),upper=bool(h),
                   lower_slack=ls,upper_slack=hs,solve_gap=max(lg,hg),
                   plain_qualified=bool(pl and ph),plain_lower_slack=pls,plain_upper_slack=phs,
                   columns=CAP_POWERS*CAP_PROBES+steps*(PILOT+probes)+probes*(1+int(b!=1/target-F(1,g.n))))
    return receipt


def dense(x):
    """Numerical eigensolve proposal, residual/orthogonality checked fallback."""
    g=Gram(x); m,n=g.x.shape
    raw=(g.x.T@g.x)/g.total
    a=(raw+raw.T)*.5
    trace_error=gamma(2*m*n+2)
    # Enclose eigenvalues of X.T X / represented trace first. Normalize by
    # a positive scalar interval afterwards, avoiding an additive trace error.
    ge=((1+gamma(2*m+2))*(1+U)-1)/(1-trace_error)+U*norm(raw)
    w,v=np.linalg.eigh(a)
    d=defect(v); rad=max(map(abs,map(F,w)))
    approx,e=mm(v*w,v.T); resid,er=sub(a,approx)
    radius=ge+norm(resid)+er+e+2*U*norm(v)*rad+3*d*rad
    lo,hi=0.,3/n
    for _ in range(50):
        mid=(lo+hi)/2
        if np.sum(np.maximum(w,0)/(np.maximum(w,0)+mid))>n/4:
            lo=mid
        else:
            hi=mid
    a,b=endpoints((lo+hi)/2,F(n,4),n)
    if not qualified(a,b):
        return dict(qualified=False,a=float(a),b=float(b),a_exact=str(a),b_exact=str(b),radius=float(radius))
    # Round each summand outward, avoiding huge common denominators.
    scale=1<<48
    def rank_bound(lam, upper):
        total=0
        for p in w:
            p=min(F(1),(F(p)+radius)*(1+trace_error)) if upper else max(F(0),(F(p)-radius)*(1-trace_error))
            q=scale*p/(p+lam)
            total+=math.ceil(q) if upper else math.floor(q)
        return F(total,scale)
    l=rank_bound(a,False)>=F(n,4)
    h=b==F(3,n) or rank_bound(b,True)<=F(n,4)
    return dict(qualified=bool(l and h),a=float(a),b=float(b),a_exact=str(a),b_exact=str(b),radius=float(radius))


def gram_budget(n, probes=256, steps=STEPS):
    """Conservative preflight: no more nominal GEMM work than forming Gram."""
    columns = CAP_POWERS*CAP_PROBES+steps*(PILOT+probes)+2*probes
    return 2*columns<=n


def routed(x, seed, probes=256, steps=STEPS):
    n=min(x.shape)
    if gram_budget(n,probes,steps):
        r=select(x,seed,probes,steps)
        if r['qualified']:
            return 'krylov',r
    return 'dense',dense(x)


def experiment(m,n,kind,seed=3100,probes=256,steps=STEPS):
    x,p=fixture(m,n,kind)
    start=time.perf_counter(); result=select(x,seed,probes,steps); elapsed=1000*(time.perf_counter()-start)
    start=time.perf_counter(); fallback=dense(x); dense_ms=1000*(time.perf_counter()-start)
    lo,hi=0.,3/n
    for _ in range(60):
        mid=(lo+hi)/2
        if np.sum(p/(p+mid))>n/4: lo=mid
        else: hi=mid
    root=(lo+hi)/2
    for r in (result,fallback):
        r['contains_root']=bool(r['a']-1e-14<=root<=r['b']+1e-14)
        assert not r['qualified'] or r['contains_root']
    return dict(m=m,n=n,kind=kind,seed=seed,root=root,selector=result,dense=fallback,
                selector_ms=elapsed,dense_ms=dense_ms,route_ms=elapsed+(0 if result['qualified'] else dense_ms),
                gram_budget_allowed=gram_budget(n,probes,steps))


def test_resolvent_exact():
    import sympy as sp
    x=np.array([[1.,2.],[3.,1.],[0.,1.]])
    g=Gram(x); z=np.array([[1.,1.],[1.,-1.]])
    a=sp.Matrix(x.astype(int).tolist()); a=a.T*a; a/=sp.trace(a)
    y=np.array([[.125,1.],[-.25,2.]])
    l=F(1,8); lo,hi,_=quadratic_bounds(g,z,y,l)
    zz=sp.Matrix(z.astype(int).tolist())
    exact=F(sp.trace(zz.T*a*(a+sp.Rational(l)*sp.eye(2)).inv()*zz)/2)
    assert lo<=exact<=hi
    vs,tri=lanczos(g,z,steps=2); y=solve(vs,tri,l)
    lo,hi,gap=quadratic_bounds(g,z,y,l)
    assert lo<=exact<=hi and gap<1e-20
    c=cap(g,signs(np.random.default_rng(1),2,CAP_PROBES))
    assert float(c)>=max(np.linalg.eigvalsh(np.asarray(a.tolist(),float)))
    beta,h=secant(c,l)
    for j in range(101):
        p=c*j/100
        assert 0<=p/(p+l)-beta*p<=h


def test_dense_and_routes():
    for kind in ('flat','moderate','spike','twolevel','geometric'):
        row=experiment(64,16,kind,probes=32)
        assert row['dense']['qualified'] and row['dense']['contains_root']
    assert not gram_budget(1024) and gram_budget(16384)
    path,receipt=routed(fixture(64,16,'geometric')[0],3100)
    assert path=='dense' and receipt['qualified']
    x=np.zeros((16,8)); x[0,0]=1
    assert not dense(x)['qualified']


if __name__=='__main__':
    import sys
    if sys.argv[1]=='sensitivity':
        print(json.dumps([experiment(4096,1024,'geometric',probes=p,steps=d)
                          for p in (64,128,256) for d in (4,8,16)],indent=2))
        sys.exit(0)
    m,n=((512,128),(2048,512),(4096,1024))[int(sys.argv[1])]
    print(json.dumps([experiment(m,n,k) for k in ('flat','moderate','spike','twolevel','geometric')],indent=2))
