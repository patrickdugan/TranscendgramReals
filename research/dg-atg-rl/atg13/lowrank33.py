"""ATG-33: full-direction certification by diagonal Ritz/constant-tail models.

Conditional on normal finite FP64 arithmetic and ideal independent sign probes.
"""
import json
import math
import time
from fractions import Fraction as F

import numpy as np
from scipy.linalg import hadamard

U = F(1, 1 << 53)
L = 128
RANKS = (0, 1, 2, 4, 8)
TOL = F(1, 20)


def gamma(k):
    z = k*U
    if z >= 1:
        raise ValueError('roundoff bound exhausted')
    return z/(1-z)


def sqrt_up(x):
    y = math.sqrt(float(x))
    if not math.isfinite(y) or (not y and x):
        raise ValueError('square root outside normal reference domain')
    while F(y)**2 < x:
        y = math.nextafter(y, math.inf)
    return F(y)


def sqrt_down(x):
    y = sqrt_up(x)
    while y*y > x:
        y = F(math.nextafter(float(y), 0.))
    return y


def norm(x):
    v = float(np.sum(x*x))
    if not math.isfinite(v) or (not v and np.any(x)):
        raise ValueError('invalid norm')
    return sqrt_up(F(v)/(1-gamma(2*x.size+2)))


def norm_lower(x):
    v = F(float(np.sum(x*x)))
    return sqrt_down(v/(1+gamma(2*x.size+2)))


def mm(a,b):
    return a@b, gamma(2*a.shape[1]+2)*norm(a)*norm(b)


def sub(a,b):
    return a-b, U*(norm(a)+norm(b))


def defect(v):
    g,e=mm(v.T,v); r,er=sub(g,np.eye(v.shape[1]))
    d=norm(r)+e+er
    if d>=F(1,2):
        raise ValueError('basis defect')
    return d


class Gram:
    def __init__(self,x):
        x=np.asarray(x,dtype=float)
        if x.ndim!=2 or not np.isfinite(x).all():
            raise ValueError('finite matrix required')
        self.transposed=x.shape[0]<x.shape[1]
        self.x=x.T.copy() if self.transposed else x
        m,n=self.x.shape; self.n=n
        self.t=F(float(np.sum(self.x*self.x)))
        if self.t<=0:
            raise ValueError('nonpositive trace')
        g=gamma(2*m*n+2)
        self.tlo,self.thi=self.t/(1+g),self.t/(1-g)
        self.trace_lo,self.trace_hi=self.tlo/self.t,self.thi/self.t
        # Work with X.T X / represented t, keeping trace uncertainty separate.
        self.factor=((1+gamma(2*n+2))*(1+gamma(2*m+2))*(1+U)-1)*self.trace_hi

    def apply(self,z):
        return (self.x.T@(self.x@z))/float(self.t),self.factor*norm(z)


def interval_mid(a,b):
    f=float((a+b)/2)
    return f,max(abs(F(f)-a),abs(F(f)-b))


def summarize(g,v,z,gz,egz):
    n,k=v.shape
    if not k:
        al,ah=g.trace_lo/n,g.trace_hi/n; af,ar=interval_mid(al,ah)
        r,er=sub(gz,af*z)
        e=egz+er+(ar+U*abs(F(af)))*norm(z)
        tail=(norm(r)+e)**2/(L*F(1,4))
        return (),(),al,ah,F(0),tail,F(0)
    delta=defect(v)
    gv,egv=g.apply(v); a,ea=mm(v.T,gv)
    err=ea+2*egv+3*delta*g.trace_hi
    dl=tuple(max(F(0),F(x)-err) for x in np.diag(a))
    dh=tuple(min(g.trace_hi,F(x)+err) for x in np.diag(a))
    if any(l>h for l,h in zip(dl,dh,strict=True)):
        raise ValueError('invalid projected diagonal')
    al,ah=max(F(0),(g.trace_lo-sum(dh))/(n-k)),min(g.trace_hi,(g.trace_hi-sum(dl))/(n-k))
    # Stable tail mass from the rectangular residual; avoids trace cancellation.
    xv,ex=mm(g.x,v); xp,ep=mm(xv,v.T); xr,er=sub(g.x,xp)
    xe=er+ep+2*ex+delta*norm(g.x)
    al=max(al,max(F(0),norm_lower(xr)-xe)**2/(g.t*(n-k)))
    ah=min(ah,(norm(xr)+xe)**2/(g.t*(n-k)))
    if al>ah:
        raise ValueError('invalid tail trace')
    mids=[interval_mid(l,h) for l,h in zip(dl,dh,strict=True)]
    ds=np.array([x for x,_ in mids]); dr=sqrt_up(sum(e*e for _,e in mids)); dm=max(map(abs,map(F,ds)))
    r,er=sub(gv,v*ds)
    e=er+U*norm(v)*dm+egv+delta*(g.trace_hi+dm)+dr
    head=(norm(r)+e)**2
    coef,ec=mm(v.T,z); vc,evc=mm(v,coef); w,ew0=sub(z,vc)
    ew=ew0+evc+2*ec+delta*norm(z)
    gvc,egvc=mm(gv,coef); y,ey0=sub(gz,gvc)
    ey=ey0+egz+egvc+egv*norm(coef)+2*g.trace_hi*ec+g.trace_hi*delta*norm(z)
    af,ar=interval_mid(al,ah); r,er=sub(y,af*w)
    e=ey+abs(F(af))*ew+ar*norm(z)+U*abs(F(af))*norm(w)+er
    tail=(norm(r)+e)**2/(L*F(1,4))
    return dl,dh,al,ah,head,tail,delta


def gap(s,lam):
    dl,_,al,_,head,tail,_=s
    return (head/(min(dl)+lam)**2 if dl else F(0))+tail/(al+lam)**2


def bounds(s,g,lam):
    n=g.n
    dl,dh,al,ah,head,tail,_=s; m=n-len(dl)
    lo=sum(p/(p+lam) for p in dl)+m*al/(al+lam)
    hi=sum(p/(p+lam) for p in dh)+m*ah/(ah+lam)
    purity=min(g.trace_hi**2,sum(p*p for p in dh)+m*ah*ah+head+tail)
    return max(F(0),g.trace_lo**2/(purity+lam*g.trace_hi),lo-gap(s,lam)),min(hi,n*g.trace_hi/(g.trace_hi+n*lam))


def bracket(s,g,target,steps=42):
    a,b=F(0),g.trace_hi*(1/target-F(1,g.n))
    h=b
    for _ in range(steps):
        mid=(a+h)/2
        if bounds(s,g,mid)[0]>=target:
            a=mid
        else:
            h=mid
    l=F(0)
    for _ in range(steps):
        mid=(l+b)/2
        if bounds(s,g,mid)[1]<=target:
            b=mid
        else:
            l=mid
    if not 0<a<=b:
        return None
    assert bounds(s,g,a)[0]>=target and bounds(s,g,b)[1]<=target
    return a,b


def invsqrt_interval(tlo,thi,l,h,lam):
    return 1/sqrt_up(thi*(h+lam)),1/sqrt_down(tlo*(l+lam))


def shrink(out,target):
    on=norm(out); e=F(0)
    if on*on>target:
        reserve=1-4*gamma(2*out.size+2)
        if reserve<=0:
            raise ValueError('norm reserve exhausted')
        q=reserve*sqrt_down(target)/(on*(1+U)); f=float(q)
        while F(f)>q:
            f=math.nextafter(f,0.)
        out=out*f
        e=(1-F(f)+U*F(f))*on
    if norm(out)**2>target:
        raise ValueError('norm guard failed')
    return out,e


def emit(g,v,s,lam,target):
    dl,dh,al,ah,_,_,delta=s; m=g.n-len(dl)
    tl,th=invsqrt_interval(g.t,g.t,al,ah,lam)
    beta,be=interval_mid(tl,th); out=g.x*beta
    numeric=U*abs(F(beta))*norm(g.x)
    ce=m*ah*be**2
    if dl:
        ints=[invsqrt_interval(g.t,g.t,l,h,lam) for l,h in zip(dl,dh,strict=True)]
        k=np.array([interval_mid(l,h)[0]-beta for l,h in ints])
        for hi,(l,h),c in zip(dh,ints,k,strict=True):
            mid=F(beta)+F(c); ce+=hi*max(abs(mid-l),abs(mid-h))**2
        km=max(map(abs,map(F,k)))
        xv,ex=mm(g.x,v); scaled=xv*k
        es=km*(ex+U*norm(xv)); corr,ec=mm(scaled,v.T)
        numeric+=ec+2*es+3*delta*km*sqrt_up(g.thi)+U*(norm(out)+norm(corr))
        out+=corr
    numeric+=sqrt_up(g.t*ce)
    out,adjust=shrink(out,target)
    return out,numeric,adjust


def select(x,seed=3300,target=None):
    g=Gram(x); n=g.n; target=F(n,4) if target is None else F(target)
    if not 0<target<n:
        raise ValueError('target')
    rng=np.random.default_rng(seed)
    z=2.*rng.integers(0,2,size=(n,L))-1
    train=rng.normal(size=(n,min(8,n)))
    gz,egz=g.apply(z); hist=[]
    for k in RANKS:
        if k>=n:
            continue
        if k==1:
            y,_=g.apply(train); y,_=g.apply(y)
            basis,_=np.linalg.qr(y,mode='reduced')
            gb,_=g.apply(basis); a=basis.T@gb
            _,v=np.linalg.eigh((a+a.T)/2); basis=basis@v[:,::-1]
        v=basis[:,:k] if k else np.zeros((n,0))
        s=summarize(g,v,z,gz,egz); br=bracket(s,g,target)
        row={'k':k}; hist.append(row)
        if br is None:
            row['status']='no_bracket'; continue
        a,b=br
        damp=1-sqrt_down(a/b); model=sqrt_up(gap(s,b))/sqrt_down(target)
        row.update(a=float(a),b=float(b),damp=float(damp),model=float(model))
        if damp+model>TOL:
            row['status']='model'; continue
        out,e,adj=emit(g,v,s,b,target)
        numeric=e/sqrt_down(target); adjustment=adj/sqrt_down(target)
        total=damp+model+numeric+adjustment
        row.update(numeric=float(numeric),adjust=float(adjustment),bound=float(total),status='pass' if total<=TOL else 'numeric')
        if total<=TOL:
            return (out.T if g.transposed else out),hist
    return None,hist


def dense(x,target):
    """Checked thin SVD proposal; no random sampling in this comparator."""
    g=Gram(x); x=g.x; n=g.n
    u,s,vh=np.linalg.svd(x,full_matrices=False); v=vh.T
    du,dv=defect(u),defect(v); sm=max(map(abs,map(F,s)))
    rec,e=mm(u*s,vh); r,er=sub(x,rec)
    resid=norm(r)+er+e+2*U*norm(u)*sm+(2*du+dv)*sm
    low=[max(F(0),F(p)-resid)**2/g.thi for p in s]
    high=[min(F(1),(F(p)+resid)**2/g.tlo) for p in s]
    p=s*s/float(g.t); lo,hi=0.,float(1/target-F(1,n))
    for _ in range(60):
        mid=(lo+hi)/2
        if np.sum(p/(p+mid))>float(target): lo=mid
        else: hi=mid
    a=F(.995*(lo+hi)/2); b=min(1/target-F(1,n),F(1.005*(lo+hi)/2))
    scale=1<<48
    def rank(ps,lam,up):
        f=math.ceil if up else math.floor
        return F(sum(f(scale*p/(p+lam)) for p in ps),scale)
    if not 0<a<=b or rank(low,a,False)<target or (b!=1/target-F(1,n) and rank(high,b,True)>target):
        return None,{'status':'no_bracket'}
    coeff=[]; ce=F(0)
    for x0 in map(F,s):
        l=x0/sqrt_up(x0*x0+b*g.thi); h=x0/sqrt_down(x0*x0+b*g.tlo)
        c,e=interval_mid(l,h); coeff.append(c); ce+=e*e
    c=np.array(coeff); cm=max(map(abs,map(F,c)))
    out,e=mm(u*c,vh)
    e+=sqrt_up(ce)+(2*du+dv)*cm+2*U*norm(u)*cm
    out,adj=shrink(out,target)
    total=1-sqrt_down(a/b)+(resid/sqrt_down(b*g.tlo)+e+adj)/sqrt_down(target)
    return ((out.T if g.transposed else out) if total<=TOL else None),dict(status='pass' if total<=TOL else 'numeric',bound=float(total))


def fixture(m,n,kind):
    w={'flat':lambda:np.ones(n),'moderate':lambda:np.r_[2*math.sqrt(n-1),np.ones(n-1)],
       'spike':lambda:np.r_[8*n,np.ones(n-1)],'twolevel':lambda:np.r_[np.full(2,n),np.ones(n-2)],
       'geometric':lambda:np.geomspace(64,1,n)}[kind]()
    x=np.tile(w[:,None]*hadamard(n,dtype=float),(m//n,1)); p=w*w; p/=p.sum()
    lo,hi=0.,3/n
    for _ in range(80):
        mid=(lo+hi)/2
        if np.sum(p/(p+mid))>n/4: lo=mid
        else: hi=mid
    ideal=np.tile(np.sqrt(p/(p+hi))[:,None]*hadamard(n,dtype=float)/math.sqrt(m),(m//n,1))
    return x,ideal


def gram_dense(x,target):
    """Numerical same-direction Gram comparator; not a certificate."""
    trans=x.shape[0]<x.shape[1]; x=x.T if trans else x
    t=float(np.sum(x*x)); n=x.shape[1]
    p,v=np.linalg.eigh((x.T@x)/t); p=np.maximum(p,0.)
    lo,hi=0.,1/float(target)-1/n
    for _ in range(60):
        mid=(lo+hi)/2
        if np.sum(p/(p+mid))>float(target): lo=mid
        else: hi=mid
    out=(x@((v/np.sqrt(p+hi))@v.T))/math.sqrt(t)
    return out.T if trans else out


def experiment(m,n,kind,seed=3300):
    x,ref=fixture(m,n,kind)
    t=time.perf_counter(); y,h=select(x,seed); ms=1000*(time.perf_counter()-t)
    t=time.perf_counter(); d,c=dense(x,F(n,4)); dm=1000*(time.perf_counter()-t)
    t=time.perf_counter(); gd=gram_dense(x,F(n,4)); gm=1000*(time.perf_counter()-t)
    def audit(y,c):
        if y is None: return None
        e=float(np.linalg.norm(y-ref)/np.linalg.norm(ref))
        assert e<=c['bound']+1e-10 and norm(y)**2<=F(n,4)
        return e
    return dict(m=m,n=n,kind=kind,seed=seed,history=h,error=audit(y,h[-1]),dense=c,dense_error=audit(d,c),ms=ms,dense_ms=dm,gram_ms=gm,gram_error=float(np.linalg.norm(gd-ref)/np.linalg.norm(ref)))


def random_panel():
    rows=[]
    for n in (32,64):
        for kind in ('mild_tail','rough_tail','iid'):
            for seed in (3311,3312,3313):
                rng=np.random.default_rng(seed); m=4*n
                x=rng.normal(size=(m,n))
                if kind!='iid':
                    u,_=np.linalg.qr(x); v,_=np.linalg.qr(rng.normal(size=(n,n)))
                    amp=.02 if kind=='mild_tail' else .20
                    w=np.r_[2*math.sqrt(n-1),rng.uniform(1-amp,1+amp,n-1)]
                    x=(u*w)@v.T
                y,h=select(x,seed+100000); d,c=dense(x,F(n,4))
                u,w,v=np.linalg.svd(x,full_matrices=False); p=w*w/np.sum(w*w)
                lo,hi=0.,3/n
                for _ in range(64):
                    mid=(lo+hi)/2
                    if np.sum(p/(p+mid))>n/4: lo=mid
                    else: hi=mid
                ref=(u*np.sqrt(p/(p+hi)))@v
                errs=[]
                for val,rec in ((y,h[-1]),(d,c)):
                    err=None if val is None else float(np.linalg.norm(val-ref)/np.linalg.norm(ref))
                    if val is not None:
                        assert err<=rec['bound']+1e-10 and norm(val)**2<=F(n,4)
                    errs.append(err)
                rows.append(dict(n=n,kind=kind,seed=seed,history=h,dense=c,errors=errs))
    return rows


def test_exact_summary():
    import sympy as sp
    x=np.array([[1.,2.,0.],[2.,-1.,1.],[0.,1.,3.],[1.,0.,1.]])
    g=Gram(x); z=2.*np.random.default_rng(3314).integers(0,2,size=(3,L))-1
    gz,ez=g.apply(z); v=np.eye(3)[:,:1]; s=summarize(g,v,z,gz,ez)
    a=sp.Matrix(x.astype(int).tolist()); a=a.T*a/sp.Rational(g.t)
    for lam in (F(1,100),F(1,4),F(2)):
        b,c=bounds(s,g,lam)
        exact=F(sp.trace(a*(a+sp.Rational(lam)*sp.eye(3)).inv()))
        assert b<=exact<=c
    assert all(r['dense']['status']=='pass' for r in random_panel())


def test_residual_theorem():
    rng=np.random.default_rng(3310)
    for _ in range(40):
        x=rng.normal(size=(8,5)); x/=np.linalg.norm(x); g=x.T@x
        q,_=np.linalg.qr(rng.normal(size=(5,2)),mode='reduced')
        d=np.diag(q.T@g@q); a=(1-d.sum())/3; p=q@q.T
        h=(q*d)@q.T+a*(np.eye(5)-p)
        for lam in (.001,.1,1.):
            w,v=np.linalg.eigh(g+lam*np.eye(5)); z,t=np.linalg.eigh(h+lam*np.eye(5))
            y=x@((t/np.sqrt(z))@t.T-(v/np.sqrt(w))@v.T)
            gap0=np.linalg.norm((g-h)@np.linalg.inv(h+lam*np.eye(5)))**2
            assert np.linalg.norm(y)**2<=gap0+1e-12
            gap1=np.trace(h@np.linalg.inv(h+lam*np.eye(5))-g@np.linalg.inv(g+lam*np.eye(5)))
            assert -1e-12<=gap1<=gap0+1e-12


def test_panel_and_rejection():
    for kind in ('flat','moderate','spike','twolevel','geometric'):
        row=experiment(64,16,kind)
        assert row['dense']['status']=='pass'
        if kind!='geometric': assert row['history'][-1]['status']=='pass'
    x=np.zeros((16,8)); x[0,0]=1
    assert select(x)[0] is None and dense(x,F(2))[0] is None
    x,_=fixture(64,16,'moderate'); a,_=select(x); b,_=select(x.T)
    np.testing.assert_allclose(a,b.T,atol=1e-12)


if __name__=='__main__':
    import sys
    if len(sys.argv)>1 and sys.argv[1]=='random':
        print(json.dumps(random_panel(),indent=2)); sys.exit(0)
    m,n=((512,128),(2048,512),(4096,1024))[int(sys.argv[1]) if len(sys.argv)>1 else 0]
    print(json.dumps([experiment(m,n,k) for k in ('flat','moderate','spike','twolevel','geometric')],indent=2))
