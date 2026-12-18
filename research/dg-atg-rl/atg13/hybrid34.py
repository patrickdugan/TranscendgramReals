"""Deterministic conditional FP64 damped-polar reference; no training."""
import math, json, time, sys
from fractions import Fraction as F
import numpy as np
U=F(1,2**53)
TOL=F(1,20)
GEMMS=0

def gamma(k):
    z=k*U
    if z>=1: raise ValueError('arithmetic budget')
    return z/(1-z)

def up(x):
    y=float(x)
    if not math.isfinite(y): raise ValueError('overflow')
    return F(math.nextafter(y,math.inf) if F(y)<x else y)

def su(x):
    if x<0: raise ValueError('negative square')
    y=math.sqrt(float(x))
    if x and not y: raise ValueError('underflow')
    while F(y)**2<x: y=math.nextafter(y,math.inf)
    return F(y)

def sd(x):
    y=su(x)
    while y*y>x: y=F(math.nextafter(float(y),0.))
    return y

def norm(a):
    z=float(np.sum(a*a))
    if not math.isfinite(z) or (not z and np.any(a)): raise ValueError('bad norm')
    return su(F(z)/(1-gamma(2*a.size+2)))

class M:
    def __init__(self,a,e=F(0),op=None):
        self.a=a; self.e=up(e); self.n=norm(a)
        self.op=min(self.n+self.e,op) if op is not None else self.n+self.e
    @property
    def T(self): return M(self.a.T,self.e,self.op)
    def sub(self,b,op=None):
        return M(self.a-b.a,self.e+b.e+U*(self.n+b.n),op)
    def add(self,b): return self.sub(b.scale(F(-1)))
    def scale(self,s,op=None):
        f=F(float(s)); return M(float(f)*self.a,abs(s)*self.e+(abs(s-f)+U*abs(f))*self.n,op if op is not None else abs(s)*self.op)
    def mm(self,b,op=None):
        global GEMMS
        GEMMS+=1
        return M(self.a@b.a,gamma(2*self.a.shape[1]+2)*self.n*b.n+self.e*b.op+(self.op+self.e)*b.e,op if op is not None else self.op*b.op)
    def colscale(self,b):
        w=np.diag(b.a); return M(self.a*w, U*self.n*max(map(abs,map(F,w)))+self.e*b.op+(self.op+self.e)*b.e,self.op*b.op)
    def trace(self):
        d=np.diag(self.a); v=F(float(np.sum(d))); e=su(F(len(d)))*self.e+gamma(len(d)+1)*su(F(len(d)))*norm(d)
        return v-e,v+e

def basis(v):
    a=M(v); defect=a.T.mm(a).sub(M(np.eye(v.shape[1]))); d=defect.n+defect.e
    if d>=F(1,2): raise ValueError('basis defect')
    return M(v,d,F(1)) # exact witness is polar correction Q

def diag_rayleigh(q,gq):
    k=q.a.shape[1]; z=np.sum(q.a*gq.a,axis=0)
    e=up(q.e*gq.op+(q.op+q.e)*gq.e+gamma(2*q.a.shape[0]+2)*q.n*gq.n)
    lo=[max(F(0),F(float(x))-e) for x in z]; hi=[F(float(x))+e for x in z]
    if any(a>b for a,b in zip(lo,hi)): raise ValueError('diagonal interval')
    return lo,hi

def invsqrt(l,h):
    a,b=1/su(h),1/sd(l); v=F(float((a+b)/2)); return v,max(abs(v-a),abs(v-b))

def diag_model(lo,hi,lam):
    pairs=[invsqrt(a+lam,b+lam) for a,b in zip(lo,hi)]
    return M(np.diag([float(a) for a,_ in pairs]),su(sum(e*e for _,e in pairs)),1/sd(min(lo)+lam))

def head_bounds(lo,hi,lam):
    return sum(x/(x+lam) for x in lo),sum(x/(x+lam) for x in hi)

class Prepared:
    def __init__(self,x):
        x=np.asarray(x,dtype=np.float64)
        if x.ndim!=2 or not x.size or not np.isfinite(x).all(): raise ValueError('finite nonempty matrix required')
        self.trans=x.shape[0]<x.shape[1]; x=x.T.copy() if self.trans else x
        self.x=M(x); self.n=x.shape[1]
        self.t=F(float(np.sum(x*x))); self.tau=1/(1-gamma(2*x.size+2))
        if self.t<=0: raise ValueError('zero input')
        self.g=self.x.T.mm(self.x).scale(1/self.t,op=self.tau)

class Model:
    def __init__(self,x,k,d):
        global GEMMS
        prep=x if isinstance(x,Prepared) else Prepared(x)
        self.trans,self.x,self.n,self.t,self.tau,self.g=prep.trans,prep.x,prep.n,prep.t,prep.tau,prep.g
        n=self.n; self.k=k; self.d=d
        if not 0<=k<=n or d<0: raise ValueError('rank or degree')
        g=self.g; self.lo=[]; self.hi=[]; self.head=F(0); self.tail=F(0)
        self.q=None; self.r=n-k
        if k:
            if k==n: _,v=np.linalg.eigh((g.a+g.a.T)*.5)
            else:
                rng=np.random.default_rng(34007); v=rng.normal(size=(n,k))
                for _ in range(4): v=np.linalg.qr(g.a@v,mode='reduced')[0]
                w,vv=np.linalg.eigh(v.T@g.a@v); v=v@vv; GEMMS+=7
            self.q=basis(v); gq=g.mm(self.q)
            self.lo,self.hi=diag_rayleigh(self.q,gq)
            diag=M(np.diag([float((a+b)/2) for a,b in zip(self.lo,self.hi)]),su(sum(max(abs(F(float((a+b)/2))-a),abs(F(float((a+b)/2))-b))**2 for a,b in zip(self.lo,self.hi))))
            err=gq.sub(self.q.colscale(diag)); self.head=up((err.n+err.e)**2)
            self.tail=self.head # ||C||^2 <= ||E Q||^2
        if not self.r: return
        eye=M(np.eye(n),op=F(1)); self.p=eye if not k else eye.sub(self.q.mm(self.q.T),op=F(1))
        b=g if not k else g.sub(self.q.mm(gq.T)).sub(gq.sub(self.q.mm(self.q.T.mm(gq))).mm(self.q.T),op=self.tau)
        # The tail has no mass on Q. Spectral cap from two powers; no eigenvalues.
        l,h=b.trace(); mean=F(float(max(F(0),(l+h)/(2*self.r))))
        center=b.sub(self.p.scale(mean))
        rho=center.n+center.e
        if d:
            c2=center.mm(center)
            rho=min(rho,su(c2.n+c2.e))
        low=max(F(0),mean-rho); high=min(self.tau,mean+rho)
        if high<low: raise ValueError('bad spectral interval')
        self.center=(low+high)/2; self.radius=(high-low)/2; self.low=low; self.high=high
        # Radius zero is possible in exact arithmetic; a positive floor is harmless.
        self.radius=max(self.radius,F(1,2**50))
        z=b.sub(self.p.scale(self.center)).scale(1/self.radius,op=F(1))
        self.powers=[self.p,z] if d else [self.p]; self.mom=[(F(self.r),F(self.r)),z.trace()]
        if not d:
            self.mom.append((F(0),min(F(self.r),(z.n+z.e)**2))); self.moment_even=self.mom[-1][1]; return
        for j in range(2,d+1):
            a=z.mm(self.powers[-1],op=F(1)); self.powers.append(a); self.mom.append(a.trace())
        # Frobenius inner products of represented powers double moments.
        a=self.powers[d]
        for j in range(1,d+1):
            b=self.powers[j]; v=F(float(np.sum(a.a*b.a.T)))
            e=a.e*su(F(self.r))+a.n*b.e+gamma(2*n*n+2)*a.n*b.n
            self.mom.append((max(-self.r,v-e),min(self.r,v+e)))
        self.moment_even=max(F(0),self.mom[-1][1])
    def gap(self,lam):
        return (self.head/(min(self.lo)+lam)**2 if self.k else F(0))+(self.tail/(self.low+lam)**2 if self.r else F(0))
    def bounds(self,lam):
        lo,hi=head_bounds(self.lo,self.hi,lam)
        if self.r:
            c=self.center+lam; q=self.radius/c
            if q>=1: return F(0),self.n*self.tau/(self.tau+self.n*lam)
            a=b=F(0)
            for j,(l,h) in enumerate(self.mom):
                x,y=sorted(((-q)**j*l,(-q)**j*h)); a+=x; b+=y
            tail=self.moment_even*q**len(self.mom)/(1-q)
            lo+=self.r-lam/c*(b+tail); hi+=self.r-lam/c*(a-tail)
        return max(F(0),lo-self.gap(lam)),min(hi,self.n*self.tau/(self.tau+self.n*lam))
    def bracket(self,r):
        # Proposal only: floating series, then independent rational endpoints.
        p=np.array([float((a+b)/2) for a,b in zip(self.lo,self.hi)])
        moments=[float((a+b)/2) for a,b in self.mom] if self.r else []
        a,b=0.,float(self.tau*(1/r-F(1,self.n)))
        for _ in range(48):
            z=(a+b)/2; val=float(np.sum(p/(p+z)))
            if self.r:
                c=float(self.center)+z; q=float(self.radius)/c
                if q>=1: val=math.inf
                else: val+=self.r-z/c*sum((-q)**j*v for j,v in enumerate(moments))
            if val>float(r): a=z
            else: b=z
        for width in (F(1,1000),F(1,200),F(1,50),F(1,25)):
            lo,hi=F(b)*(1-width),F(b)*(1+width)
            if lo>0 and self.bounds(lo)[0]>=r and self.bounds(hi)[1]<=r: return lo,hi
        return None
    def emit(self,lam):
        head=None; polyerr=F(0)
        if self.k: head=self.x.mm(self.q).colscale(diag_model(self.lo,self.hi,lam)).mm(self.q.T)
        if self.r:
            c=self.center+lam; q=self.radius/c
            if q>=1: raise ValueError('series domain')
            p=self.powers[0]; coef=F(1)
            for j in range(1,self.d+1):
                coef*= -q*F(2*j-1,2*j); p=p.add(self.powers[j].scale(coef))
            v,e=invsqrt(c,c); tail=self.x.mm(p.scale(v)); tail=M(tail.a,tail.e+self.x.op*e*(p.n+p.e),None)
            head=tail if head is None else head.add(tail)
            # Weighted L2 Taylor tail; |z|^(2d+2) <= |z|^(2d).
            coeff=F(math.comb(2*(self.d+1),self.d+1),4**(self.d+1))
            polyerr=su(self.high/c*self.moment_even)*coeff*q**(self.d+1)/(1-q)
        v,e=invsqrt(self.t,self.t); out=head.scale(v); out=M(out.a,out.e+e*(head.n+head.e))
        return out,polyerr

def run(x,k,d,r=None):
    try:
        m=Model(x,k,d); r=F(m.n,4) if r is None else F(r)
        if not 0<r<m.n: raise ValueError('invalid target')
        ab=m.bracket(r)
        if ab is None: return None,dict(status='bracket')
        a,b=ab; damp=1-sd(a/b); residual=su(m.gap(b))/sd(r)
        if damp+residual>TOL: return None,dict(status='model',bound=float(damp+residual))
        out,pe=m.emit(b); y=out.a; on=norm(y); adj=F(0)
        if on**2>r:
            s=sd(r)/(on*(1+4*gamma(2*y.size+2)))
            v=float(s)
            if F(v)>s: v=math.nextafter(v,0.)
            y=v*y; adj=(1-F(v)+U*F(v))*on
        total=damp+residual+(pe+out.e+adj)/sd(r)
        rec=dict(status='pass' if total<=TOL and norm(y)**2<=r else 'numeric',bound=float(total),damp=float(damp),residual=float(residual),poly=float(pe/sd(r)),numeric=float(out.e/sd(r)),adjust=float(adj/sd(r)))
        return (y.T if m.trans else y,rec) if rec['status']=='pass' else (None,rec)
    except (ValueError,OverflowError,ZeroDivisionError,np.linalg.LinAlgError) as e: return None,dict(status='reject',reason=str(e))

def route(x,r=None):
    try: prep=Prepared(x)
    except (ValueError,OverflowError,ZeroDivisionError) as e: return None,dict(status='reject',reason=str(e))
    n=prep.n; r=F(n,4) if r is None else F(r)
    if not 0<r<n: return None,dict(status='reject',reason='invalid target')
    # Shared Gram purity routes without an extra spectral decomposition.
    purity=float(prep.g.n**2*n)
    if purity<1.01: paths=[(0,0),(0,4),(n,0)]
    elif purity>2.5: paths=[(1,0),(1,8),(n,0)]
    else: paths=[(0,4),(0,8),(n,0)]
    hist=[]
    for k,d in paths:
        y,rec=run(prep,k,d,r); hist.append(dict(k=k,d=d,**rec))
        if y is not None: return y,dict(**rec,history=hist)
    return None,dict(status='reject',history=hist)

def oracle(x,r):
    u,s,v=np.linalg.svd(x,full_matrices=False); p=s*s/np.sum(s*s); a,b=0.,1/float(r)
    for _ in range(64):
        c=(a+b)/2
        if np.sum(p/(p+c))>r: a=c
        else: b=c
    return (u*np.sqrt(p/(p+b)))@v

def fixture(m,n,kind,seed):
    rng=np.random.default_rng(seed); u=np.linalg.qr(rng.normal(size=(m,n)),mode='reduced')[0]; v=np.linalg.qr(rng.normal(size=(n,n)))[0]
    s={'flat':np.ones(n),'rough':np.r_[2*np.sqrt(n-1),rng.uniform(.8,1.2,n-1)],'broad':np.geomspace(3,1,n),'spike':np.r_[8*n,np.ones(n-1)],'rank1':np.r_[1.,np.zeros(n-1)],'iid':None}[kind]
    return rng.normal(size=(m,n)) if s is None else (u*s)@v.T

def panel():
    rows=[]; rng=np.random.default_rng(34099)
    for m,n in ((128,32),(256,64),(512,128)):
        for kind in ('flat','rough','broad','spike','iid','rank1'):
            x=fixture(m,n,kind,34010+n); r=F(n,4); ref=oracle(x,float(r)); methods={'constant':(1,0),'broad':(0,8),'hybrid':(1,8),'gram':(n,0),'cascade':None}; times={k:[] for k in methods}; results={}; counts={}
            for _ in range(3):
                for name in rng.permutation(list(methods)):
                    global GEMMS
                    GEMMS=0; start=time.perf_counter(); y,rec=route(x) if methods[name] is None else run(x,*methods[name]); times[name].append((time.perf_counter()-start)*1000); counts[name]=GEMMS
                    if y is not None:
                        error=float(np.linalg.norm(y-ref)/math.sqrt(float(r))); assert kind!='rank1' and error<=rec['bound']+1e-10 and norm(y)**2<=r
                        rec.update(error=error,norm2=float(np.sum(y*y)))
                    results[name]=rec
            rows.append(dict(m=m,n=n,kind=kind,results=results,ms=times,gemms=counts))
    return rows

def test_theorem():
    rng=np.random.default_rng(34123)
    for _ in range(30):
        x=rng.normal(size=(9,6)); g=x.T@x; q=np.linalg.qr(rng.normal(size=(6,2)))[0]; p=q@q.T; i=np.eye(6); h=(q*np.diag(q.T@g@q))@q.T+(i-p)@g@(i-p)
        for lam in (.01,1.,10.):
            s=g+lam*i; t=h+lam*i; j=np.linalg.inv(t); e=g-h; w,v=np.linalg.eigh(s); z,u=np.linalg.eigh(t)
            gap=np.linalg.norm(e@j)**2; rg=np.trace(g@np.linalg.inv(s)); rh=np.trace(h@j)
            assert -1e-10<=rh-rg<=gap+1e-10
            assert np.linalg.norm(x@((u/np.sqrt(z))@u.T-(v/np.sqrt(w))@v.T))**2<=gap+1e-10

def test_exact_moments():
    import sympy as sp
    x=np.array([[1.,2.],[3.,-1.],[0.,1.]])
    m=Model(x,0,4); g=sp.Matrix(x.astype(int).tolist()); g=g.T*g/sp.Rational(m.t)
    z=(g-sp.Rational(m.center)*sp.eye(2))/sp.Rational(m.radius)
    for j,(a,b) in enumerate(m.mom): assert a<=F(sp.trace(z**j))<=b
    for lam in (F(1,3),F(1),F(2)):
        a,b=m.bounds(lam); exact=F(sp.trace(g*(g+sp.Rational(lam)*sp.eye(2)).inv())); assert a<=exact<=b

def test_outputs():
    for kind in ('flat','rough','broad','spike','iid'):
        x=fixture(64,16,kind,34201); r=F(4); ref=oracle(x,4.)
        for k,d in ((0,8),(1,8),(16,0)):
            y,rec=run(x,k,d)
            if y is not None:
                assert np.linalg.norm(y-ref)/2<=rec['bound']+1e-10 and norm(y)**2<=r
            if k==16 or (k==1 and kind=='rough'): assert y is not None
        y,_=run(x,16,0); z,_=run(x.T,16,0); np.testing.assert_allclose(y,z.T,atol=1e-12)
    x=np.zeros((16,8)); x[0,0]=1
    for k,d in ((0,8),(1,8),(8,0)): assert run(x,k,d)[0] is None
    assert route(x)[0] is None
    for kind in ('flat','rough','iid'):
        x=fixture(64,16,kind,34201); y,rec=route(x); assert y is not None and np.linalg.norm(y-oracle(x,4.))/2<=rec['bound']+1e-10

if __name__=='__main__': print(json.dumps(panel(),indent=2))
