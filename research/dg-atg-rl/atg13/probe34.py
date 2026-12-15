"""Independent checked SVD comparator, synthesis and quantum diagnostics."""
import json, math, time, sys, resource, platform
from fractions import Fraction as F
import numpy as np
import hybrid34 as h

PRIME=((4.0848,-6.8946,2.9270),(3.9505,-6.3029,2.6377),(3.7418,-5.5913,2.3037),(2.8769,-3.1427,1.2046),(2.8366,-3.0525,1.2012))

def checked_svd(x,r):
    try:
        trans=x.shape[0]<x.shape[1]; x=x.T if trans else x
        a=h.M(x); t=F(float(np.sum(x*x))); n=x.shape[1]
        u,s,v=np.linalg.svd(x,full_matrices=False); u=h.basis(u); v=h.basis(v.T)
        sd=h.M(np.diag(s)); e=a.sub(u.colscale(sd).mm(v.T)); err=e.n+e.e
        lo=[max(F(0),F(float(z))-err)**2/t for z in s]; hi=[(F(float(z))+err)**2/t for z in s]
        p=s*s/float(t); l,b=0.,1/float(r)
        for _ in range(48):
            z=(l+b)/2
            if np.sum(p/(p+z))>float(r): l=z
            else: b=z
        for width in (F(1,1000),F(1,200),F(1,50),F(1,25)):
            l,b1=F(b)*(1-width),F(b)*(1+width)
            if l>0 and h.head_bounds(lo,hi,l)[0]>=r and h.head_bounds(lo,hi,b1)[1]<=r: break
        else: return None,dict(status='bracket')
        pairs=[h.invsqrt(F(float(z))**2+t*b1,F(float(z))**2+t*b1) for z in s]
        c=np.array([float(F(float(z))*v0) for z,(v0,_) in zip(s,pairs)]); ce=h.su(sum((F(float(z))*e0+abs(F(float(c0))-F(float(z))*v0))**2 for z,c0,(v0,e0) in zip(s,c,pairs)))
        out=u.colscale(h.M(np.diag(c),ce,F(1))).mm(v.T); y=out.a; on=h.norm(y); adj=F(0)
        if on**2>r:
            z=h.sd(r)/(on*(1+4*h.gamma(2*y.size+2))); f=float(z)
            if F(f)>z: f=math.nextafter(f,0.)
            y=f*y; adj=(1-F(f)+h.U*F(f))*on
        total=1-h.sd(l/b1)+(err/h.sd(t*b1)+out.e+adj)/h.sd(r)
        status='pass' if total<=h.TOL and h.norm(y)**2<=r else 'numeric'
        return ((y.T if trans else y) if status=='pass' else None),dict(status=status,bound=float(total))
    except (ValueError,ZeroDivisionError,OverflowError,np.linalg.LinAlgError) as e: return None,dict(status='reject',reason=str(e))

def other(x,kind):
    if kind=='raw': return x.copy(),0
    if kind=='fixed':
        u,s,v=np.linalg.svd(x,full_matrices=False); return (u*(s/np.sqrt(s*s+3*np.sum(s*s)/len(s))))@v,1
    trans=x.shape[0]<x.shape[1]; y=x.T.copy() if trans else x.copy(); y/=np.linalg.norm(y)+1e-8
    co=PRIME if kind=='prime' else ((3.4445,-4.7750,2.0315),)*5
    for a,b,c in co:
        g=y.T@y; y=a*y+y@(b*g+c*(g@g))
    return (y.T if trans else y),15

def quantum():
    x=np.array([[1.,2.],[3.,-1.]])
    psi=x.ravel()/np.linalg.norm(x); joint=np.kron(psi,psi).reshape(2,2,2,2)
    swapped=joint.transpose(0,3,2,1); out0=(joint+swapped)/2; out1=(joint-swapped)/2
    p0=float(np.sum(out0*out0)); p1=float(np.sum(out1*out1)); g=x.T@x/np.sum(x*x); purity=float(np.trace(g@g))
    assert abs(p0+p1-1)<1e-14 and abs(2*p0-1-purity)<1e-14
    return dict(p0=p0,p1=p1,purity=purity,shots_abs_1e3=math.ceil(2*math.log(200)/1e-6),shots_flat2048_10pct=math.ceil(2*math.log(200)/(0.1/2048)**2))

def synthesis():
    # Degree-two rational Taylor candidate for (1+z/4)^(-1/2).
    # Exact Bernstein coefficients on z=2t-1 give an interval proof.
    import sympy as s
    t=s.symbols('t'); z=2*t-1; p=1-z/8+3*z*z/128; delta=s.Rational(1,100)
    def bern(poly):
        a=s.Poly(s.expand(poly),t); n=a.degree()
        return [sum(a.nth(j)*s.binomial(i,j)/s.binomial(n,j) for j in range(i+1)) for i in range(n+1)]
    polynomials=[p,(1+z/4)*p*p-(1-delta)**2,(1+delta)**2-(1+z/4)*p*p]
    b=[min(bern(v)) for v in polynomials]; assert all(v>0 for v in b)
    return dict(bernstein_min=list(map(str,b)),relative_error='1/100',q='1/4',degree=2)

def test_comparator():
    for kind in ('flat','rough','spike','broad','iid'):
        x=h.fixture(64,16,kind,34301); y,c=checked_svd(x,F(4)); assert y is not None and h.norm(y)**2<=4 and np.linalg.norm(y-h.oracle(x,4.))/2<=c['bound']+1e-10
    x=np.zeros((16,8)); x[0,0]=1; assert checked_svd(x,F(2))[0] is None

def test_other():
    quantum(); synthesis()

def measure(m,n,kind,method,seed=34501):
    x=h.fixture(max(m,n),min(m,n),kind,seed) if kind!='iid' else np.random.default_rng(seed).normal(size=(max(m,n),min(m,n)))
    if m<n: x=x.T.copy()
    r=F(min(m,n),4); times=[]; rec={}
    for _ in range(3):
        h.GEMMS=0; start=time.perf_counter()
        if method=='cascade': y,rec=h.route(x)
        elif method=='gram': y,rec=h.run(x,min(m,n),0)
        elif method=='svd': y,rec=checked_svd(x,r)
        else:
            y,c=other(x,method); rec=dict(status='different_family',gemms=c)
        times.append((time.perf_counter()-start)*1000)
    rec.update(ms=times,gemms=rec.get('gemms',h.GEMMS),peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if y is not None:
        rec['norm2']=float(np.sum(y*y))
        if method in ('cascade','gram','svd'):
            ref=h.oracle(x,float(r)); err=float(np.linalg.norm(y-ref)/math.sqrt(float(r))); assert err<=rec['bound']+1e-10 and h.norm(y)**2<=r; rec['error']=err
    return dict(m=m,n=n,kind=kind,method=method,rec=rec)

if __name__=='__main__':
    if len(sys.argv)>1: print(json.dumps(measure(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3],sys.argv[4])))
    else: print(json.dumps(dict(quantum=quantum(),synthesis=synthesis(),python=platform.python_version(),numpy=np.__version__)))
