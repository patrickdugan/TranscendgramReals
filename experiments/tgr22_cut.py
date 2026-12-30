from collections import defaultdict
from functools import reduce
from math import gcd

def mir(rows,bounds,weights,D,flip):
    # Congruence of integer linear combination of inequalities and their slacks.
    v=defaultdict(int)
    b=0
    for r,k in weights.items():
        row,rhs=rows[r]
        b+=k*rhs
        for i,c in row.items():v[i]+=c*k
    nonzero=[(i,x%D,i in flip) for i,x in v.items() if x%D]
    shift=b-sum(x*bounds[i][int(f)] for i,x,f in nonzero)
    h=shift%D
    if not h:return None
    def g(a):
        a%=D
        return min(a*(D-h),(D-a)*h)
    # sum g(k_r)*(b_r-A_r x)+sum g(c_j)*u_j >= h(D-h).
    w=defaultdict(int)
    rhs=-h*(D-h)
    for r,k in weights.items():
        a=g(k)
        if a:
            row,b=rows[r]
            rhs+=a*b
            for i,c in row.items():w[i]+=a*c
    for i,x,f in nonzero:
        a=-g(-x) if f else g(x)
        w[i]-=a
        rhs-=a*bounds[i][int(f)]
    div=reduce(gcd,w.values(),0)
    if div==0:return None
    return {i:c//div for i,c in w.items() if c},rhs//div

def upper(rows,bounds,dual,scale):
    """Exact weak-duality certificate. Use column boxes to absorb every residual."""
    residual=[0]*len(bounds)
    residual[0]=scale
    value=0
    for i,w in dual:
        if not 0<=i<len(rows) or type(w) is not int or w<0:
            raise ValueError("invalid multiplier")
        a,rhs=rows[i]
        value+=w*rhs
        for j,c in a.items():residual[j]-=w*c
    return value+sum(r*b[int(r>0)] for r,b in zip(residual,bounds))


SCALE=10**12


def verify_tree(m,proof):
    """No HiGHS or floating point needed to check cuts, branches, and LP bounds."""
    rows=list(m.constraints)
    for weights,D,flip in proof['cuts']:
        if D<=1 or type(D) is not int or any(type(w) is not int or not 0<=i<len(rows) for i,w in weights):
            raise ValueError("invalid rounding data")
        rows.append(mir(rows,m.bounds,dict(weights),D,set(flip)))
    bounds=m.bounds.copy()
    def walk(node):
        if len(node)==1:
            return upper(rows,bounds,node[0],SCALE)
        i,t,left,right=node
        lo,hi=bounds[i]
        if type(t) is not int or not lo<=t<hi:
            raise ValueError("invalid split")
        bounds[i]=(lo,t)
        a=walk(left)
        bounds[i]=(t+1,hi)
        b=walk(right)
        bounds[i]=(lo,hi)
        return max(a,b)
    return walk(proof["tree"])
