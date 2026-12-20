"""Primal and dual exact box robustness proofs on archived learned cycles."""
from fractions import Fraction as F
from math import prod
from itertools import product


def check(ok, msg='invalid witness'):
    if not ok:
        raise ValueError(msg)


def dot(a,b):
    check(len(a)==len(b))
    return sum(x*y for x,y in zip(a,b))


def cycle_lengths(p):
    check(sorted(p)==list(range(len(p))) and len(p)>0,'permutation required')
    hit = set()
    out = []
    for i in range(len(p)):
        if i not in hit:
            k = 0
            while i not in hit:
                hit.add(i)
                k += 1
                i = p[i]
            out.append(k)
    return sorted(out)


def spectrum(p):
    """Recover cycle counts by divisor inversion of fixed point traces."""
    lengths = cycle_lengths(p)
    n = len(p)
    cur = list(range(n))
    counts, traces = {}, []
    for t in range(1,n+1):
        cur = [p[j] for j in cur]
        tr = sum(i==j for i,j in enumerate(cur))
        traces.append(tr)
        u = tr-sum(d*c for d,c in counts.items() if t%d==0)
        check(u >= 0 and u%t==0)
        counts[t] = u//t
    check([d for d,c in counts.items() for _ in range(c)]==lengths)
    # det(I-zP) around z=1, writing z=1-w, by exact multiplication.
    from math import comb
    poly = [1]
    for d in lengths:
        term = [0]+[(-1)**(j+1)*comb(d,j) for j in range(1,d+1)]
        nxt = [0]*(len(poly)+d)
        for i,a in enumerate(poly):
            for j,b in enumerate(term):
                nxt[i+j] += a*b
        poly = nxt
    v = next(j for j,c in enumerate(poly) if c)
    check((v,poly[v])==(len(lengths),prod(lengths)))
    # Fejer trace includes t=0, conjugate terms paired. Exact alias correction.
    for T in (1,2,n,2*n+1):
        s = F(n,T)+sum(F(2*(T-j),T*T)*sum(d for d in lengths if j%d==0)
                       for j in range(1,T))
        check(s == v+sum(F((T%d)*(d-T%d),T*T) for d in lengths))
    return dict(order=v,leading=poly[v],cycles=lengths,traces=traces)


def system(model):
    """A x <= b in x=(e_0,...,e_{n-1},delta)."""
    n,p,w = model['L'],model['proposed'],model['weights']
    cycle_lengths(p)
    check(len(w)==len(p)==n and all(len(r)==n for r in w))
    check(all(type(v) is int for row in w for v in row))
    rows, rhs = [], []
    for j,t in enumerate(p):
        for i,weight in enumerate(w):
            # For an off coordinate maximize output; for the target maximize 1-output.
            target = i==t
            u = [F(k,1024)*(-1 if target else 1) for k in weight]
            intercept = u[j]+(F(3,2)+F(1,64) if target else -F(1,2))
            slope = max(0,-u[j])+sum(max(0,v) for k,v in enumerate(u) if k!=j)
            row = [F(0)]*n+[F(1)]
            row[j] += slope
            row[t] -= 1
            rows.append(row)
            rhs.append(-intercept)
    for j in range(n):
        for sign,b in ((1,F(1,4)),(-1,-F(1,8))):
            row = [F(0)]*(n+1)
            row[j] = F(sign)
            rows.append(row)
            rhs.append(b)
    return rows, rhs


def verify(model, proof):
    A,b = system(model)
    n = model['L']
    x = list(map(F,proof['x']))
    check(len(x)==n+1 and x[-1]>=0)
    y = [F(0)]*len(A)
    for j,z in proof['dual']:
        check(type(j) is int and 0<=j<len(A) and y[j]==0 and F(z)>0)
        y[j]=F(z)
    check(all(dot(row,x)<=u for row,u in zip(A,b)), 'primal')
    check([dot(col,y) for col in zip(*A)]==[0]*n+[1], 'dual')
    check(dot(b,y)==x[-1], 'gap')
    return x[-1]


def propose(model):
    """Floating optimization identifies a basis. Reconstruct it over Q."""
    import numpy as np
    import sympy as sp
    from scipy.optimize import linprog
    A,b = system(model)
    n = model['L']
    c = [0]*n+[1]
    res = linprog(-np.array(c),np.array(A,float),np.array(b,float),
                  bounds=(None,None),method='highs')
    check(res.success)
    active = sorted(range(len(A)),key=lambda i:res.ineqlin.marginals[i])
    ids = []
    for j in active:
        if res.ineqlin.residual[j]>1e-8:
            continue
        if sp.Matrix([A[i] for i in ids+[j]]).rank()>len(ids):
            ids.append(j)
        if len(ids)==n+1:
            break
    inv = sp.Matrix([A[i] for i in ids]).inv()
    x = inv*sp.Matrix([b[i] for i in ids])
    y = inv.T*sp.Matrix(c)
    proof = dict(x=list(map(str,x)),dual=[[i,str(v)] for i,v in zip(ids,y) if v])
    exact = verify(model,proof)
    fixed = min(u-dot(row[:-1],[F(1,8)]*n) for row,u in zip(A,b) if row[-1])
    check(exact>=fixed>=0)
    return dict(seed=model['seed'],fixed=str(fixed),gain=str(exact-fixed),
                proof=proof,spectrum=spectrum(model['proposed']))


def vertex_audit(model, proof):
    """Independent endpoint enumeration of all state coordinates for small models."""
    n = model['L']
    x = list(map(F,proof['x']))
    check(n<=7)
    count = 0
    for j,t in enumerate(model['proposed']):
        for mask in product((0,1),repeat=n):
            s = [1-x[j]*bit if i==j else x[j]*bit for i,bit in enumerate(mask)]
            for i,row in enumerate(model['weights']):
                z = dot(row,s)/1024-F(1,2)
                if i==t:
                    check(z-F(1,64)-x[-1] >= 1-x[t])
                else:
                    check(z+x[-1] <= x[t])
                count += 1
    return count
