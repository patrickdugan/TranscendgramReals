"""Verify a universal rate-distortion lower bound by integer quadratic majorants."""
from fractions import Fraction as F

from omega_bounds import require
from omega_rate import log2_bounds
from tgr25_moments import design, UNIT, ceil, exp_box

H = 10**20
DEN = 4*UNIT**2*H


def positive(matrix, sets):
    """Restrict to cardinality equalities and certify PSD by rounded Schur steps."""
    n = len(matrix)
    pivots = set()
    for left,right,count in sets:
        pivot = right-1
        require(not pivots.intersection(range(left,right)), "overlapping pivots")
        pivots.add(pivot)
        # Last coordinate is the homogenizing sign.
        coeffs = [(i,-1) for i in range(left,pivot)]+[(n-1,2*count+left-right)]
        for i,k in coeffs:
            matrix[i] = [a+k*b for a,b in zip(matrix[i],matrix[pivot])]
        for row in matrix:
            for i,k in coeffs:
                row[i] += k*row[pivot]
    keep = [i for i in range(n) if i not in pivots]
    a = [[matrix[i][j] for j in keep] for i in keep]
    # Round every Schur entry down. A diagonal debit of the dimension
    # dominates the whole symmetric rounding error by diagonal dominance.
    for k in reversed(range(len(a))):
        col = a[k]
        d = col[k]
        require(d>0, "nonpositive pivot")
        for i in range(k):
            row = a[i]
            v = col[i]
            for j in range(i+1):
                row[j] -= (v*col[j]+d-1)//d
            row[i] -= k


def majorant(w,b,rows,sets,centers,diag):
    """Bound sum_t w_t exp(b_t + row_t h), h in {0,1} with quotas."""
    n = len(rows[0])+1
    require(len(diag)==n and len(centers)==len(rows)==len(w)==len(b), "certificate shape")
    gram = [[0]*n for _ in range(n)]
    constant = 0
    for weight,base,u,center in zip(w,b,rows,centers):
        high = base+sum(max(v,0) for v in u)
        for l,r,count in sets:
            v = sorted(u[l:r], reverse=True)
            high += sum(v[:count])-sum(max(z,0) for z in v)
        radius = max(F(1,10000), F(high-center,UNIT))
        t = F(center,UNIT)
        lo,hi = exp_box(t)
        slope = ceil(weight*hi*H)
        rem = ceil(weight*H*(exp_box(t+radius)[1]-lo*(1+radius))/radius**2)
        a = u+[2*(base-center)+sum(u)]
        # z = a dot sign / (2 UNIT). Round the linear term safely on either side.
        correction = ceil((slope-weight*lo*H)*sum(map(abs,a))/(2*UNIT))
        constant += slope+correction
        for i,x in enumerate(a):
            if not x:
                continue
            row = gram[i]
            v = rem*x
            for j in range(i+1):
                row[j] += v*a[j]
            gram[-1][i] += slope*UNIT*x
        gram[-1][-1] += slope*UNIT*a[-1]
    for i in range(n):
        for j in range(i):
            gram[j][i] = gram[i][j]
        gram[i][i] -= diag[i]*(DEN//UNIT)
    positive([[-x for x in row] for row in gram],sets)
    return F(constant,H)+F(sum(diag),UNIT)


def lower(m, proof):
    s = F(proof["s"])
    w = [F(x,UNIT) for x in proof["weights"]]
    require(0<s<1 and min(w)>0 and len(w)==len(m.support), "bad prices")
    z = {}
    for a in range(4):
        for k in (19 if a==1 else 18,47):
            row = design(m,a,k,s)
            key = str(a)+"-"+str(k)
            if a==2:
                require(row==design(m,0,k,s), "reference equivalence")
                z[key] = z["0-"+str(k)]
            else:
                centers,diag = proof["boxes"][key]
                z[key] = majorant(w,*row,centers,diag)
    dual = sum(p*log2_bounds(v/p)[0] for v,(p,d) in zip(w,m.support))
    return dual-log2_bounds(max(z.values()))[1],z
