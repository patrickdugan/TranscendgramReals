"""Certify the information floor using count curvature and signed triples."""
from fractions import Fraction as F
from itertools import product

from omega_bounds import require
from omega_rate import log2_bounds
from tgr25_bound import positive, H, DEN
from tgr25_moments import design, UNIT, ceil, exp_box
from tgr26_triples import mixed, selectors


def subtract(gram,vector,price):
    for i,x in vector:
        for j,y in vector:
            gram[i][j] -= price*x*y


def cut(gram,indices,price):
    require(price<=0 and len(indices)==len(set(map(abs,indices)))==3
            and all(1<=abs(i)<=len(gram) for i in indices), "signed triple")
    subtract(gram,[(abs(i)-1,1 if i>0 else -1) for i in indices],price*(DEN//UNIT))


def majorant(w,b,rows,sets,centers,diag,cuts,moments,groups,branch):
    """Quadratic upper envelope, certified on the quota subspace."""
    n = len(rows[0])+1
    require(len(diag)==n+len(cuts)+len(branch) and len(centers)==len(rows)==len(w)==len(b), "certificate shape")
    gram = [[0]*n for _ in range(n)]
    constant = 0
    discounts = [0]*6
    for weight,base,u,center,(delta,top,rates) in zip(w,b,rows,centers,moments):
        base += delta
        high = base+sum(max(v,0) for v in u)
        for l,r,count in sets:
            v = sorted(u[l:r], reverse=True)
            high += sum(v[:count])-sum(max(z,0) for z in v)
        radius = max(F(1,10000), F(high-center,UNIT))
        t = F(center,UNIT)
        lo,hi = exp_box(t)
        curvature = (exp_box(radius)[0]-1-radius)/radius**2-F(1,2)
        require(curvature>0, "curvature")
        cap = F(top,UNIT)
        mu = weight*lo*max(0,1-cap/2-cap/(4*curvature))
        for j,rate in enumerate(rates):
            discounts[j] += (mu*F(rate,UNIT)*DEN)//1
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
    for (size,indices),price in zip(groups,discounts):
        vector = [(i,1) for i in indices]+[(n-1,len(indices)-size)]
        subtract(gram,vector,price)
        gram[-1][-1] += price*(size%2)
    for sign,(size,indices),price in zip(branch,groups[1:3],diag[n:]):
        require(price>=0 and size==9, "count branch")
        vector = [(i,1) for i in indices]+[(n-1,len(indices)-size-5*sign)]
        # |2k - 9 - 5 sign| <= 4 on this half of the counts.
        subtract(gram,vector,price*(DEN//(16*UNIT)))
    for ids,price in zip(cuts,diag[n+len(branch):]):
        cut(gram,ids,price)
    positive([[-x for x in row] for row in gram],sets)
    return F(constant,H)+F(sum(diag),UNIT)


def lower(m, proof):
    s = F(proof["s"])
    w = [F(x,UNIT) for x in proof["weights"]]
    require(0<s<1 and min(w)>0 and len(w)==len(m.support), "bad prices")
    moments = mixed(m,s,proof["cycles"])
    z = {}
    for a in range(4):
        for k in (19 if a==1 else 18,47):
            row = design(m,a,k,s)
            groups = selectors(m,a,len(row[1][0]))
            key = str(a)+"-"+str(k)
            if a==2:
                require(row==design(m,0,k,s) and groups==selectors(m,0,len(row[1][0])), "reference equivalence")
                z[key] = z["0-"+str(k)]
            else:
                cells = proof["boxes"][key]
                branches = [()] if len(cells)==1 else list(product((-1,1),repeat=2))
                require(len(cells)==len(branches), "incomplete partition")
                z[key] = max(majorant(w,*row,*cell,moments,groups,branch)
                             for cell,branch in zip(cells,branches))
    dual = sum(p*log2_bounds(v/p)[0] for v,(p,d) in zip(w,m.support))
    return dual-log2_bounds(max(z.values()))[1],z
