"""Exact dynamic program for the remaining threshold branch. See THEORY.md."""
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from itertools import product

from omega_bounds import require
from tgr21_bounds import partition
from tgr22_lp import CAP, FLOOR

D = 61*403*1000
LIMIT = 445*D//1000
P = tuple(i*(D//61) for i in (15,5,26,15))


def score(x):
    return sum(i*j for i,j in zip(x[2:],P))-403000*x[0]-61000*x[1]


def options(data):
    rows,_,groups,rec,R=data
    _,iso=partition(groups)
    @lru_cache(None)
    def choices(typ,q):
        out=set()
        for d in product((2,3,4),repeat=len(typ)):
            W=sum(c for j,(c,b) in enumerate(typ) if d[j]==4)
            T=sum(c for j,(c,b) in enumerate(typ) if d[j]>=3)
            v=tuple(-max(0,max(b[a]+q[a]-d[j] for j,(c,b) in enumerate(typ))) for a in range(4))
            out.add((W,T,*v))
        return tuple(sorted(out))
    for k,blocks in iso.items():
        s=rows[blocks[0][0][0]].skill
        if s not in ('distill_bench','west_abstention_cal','lmcb_rule_switching','mrmb_superseded_scope','uncertainty_bench','west_custody'):continue
        n,_,_,l,h=rec[k]
        types=Counter(tuple(sorted((rows[i].cost,tuple(d[i] for d in R)) for i,_ in b)) for b in blocks)
        akeys=[tuple(b[a] for typ in types for c,b in typ) for a in range(4)]
        ids=[akeys.index(key) for key in akeys]
        m={}
        for p in product(range(-3 if h<n else 0,4 if l else 1),repeat=len(set(ids))):
            q=tuple(p[sorted(set(ids)).index(i)] for i in ids)
            if k=='c5d335bccbfe7fe2' and q[3]>=2:continue
            if k=='62fb93e8ce4a9127' and q[3]<1:continue
            base=(0,0,*(v*(h if v<0 else l) for v in q))
            m[q]=(base,[(num,choices(typ,q)) for typ,num in types.items()])
        yield s,k,m


def blocks_for(data):
    for skill,k,m in options(data):
        val={q:score(base)+sum(n*max(map(score,opts)) for n,opts in pool)
             for q,(base,pool) in m.items()}
        yield skill,k,val,m


def plus(x,y):
    return tuple(a+b for a,b in zip(x,y))

def dp(data):
    blocks=blocks_for(data)
    s=score
    limit=LIMIT
    def trim(U,b):
        out={}
        for x in U:
            if s(x)<b-limit:continue
            key=x[2:]
            if key not in out:out[key]=[x]
            elif not any(y[0]<=x[0] and y[1]<=x[1] for y in out[key]):
                out[key]=[y for y in out[key] if x[0]>y[0] or x[1]>y[1]]+[x]
        return {x for opts in out.values() for x in opts}
    def join(U,V,b):
        return trim((plus(x,y) for x in U for y in V),b)
    sets=[]
    for skill,k,val,m in blocks:
        best=max(val.values())
        out=set()
        for q,v in val.items():
            if v<best-limit:continue
            base,pool=m[q]
            b=s(base)+best-v
            U={base}
            for n,opts in pool:
                z=max(map(s,opts))
                L=trim(opts,z)
                if len(L)==1:
                    term=tuple(n*a for a in next(iter(L)))
                    b+=z*n
                    U={plus(x,term) for x in U}
                else:
                    for j in range(n):
                        b+=z
                        U=join(U,L,b)
            out.update(U)
        kept=trim(out,best)
        require(max(map(score,kept))==best,"class optimum lost")
        sets.append((skill,k,kept))
    for skill in sorted({sk for sk,k,v in sets}):
        U={(0,)*6}
        b=0
        for sk,k,V in sorted(sets,key=lambda x:len(x[2])):
            if sk!=skill:continue
            b+=max(map(s,V))
            U=join(U,V,b)
        sets.append(('done',skill,U))
    return [(k,V) for sk,k,V in sets if sk=='done']


def joint(V):
    s=score
    p=P
    V=dict(V)
    V['hs']=[(12012,24045,0,0,0,0),(12012,24024,-1,0,-1,0),(12012,24024,0,-1,0,-1)]
    V['west']=[(1340,2724,0,0,0,0),(1340,2691,0,-1,0,-1)]
    U={(0,)*6}
    b=0
    for sk in ('hs','west','mrmb_superseded_scope','west_custody','west_abstention_cal','lmcb_rule_switching','uncertainty_bench','distill_bench'):
        L=V[sk]
        best=max(map(s,L))
        f=FLOOR.get(sk,0)
        L=[(max(w,f),max(t,w+f,2*f),*v) for w,t,*v in L]
        out={}
        limit=LIMIT
        order=sorted(((best-s(y),y) for y in L))
        for x in U:
            left=limit+s(x)-b
            for loss,y in order:
                if loss>left:break
                z=plus(x,y)
                if z[0]>208675:continue
                if sk=='distill_bench' and sum(w*(v-min(z[2:])) for w,v in zip(p,z[2:]))>left-loss:continue
                key=z[2:]
                if key not in out:out[key]=[z]
                elif not any(a[0]<=z[0] and a[1]<=z[1] for a in out[key]):
                    out[key]=[a for a in out[key] if z[0]>a[0] or z[1]>a[1]]+[z]
        U={x for opts in out.values() for x in opts}
        b+=best
    return U,b


def residual(data,pools,prices):
    # Scores from these five skills include constant offsets summing to 2548.
    U,b=joint(dp(data))
    def value(x):
        g,w,t=x
        return D*g-403000*w-61000*t
    V={(0,0,0)}
    total=0
    for skill,L in pools.items():
        if skill=='tool_error_recovery':
            L=[x for x in L if x[1]>=10525]
        best=max(map(value,L))
        choices={x for x in L if value(x)>=best-LIMIT}
        total+=best
        V={plus(x,y) for x in V for y in choices if value(x)+value(y)>=total-LIMIT}
    # The agonist lower envelopes coincide for the first three comparisons.
    require(prices[0]==prices[1]==prices[2] and
            all(prices[3][k]>=v for k,v in prices[0].items()),"changed prices")
    def cost(a,j):
        return max(50000,max(rate*j+p for rate,p in prices[a].items()))
    best=max(D*j-403000*25000-61000*cost(0,j) for j in range(-50,1))
    bound=total+best+b+403000*CAP[0]+61000*2*CAP[0]-2548*D
    require(bound<3664*D+LIMIT,"unsafe pruning radius")
    pairs=set()
    for j in range(-50,1):
        item=(j,25000,cost(0,j))
        for x in V:
            if value(x)+value(item)>=total+best-LIMIT:
                pairs.add((*plus(x,item),cost(3,j)-cost(0,j)))
    survivors=[]
    for w,t,*v in U:
        required=3664+2548-min(v)
        for g,u,r,delta in pairs:
            if g>=required and w+u<=CAP[0] and t+r<=2*CAP[0]:
                # All four require the same score here. Linear 1 must
                # itself attain that score, so price its own agonist block.
                require(len(set(v))==1 and t+r+delta>2*CAP[0],"unclosed schedule")
                survivors.append(dict(eight=[w,t,*v],five=[g,u,r],
                                      linear1_extra=delta,shortfall=t+r+delta-2*CAP[0]))
    return dict(priced_bound=Fraction(bound,D),eight=len(U),five=len(pairs),
                exceptions=sorted(survivors,key=lambda x:x['five']))
