"""Sparse bounded packing relaxation for the pooled four-reference problem."""
from collections import defaultdict, Counter
from math import gcd
from functools import reduce
from tgr20 import references,CAP,FLOOR
from tgr21_bounds import joined,partition
from omega_bounds import require


def instance():
    rows,replay,games=references()
    groups,rec=joined(games,True)
    refs=[d for game in games for d in game[2].values()]
    return rows,replay,groups,rec,refs


class Linear:
    def __init__(self):
        self.bounds=[]
        self.constraints=[]
        self.names=[]
    def var(self,lo=0,hi=1,name=None):
        self.names.append(name)
        self.bounds.append((lo,hi))
        return len(self.bounds)-1
    def le(self,terms,rhs):
        a=defaultdict(int)
        for i,w in terms:
            a[i]+=w
        self.constraints.append((dict(a),rhs))
    def solve(self,integers=(),options={}):
        import numpy as np
        import highspy as hp
        h=hp.Highs()
        h.setOptionValue('output_flag',False)
        h.setOptionValue('threads',2)
        for k,v in options.items(): h.setOptionValue(k,v)
        h.addVars(len(self.bounds),*map(np.array,zip(*self.bounds)))
        h.changeColCost(0,1.)
        h.setMaximize()
        if integers:
            h.changeColsIntegrality(len(integers),np.array(integers,dtype=np.int32),np.ones(len(integers),dtype=np.uint8))
        nnz=0
        start=[]; index=[]; coeff=[]; rhs=[]
        for a,v in self.constraints:
            start.append(nnz)
            nnz+=len(a)
            index.extend(a)
            coeff.extend(a.values())
            rhs.append(v)
        h.addRows(len(rhs),np.full(len(rhs),-hp.kHighsInf),np.array(rhs),nnz,np.array(start),np.array(index),np.array(coeff))
        h.run()
        return h


def model(data,mode='deterministic'):
    rows,replay,groups,rec,refs=data
    M=Linear()
    val=M.var(-50000,50000,'margin')
    cross,iso=partition(groups)
    mixed={k for b in cross for i,k in b}
    # Shared classes with positive lower counts. Pack their co-occurrence components.
    required={k for k in mixed if rec[k][3]}
    comp={k:{k} for k in required}
    for block in cross:
        keys=required.intersection(k for i,k in block)
        if keys:
            joined_keys=set.union(*(comp[k] for k in keys))
            for k in joined_keys:comp[k]=joined_keys
    use=Counter()
    for block in cross:
        keys=required.intersection(k for i,k in block)
        if keys:
            require(all(rec[k][4]==rec[k][0] for i,k in block),"upper cap on forced component")
            if keys==comp[min(keys)]:
                use[min(keys)]+=1
    require(all(use[min(c)]>=rec[k][3] for k,c in comp.items()),"insufficient padding")
    # Group equal roots, with members in canonical order.
    def key(i):
        return rows[i].cls,rows[i].cost,tuple(d[i] for d in refs)
    types=defaultdict(list)
    for b in groups:
        ids=tuple(sorted((i for i,k in b),key=key))
        types[tuple(map(key,ids))].append(ids)
    skills=defaultdict(list)
    thresholds={}
    pairs={}
    scores=[[] for d in refs]
    offset=[0]*len(refs)
    cap=[[] for j in range(3)]
    X={}
    for typ,blocks in types.items():
        n=len(blocks)
        skill=rows[blocks[0][0]].skill
        xs=[]
        for j,(k,cost,bs) in enumerate(typ):
            x=[M.var(0,n,('item',skill,n)) for t in range(3)]
            for a,b in zip(x,x[1:]): M.le([(a,1),(b,-1)],0)
            xs.append(x)
            skills[skill].append((x,cost,n))
        X[typ]=xs
        forced=required.intersection(k for k,c,bs in typ)
        for a in range(4):
            idx=tuple(t[2][a] for t in typ)
            # dual against singleton labeling. With one class per root,
            # thresholds are order statistics and the sum of hinges is exact.
            k=typ[0][0]
            size,_,_,lo,hi=rec[k]
            if k in mixed:
                z=M.var(0,6*n,('penalty',skill))
                for x,(cname,cost,bs),b in zip(xs,typ,idx):
                    if b<=1:continue
                    terms=[(z,-1)]+[(v,-1) for v in (x if mode=='lottery' else x[4-b:])]
                    N,_,_,L,H=rec[cname]
                    if H<N:
                        if (a,cname) not in pairs:
                            pairs[a,cname]=M.var(0,3,('price',skill))
                            scores[a].append((pairs[a,cname],-H))
                        terms.append((pairs[a,cname],-n))
                    M.le(terms,-(b-1)*n)
                if forced and forced==comp[min(forced)]:
                    top=max(idx)
                    require(top>=3,"bad forced block")
                    root=min(forced)
                    if (a,root) not in pairs:
                        pairs[a,root]=M.var(0,4,('padding',skill))
                        scores[a].append((pairs[a,root],max(rec[c][3] for c in forced)))
                    extra=[(pairs[a,root],n),(z,-1)]
                    M.le(extra,(4-top)*n)
                    if top==3:M.le(extra+[(x[0],-1) for x in xs],0)
                scores[a].append((z,-1))
                continue
            if mode=='lottery':
                if (a,k) not in thresholds:
                    pos=M.var(0,3 if lo else 0,('plus',skill))
                    neg=M.var(0,3 if hi<size else 0,('minus',skill))
                    thresholds[a,k]=pos,neg
                    scores[a].extend([(pos,lo),(neg,-hi)])
                pos,neg=thresholds[a,k]
                z=M.var(0,6*n,('penalty',skill))
                scores[a].append((z,-1))
                for x,b in zip(xs,idx):
                    M.le([(z,-1),(pos,n),(neg,-n)]+[(v,-1) for v in x],-(b-1)*n)
                continue
            if (a,k) not in thresholds:
                lower=-3 if hi<size else 0
                upper=3 if lo else 0
                y={t:M.var(name=('threshold',skill,a,k,t)) for t in range(lower+1,upper+1)}
                for t in list(y)[1:]:M.le([(y[t],1),(y[t-1],-1)],0)
                scores[a].extend((v,lo if t>0 else hi) for t,v in y.items())
                offset[a]+=lower*hi
                thresholds[a,k]=lower,y
            lower,y=thresholds[a,k]
            for t in range(-2,max(y,default=lower)+1):
                use=[(x,b+t) for x,b in zip(xs,idx) if b+t>=2]
                if not use: continue
                if any(h>4 for x,h in use):
                    if t in y:scores[a].append((y[t],-n))
                    else:offset[a]-=n
                    continue
                if t not in y and len(use)==1:
                    x,h=use[0]
                    scores[a].append((x[4-h],1))
                    offset[a]-=n
                    continue
                z=M.var(0,n,('penalty',skill))
                scores[a].append((z,-1))
                for x,h in use:
                    M.le([(z,-1),(x[4-h],-1)]+([(y[t],n)] if t in y else []),0 if t in y else -n)
    for s,entries in skills.items():
        unit=reduce(gcd,(c for x,c,n in entries))
        floor=(FLOOR[s]+unit-1)//unit*unit
        total=sum(c*n for x,c,n in entries)
        e=[[ (x[t],c) for x,c,n in entries] for t in range(3)]
        w1=e[0]
        w2=e[1]+[(i,-v) for i,v in e[0]]
        for t,w in enumerate((w1,w2)):
            cap[t].extend(w)
            M.le([(i,-v) for i,v in w],-floor)
        z=M.var(floor,total-floor,('wave3',s))
        M.le(e[2]+[(i,-v) for i,v in e[1]]+[(z,-1)],0)
        M.le([(i,-v) for i,v in e[2]]+[(z,1)],0)
        cap[2].append((z,1))
    for w in cap:
        for sign in (1,-1):M.le([(i,v*sign) for i,v in w],CAP[0]*sign)
    for a in range(4):
        M.le([(val,1)]+[(i,-v) for i,v in scores[a]],offset[a])
    M.types=types
    M.X=X
    M.scores=scores
    M.offset=offset
    M.skills=skills
    M.thresholds=thresholds
    M.pairs=pairs
    return M


def strengthen(M,data):
    rows,_,groups,rec,refs=data
    for typ,xs in M.X.items():
        if M.names[xs[0][0]][1] not in ('agonist_budget','hs2_pairwise_swap'):continue
        n=len(M.types[typ])
        pos=xs[-1][-1]+1
        for a in range(4):
            while M.names[pos][0]!='penalty':pos+=1
            z=pos
            pos+=1
            if len(xs)<2:continue
            extra=[]
            for t in range(3):
                terms=[x[4-b[a]+t] for (k,c,b),x in zip(typ,xs) if rec[k][0]==rec[k][4] and b[a]-t>1]
                if not terms:continue
                e=M.var(0,n,('layer',))
                extra.append(e)
                for i in terms:M.le([(e,-1),(i,-1)],-n)
            if extra:M.le([(z,-1)]+[(i,1) for i in extra],0)
