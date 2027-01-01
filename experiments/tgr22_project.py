"""Ledger-specific resource projections used by both proof stages."""
from collections import defaultdict
from omega_bounds import require
from tgr22_lp import model, strengthen, FLOOR, CAP
from itertools import product



def check_support(data):
    """Validate the small ledger-specific reductions before using the price tables."""
    rows,_,groups,rec,refs=data
    require(all(len({rows[i].skill for i,k in b})==1 for b in groups),"cross-skill root")
    by_class=defaultdict(set)
    for b in groups:
        for i,k in b:
            by_class[k].add(rows[i].skill)
    require(all(len(v)==1 for v in by_class.values()),"cross-skill class")
    for skill in ("hs2_pairwise_swap","west_evidence_cite"):
        ids=[i for i,r in enumerate(rows) if r.skill==skill]
        require(all(rec[rows[i].cls][3]==0 and rec[rows[i].cls][4]>=2
                    and refs[0][i]==refs[2][i] and refs[1][i]==refs[3][i]
                    for i in ids),"singleton attacks")
        union=sum(rows[i].cost for i in ids if max(d[i] for d in refs)>=3)
        if skill=="hs2_pairwise_swap":
            require(union==24045 and all(rows[i].cost==21 for i in ids),"swap cost")
            continue
        require(union==2724 and all((refs[0][i]==4)==(refs[1][i]==4) for i in ids),
                "inconsistent wave one")
        require({rows[i].cost for i in ids}=={33,56,57,58,60,61},"evidence costs")
        require(sum(rows[i].cost for i in ids if refs[0][i]==4)==1340 and
                [sum(rows[i].cost for i in ids if d[i]>=3) for d in refs[:2]]==[2691,2664],
                "evidence deadlines")
        for b in groups:
            if rows[b[0][0]].skill!=skill:continue
            early=[rows[i].cost for i,k in b if refs[0][i]==4]
            require(len(early)<=1 or early==[56,56],"paired cost")
            for d in refs[:2]:
                require(sum(rows[i].cost for i,k in b if d[i]>=3)<=120 and
                        (not early or all(d[i]!=3 for i,k in b)),"joint loss")
    # Convert the four shifted independent skill scores back to margins.
    for a,d in enumerate(refs):
        shift=0
        for skill in ("terminal_bash","terminal_tool_replay","tool_error_recovery","thematic_graphwalks"):
            ids=[i for i,r in enumerate(rows) if r.skill==skill]
            capped={rows[i].cls for i in ids if rec[rows[i].cls][4]<rec[rows[i].cls][0]}
            shift+=3*sum(rec[k][4] for k in capped)+sum(d[i]-1 for i in ids if rows[i].cls not in capped)
        require(shift==2548,"changed offset")


def collect(data):
    check_support(data)
    pools={}
    rows,replay,groups,rec,refs=data
    for skill in ('terminal_bash','terminal_tool_replay','tool_error_recovery'):
        ids=[i for i,r in enumerate(rows) if r.skill==skill]
        require(len(ids)==len({rows[i].root for i in ids}) and
                all(len({r[i] for r in refs})==1 and r0>=3 for i in ids for r0 in [refs[0][i]]),
                'not singletons or reference durations changed')
        keys=sorted({rows[i].cls for i in ids})
        active=[k for k in keys if rec[k][4]<rec[k][0]]
        require(all(rec[k][3]==0 for k in keys),'positive lower count')
        floor=FLOOR[skill]
        points=set()
        for prices in product((0,-1,-2),repeat=len(active)):
            q=dict(zip(active,prices))
            by=defaultdict(list)
            for i in ids:
                r=rows[i]
                by[refs[0][i]+q.get(r.cls,0)].append(r.cost)
            base=sum(rec[k][4]*p for k,p in q.items())-2*len(by[4])-len(by[3])
            high=sorted(by[4])
            total=0
            for u in range(len(high)+1):
                first=max(total,floor)
                both=total
                for extra,c in enumerate([0]+sorted(high[u:]+by[3])):
                    both+=c
                    points.add((base+2*u+extra,first,max(first+floor,both)))
                if u<len(high):total+=high[u]
        # Discard points dominated at the same score.
        best={}
        for gain,w,tot in sorted(points,key=lambda v:(v[0],v[1],v[2])):
            if tot<best.get(gain,10**10):
                best[gain]=tot
            else:
                points.discard((gain,w,tot))
        offset=-3*sum(rec[k][4] for k in active)-sum(refs[0][i]-1 for i in ids if rows[i].cls not in active)
        pools[skill]=[(v-offset,w,t) for v,w,t in points]
    from bisect import bisect_right
    from itertools import accumulate
    s='thematic_graphwalks'
    ids=[i for i,r in enumerate(rows) if r.skill==s]
    require(len({rows[i].root for i in ids})==len(ids) and all(rec[rows[i].cls][4]==rec[rows[i].cls][0] for i in ids),'theme structure')
    keys=sorted({rows[i].cls for i in ids if rec[rows[i].cls][3]})
    f=FLOOR[s]
    require(all(refs[0][i]==refs[2][i] and refs[1][i]==refs[3][i] for i in ids),"theme signature")
    pools[s]=[]
    for d in refs[:2]:
        points=set()
        offset=-sum(d[i]-1 for i in ids)
        for pv in product(range(3),repeat=len(keys)):
            q=dict(zip(keys,pv))
            high,mid=[],[]
            base=sum(rec[k][3]*q[k] for k in keys)
            for i in ids:
                r=rows[i]
                target=d[i]+q.get(r.cls,0)
                require(target>=2,'unexpected fourth wave')
                base-=target-2
                if target>=4:high.append(r.cost)
                elif target==3:mid.append(r.cost)
            high.sort()
            total=0
            for u in range(len(high)+1):
                first=max(total,f)
                costs=sorted(high[u:]+mid)
                cumulative=list(accumulate(costs,initial=total))
                # For prices b>=310, every remaining item costing <=220
                # can be added without decreasing the objective.
                for e in range(bisect_right(costs,220),len(costs)+1):
                    points.add((base+2*u+e,first,max(first+f,cumulative[e])))
                if u<len(high):total+=high[u]
        pools[s].extend((v-offset,w,t) for v,w,t in points)
    return pools


def agonist(data):
    limits=defaultdict(dict)
    rows,_,groups,rec,refs=data
    s='agonist_budget'
    blocks=[b for b in groups if rows[b[0][0]].skill==s]
    # Determine connected components of required classes.
    keys={k for b in blocks for i,k in b if rec[k][3]}
    cluster={k:{k} for k in keys}
    for b in blocks:
        forced=keys.intersection(k for i,k in b)
        if forced:
            joined=set.union(*(cluster[k] for k in forced))
            for k in joined:cluster[k]=joined
    parts=defaultdict(list)
    for b in blocks:
        forced=keys.intersection(k for i,k in b)
        parts[tuple(sorted(cluster[min(forced)])) if forced else ()].append(b)
    for a,d in enumerate(refs):
        for rate in (608,630,650):
            bound=0
            for comp,part in parts.items():
                prices=sorted({k for b in part for i,k in b if rec[k][4]<rec[k][0]})
                opts=[]
                for pv in product(range(4),repeat=len(prices)):
                    price=dict(zip(prices,pv))
                    for q in (range(5) if comp else (0,)):
                        total=rate*(sum(rec[k][4]*price[k] for k in prices)-q*max((rec[k][3] for k in comp),default=0))
                        for b in part:
                            least=max(0,q+max(d[i] for i,k in b)-4) if comp and set(comp)<={k for i,k in b} else 0
                            total+=min(rate*j+sum(rows[i].cost for i,k in b if d[i]-price.get(k,0)>2+j) for j in range(least,5))
                        opts.append(total)
                bound+=min(opts)
            limits[a][rate]=bound
    return limits

def project(data,pools,prices):
    rows,replay,groups,rec,refs=data
    skip=set(pools)|{'agonist_budget'}
    sub=[b for b in groups if rows[b[0][0]].skill not in skip]
    m=model((rows,replay,sub,rec,refs))
    # Replace the last six capacity rows and four margin rows.
    m.constraints=m.constraints[:-10]
    strengthen(m,data)
    f=sum(FLOOR[s] for s in skip)
    W=m.var(f,CAP[0],('cost',1))
    T=m.var(2*f,2*CAP[0],('cost',2))
    flag=m.var(0,1,('flag',0))
    m.le([(flag,25),(W,-1)],-f)
    m.le([(W,1),(T,-1)],-f)
    for t,j in enumerate((W,T)):
        m.le([(x[t],c) for ent in m.skills.values() for x,c,n in ent]+[(j,1)],CAP[0]*(t+1))
    common=m.var(-100000,100000,('common',0))
    for a in range(4):
        m.le([(0,1),(common,-1)]+[(i,-w) for i,w in m.scores[a]],m.offset[a]-2548)
    # A line at rate 608 already forces a decreasing priced objective
    # above j=0 for all beta here. Below -50 the floor alone dominates.
    require(all(pr[608]>50000 and max(pr[r]-50*r for r in pr)<=50000
                for pr in prices.values()),"agonist price range")
    for alpha in (50,55,57,58,59,61,62,65,80,120):
        for beta in (310,360,380,394,403,407,411,415,425,439,450,482,520,568):
            k='tool_error_recovery'
            v=sum(max(alpha*beta*g-beta*w-alpha*t for g,w,t in pool) for s,pool in pools.items() if s!=k)
            v+=max(alpha*(beta*j-max(50000,max(rate*j+p for rate,p in pr.items())))-beta*25000 for pr in prices.values() for j in range(-50,1))
            low,high=[max(alpha*beta*g-beta*w-alpha*t for g,w,t in pools[k] if (w>=10525)==side) for side in (False,True)]
            m.le([(common,alpha*beta),(W,-beta),(T,-alpha),(flag,low-high)],v+low)
    for s in ('distill_bench','uncertainty_bench','west_abstention_cal','west_evidence_cite','lmcb_rule_switching','west_custody','mrmb_superseded_scope'):
        for a,score in enumerate(m.scores):
            v=m.var(-500000,500000,('block',s,a))
            terms=[(i,w) for i,w in score if m.names[i][1]==s]+[(v,-1)]
            m.le(terms,0)
            m.le([(i,-w) for i,w in terms],0)
    skill='west_evidence_cite'
    W=[(x[0],-c) for x,c,n in m.skills[skill]]
    T=[(x[1],-c) for x,c,n in m.skills[skill]]
    y=m.var(0,1,('west',1))
    z=m.var(0,1,('west',2))
    m.le(W+[(y,-33),(z,-7)],-1340)
    m.le([(z,1),(y,-1)],0)
    for a in range(4):
        j=m.names.index(('block',skill,a))
        m.le([(j,1),(y,1),(z,1)],180)
        m.le(T+[(j,120),(y,120)],180*120-(2691 if a%2==0 else 2664))
    keys=defaultdict(list)
    for i,r in enumerate(data[0]):
        if not r.replay:keys[r.cls].append(i)
    for (a,k),(lo,y) in m.thresholds.items():
        for b in range(a):
            if all(data[4][a][i]==data[4][b][i] for i in keys[k]):
                for j,x in y.items():
                    other=m.thresholds[b,k][1][j]
                    m.le([(x,1),(other,-1)],0)
                    m.le([(other,1),(x,-1)],0)
                break
    return m
