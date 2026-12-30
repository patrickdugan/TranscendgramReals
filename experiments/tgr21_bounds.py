"""Count-distance sensitivity of a fixed pair and a ceiling for all feasible schedules."""
from collections import Counter, defaultdict
from itertools import chain

from omega_bounds import require
from tgr19_game import column, pack_hits


def joined(games, pooled):
    """Keep the two boxes separate or retain only their ledger-wide class totals."""
    groups = []
    counts = defaultdict(lambda:[0]*5)
    for f,(part,records,*_) in enumerate(games):
        def key(k):
            return k if pooled else (f,k)
        for b in part:
            groups.append([(i,key(k)) for i,k in b])
        for k,(n,m,_,lo,hi) in records.items():
            a = counts[key(k)]
            a[0] += n-m
            a[3] += lo
            a[4] += hi
    actual = Counter(k for b in groups for k in {k for i,k in b})
    require(actual=={k:v[0] for k,v in counts.items()},"wrong class sizes")
    return groups,dict(counts)


def partition(groups):
    shared = {k for b in groups if len({c for i,c in b})>1 for i,k in b}
    crossed, isolated = [],defaultdict(list)
    for b in groups:
        if b[0][1] in shared:
            crossed.append(b)
        else:
            isolated[b[0][1]].append(b)
    return crossed,isolated


def deviation(groups,records,hits):
    counts = Counter(k for b in groups for k in {k for i,k in b if i in hits})
    return sum(max(0,l-counts[k],counts[k]-h) for k,(_,_,_,l,h) in records.items())


def profile(groups,records,d,ref):
    """Return worst margin, a realizing set, and sorted profitable unit count relaxations."""
    crossed,isolated = partition(groups)
    hits = set()
    value = 0
    changes = []
    for block in crossed:
        def option(mask):
            on = [(i,k) for j,(i,k) in enumerate(block) if mask>>j&1]
            delta = max((d[i] for i,k in on),default=0)-max((ref[i] for i,k in on),default=0)
            demand = len({k for i,k in on if records[k][3]})
            return delta,-demand,len(on),[i for i,k in on]
        delta,_,_,items = min(option(mask) for mask in range(1<<len(block)))
        value += delta
        hits.update(items)
    for k,blocks in isolated.items():
        costs = sorted(min((d[i]-ref[i],i) for i,c in b) for b in blocks)
        lo,hi = records[k][3:]
        negative = sum(x<0 for x,i in costs)
        take = min(hi,max(lo,negative))
        hits.update(i for x,i in costs[:take])
        value += sum(x for x,i in costs[:take])
        # Ties retain a valid prefix of each class's additions or removals.
        if negative>hi:
            changes.extend((-x,i) for x,i in costs[hi:negative])
        elif negative<lo:
            changes.extend((x,i) for x,i in reversed(costs[:lo]) if x>0)
    require(deviation(groups,records,hits)==0,"mixed-root relaxation not attained")
    changes.sort(key=lambda p:-p[0])
    return value,hits,changes


def at_budget(curve,budget):
    value,hits,changes = curve
    require(budget>=0,"negative count budget")
    hits = hits.copy()
    for loss,i in changes[:budget]:
        value -= loss
        hits.symmetric_difference_update([i])
    return value,hits


def certify(groups,records,d,refs,name,curve,budget):
    value,hits = at_budget(curve,budget)
    free = {k:(n,m,x,0,n-m) for k,(n,m,x,l,h) in records.items()}
    dist = deviation(groups,records,hits)
    pay = column({**refs,"plan":d},groups,free,hits,name)
    require(dist==min(budget,len(curve[2])) and pay["plan"]==value,"bad attack")
    return dict(value=value,distance=dist,hits=pack_hits(hits,len(d)))


def breakpoint(curve):
    value,_,changes = curve
    if value<=0:
        return 0
    for j,(loss,i) in enumerate(changes,1):
        value -= loss
        if value<=0:
            return j
    return None


def first_capacity(costs,floors,cap):
    """Exact cheapest-root relaxation. A skill's unused floor may be filled fractionally."""
    room = cap-sum(floors.values())
    require(room>=0,"floor overload")
    def increments(skill):
        total = 0
        floor = floors[skill]
        for cost in sorted(costs.get(skill,())):
            yield max(total+cost,floor)-max(total,floor)
            total += cost
    count = 0
    for x in sorted(chain.from_iterable(increments(s) for s in floors)):
        if x>room:
            break
        room -= x
        count += 1
    return count


def ceiling(rows,groups,records,refs,name,floors,cap):
    """One feasible label attack, with first-wave packing loss, against any lottery."""
    crossed,isolated = partition(groups)
    ref = refs[name]
    hits = {i for b in crossed if any(records[k][3] for j,k in b)
            and any(ref[j]==4 for j,k in b) for i,c in b}
    for k,blocks in isolated.items():
        items = sorted((max((ref[i],rows[i].cost,i) for i,c in b) for b in blocks),reverse=True)
        lo,hi = records[k][3:]
        take = min(hi,max(lo,sum(t==4 for t,c,i in items)))
        hits.update(i for t,c,i in items[:take])
    slack = column({**refs,"ideal":[4]*len(rows)},groups,records,hits,name)["ideal"]
    costs = defaultdict(list)
    for block in groups:
        on = [rows[i] for i,k in block if i in hits]
        if on:
            require(len({r.skill for r in on})==1 and on[0].skill in floors,"mixed skill")
            costs[on[0].skill].append(min(r.cost for r in on))
    count = sum(map(len,costs.values()))
    reachable = first_capacity(costs,floors,cap)
    return dict(ideal=slack,positive=count,reachable=reachable,upper=slack-count+reachable,
                hits=pack_hits(hits,len(rows)))
