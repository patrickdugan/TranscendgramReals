"""Upper certificates for all schedules, attainable deadlines and exact fixed-policy checks."""
from collections import Counter, defaultdict

from omega_bounds import require
from tgr19_game import REFS, Oracle, best_component, column, pack_hits


def ideal(groups, records, refs):
    """Derive sufficient durations and test whether mixed classes can attain zero slack."""
    by = defaultdict(list)
    mixed = set()
    for block in groups:
        keys = {k for i,k in block}
        if len(keys)>1:
            mixed.update(keys)
        for k in keys:
            by[k].append([i for i,c in block if c==k])
    n = len(refs[REFS[0]])
    target = [0]*n
    caps = {}
    for name,d in refs.items():
        # A positive on a reference wave-one item cancels ideal slack on that root.
        hits = {i for block in groups if block[0][1] in mixed
                and any(records[k][3] for j,k in block) and any(d[j]==4 for j,k in block)
                for i,c in block}
        value = 0
        thresholds = Counter()
        for k,blocks in by.items():
            lo = records[k][3]
            q = 0
            if lo and k not in mixed:
                order = sorted(min((4-d[i],i) for i in b) for b in blocks)
                q = order[lo-1][0]
                for gap,i in order[:lo]:
                    value += gap
                    hits.add(i)
            thresholds[q] += 1
            for b in blocks:
                for i in b:
                    target[i] = max(target[i],min(4,d[i]+q))
        # Validates every lower and upper count, including shared classes.
        pay = column({**refs,"ideal":[4]*n},groups,records,hits,name)
        require(pay["ideal"] == value, "ideal witness mismatch")
        caps[name] = dict(value=value, hits=pack_hits(hits,n),
                          thresholds=[thresholds[i] for i in range(4)])
    return target, caps


def capped_path(keys, bounds, menus):
    """Saturate at the lower limit only when the upper limit cannot bind."""
    if len(keys) == 1:
        return best_component(keys,bounds,menus)
    sizes = [sum(any(mask & (1<<j) for mask in menu) for menu in menus)
             for j in range(len(keys))]
    lo = tuple(bounds[k][0] for k in keys)
    hi = tuple(bounds[k][1] for k in keys)
    free = tuple(h == n for h,n in zip(hi,sizes))
    dp = {(0,)*len(keys):(0,())}
    for menu in menus:
        nxt = {}
        for mask,(cost,_,items) in menu.items():
            delta = tuple((mask>>j)&1 for j in range(len(keys)))
            for state,(v,path) in dp.items():
                dest = tuple(min(x+y,l) if f else x+y
                             for x,y,l,f in zip(state,delta,lo,free))
                if any(x>h for x,h in zip(dest,hi)):
                    continue
                pair = (cost+v,path+(items,))
                if dest not in nxt or pair < nxt[dest]:
                    nxt[dest] = pair
        dp = nxt
    return min(v for state,v in dp.items() if all(x>=l for x,l in zip(state,lo)))[1]


def exact(groups, records, refs, candidate):
    """Separate both comparators. Recheck minimizing labels on the original roots."""
    actions = {**refs, "candidate":candidate}
    oracle = Oracle(actions,groups,records)
    result = {}
    for ref in REFS:
        i,j = oracle.indices["candidate"],oracle.indices[ref]
        hits = set()
        total = 0
        for keys,blocks in oracle.blocks.items():
            menus = []
            for choices in blocks:
                menu = {}
                for mask,v,items,_ in choices:
                    option = v[i]-v[j],0,items
                    if mask not in menu or option < menu[mask]:
                        menu[mask] = option
                menus.append(menu)
            path = (capped_path(keys,oracle.limits,menus) if keys
                    else [menu[0][2] for menu in menus])
            for items in path:
                hits.update(items)
                total += max((candidate[t] for t in items),default=0)-max(
                    (refs[ref][t] for t in items),default=0)
        counts = Counter(k for b in oracle.active for k in {c for t,c in b if t in hits})
        for k,(_,_,_,lo,hi) in records.items():
            hits.update(oracle.idle[k][:max(0,lo-counts[k])])
        pay = column(actions,groups,records,hits,ref)
        require(pay["candidate"] == total, "bad minimizing path")
        result[ref] = dict(value=total,hits=pack_hits(hits,len(candidate)))
    return result


def unrestricted(groups, d, ref):
    """Minimum over arbitrary item labels on these roots."""
    return sum(min([0]+[d[i]-ref[i] for i,k in block]) for block in groups)
