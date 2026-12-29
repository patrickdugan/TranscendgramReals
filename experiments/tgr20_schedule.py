"""Direct task-wave assignment with exact token closure and fixed replay."""
from collections import Counter
from fractions import Fraction

from omega_bounds import require
from tgr13_controller import CAP, FLOOR, exact_tail
from tgr13_ingest import digest


def assign(rows, targets, refs, replay):
    """Try a deadline certificate. Fail explicitly if the constructive packing stalls."""
    require(all(r.credit is None for r in rows), "unmasked schedule input")
    tasks = [i for i,r in enumerate(rows) if not r.replay]
    floors = {rows[i].skill:FLOOR[rows[i].skill] for i in tasks}
    max_cost = {s:max(rows[i].cost for i in tasks if rows[i].skill==s) for s in floors}
    order = [digest(("TGR13/order/"+r.uid).encode()) for r in rows]
    early = [max(d[i] for d in refs) for i in range(len(rows))]
    seen, waves = set(), []
    for t in range(4):
        excluded = set(waves[-1]) if t%2 else set()
        avail = [i for i in tasks if i not in excluded]
        def rank(i):
            r = rows[i]
            # A repeated task consumes tokens but cannot improve first exposure.
            if i in seen:
                return (True, Fraction(r.prompt,r.cost), r.cost, order[i])
            return (False, -early[i], r.cost, order[i])
        avail.sort(key=rank)
        chosen = {i for i in avail if i not in seen and (targets[i]>=4-t or t==3)}
        free, used = Counter(), Counter()
        for i in avail:
            r = rows[i]
            free[r.skill] += r.cost
            if i in chosen:
                used[r.skill] += r.cost
        for i in avail:
            r = rows[i]
            if i not in chosen and used[r.skill] < floors[r.skill]:
                chosen.add(i)
                used[r.skill] += r.cost
        room = {s:free[s]-used[s]-(v+max_cost[s] if t%2==0 else 0) for s,v in floors.items()}
        left = CAP[0]-sum(used.values())
        require(left>=0 and min(room.values())>=0 and all(used[s]>=v for s,v in floors.items()),
                f"wave {t+1} reserve {min(room.values())}, remaining {left}, {used}")
        if t==1:
            for s in floors:
                room[s]=max(0,room[s]-floors[s])
        pool = []
        for i in avail:
            r = rows[i]
            if i not in chosen and room[r.skill] >= r.cost:
                pool.append(i)
                room[r.skill] -= r.cost
        for size in (2000,8000,50000):
            prefix = []
            rem = left
            for i in pool:
                if rem-rows[i].cost < size:
                    break
                prefix.append(i)
                rem -= rows[i].cost
            try:
                tail = exact_tail(rows,pool[len(prefix):],rem)
            except ValueError:
                continue
            chosen.update(prefix+tail)
            break
        else:
            raise ValueError("exact closure failed")
        seen.update(chosen)
        waves.append(sorted(chosen.union(replay[t]),key=order.__getitem__))
    first = {}
    for t,wave in enumerate(waves):
        for i in wave:
            first.setdefault(i,4-t)
    require(all(first.get(i,0) >= max(1,targets[i]) for i in tasks), "missed deadline")
    return waves
