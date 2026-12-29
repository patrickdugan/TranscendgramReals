"""Exact single-draw maximin against one count-constrained label completion."""
from collections import Counter, defaultdict
from fractions import Fraction as F
from math import lcm

from omega_bounds import require
from tgr15_game import matrix_game

REFS = ("zzzz", "llll")


def pack_hits(hits, size):
    data = bytearray((size+7)//8)
    for i in hits:
        data[i//8] |= 1 << (i%8)
    return data.hex()


def unpack_hits(text, size):
    raw = bytes.fromhex(text)
    hits = {i for i in range(size) if raw[i//8] & (1 << (i%8))}
    require(pack_hits(hits, size) == text, "noncanonical hit set")
    return hits


def column(actions, groups, records, hits, ref):
    """Independent verification on all roots, including those omitted from separation."""
    require(ref in REFS, "wrong comparator")
    counts = Counter()
    reached = set()
    scores = dict.fromkeys(actions, 0)
    for block in groups:
        on = [(i,k) for i,k in block if i in hits]
        if on:
            counts.update({k for i,k in on})
            reached.update(i for i,k in on)
            for name, d in actions.items():
                scores[name] += max(d[i] for i,k in on)
    require(reached == hits and all(l <= counts[k] <= h for k,(_,_,_,l,h) in records.items()),
            "infeasible shared labels")
    return {k:v-scores[ref] for k,v in scores.items()}


def best_component(names, limits, menus):
    """Min-cost path with a label witness. Second key only breaks ties."""
    if len(names) == 1:
        low, high = limits[names[0]]
        changes = sorted((m[1][0]-m[0][0], m[1][1]-m[0][1], j)
                         for j,m in enumerate(menus))
        take = min(high, max(low, sum((a,b) < (0,0) for a,b,j in changes)))
        used = {j for a,b,j in changes[:take]}
        return [m[int(j in used)][2] for j,m in enumerate(menus)]
    bounds = [limits[k] for k in names]
    dp = {(0,)*len(names):(0, 0, ())}
    for menu in menus:
        nxt = {}
        for mask,(cost,secondary,hits) in menu.items():
            step = [(mask >> i)&1 for i in range(len(names))]
            for state,(v,w,path) in dp.items():
                dest = tuple(x+y for x,y in zip(state,step))
                if any(x > h for x,(_,h) in zip(dest,bounds)):
                    continue
                val = (v+cost,w+secondary,path+(hits,))
                if dest not in nxt or val < nxt[dest]:
                    nxt[dest] = val
        dp = nxt
    return min(val for state,val in dp.items() if all(
        x >= l for x,(l,h) in zip(state,bounds)))[2]


class Oracle:
    """Precompute every distinct local choice on roots that can affect a margin."""
    def __init__(self, actions, groups, records):
        self.names = sorted(actions)
        self.size = len(next(iter(actions.values())))
        self.groups, self.records, self.actions = groups, records, actions
        self.ref = {r:self.names.index(r) for r in REFS}
        self.indices = {k:j for j,k in enumerate(self.names)}
        vectors = list(zip(*(actions[k] for k in self.names), strict=True))
        active, idle = [], defaultdict(list)
        for block in groups:
            if any(min(vectors[i]) != max(vectors[i]) for i,k in block):
                active.append(block)
            else:
                for k,i in {k:i for i,k in block}.items():
                    idle[k].append(i)
        self.idle = idle
        self.active = active
        limits = {}
        for k,(n,m,_,lo,hi) in records.items():
            skip = len(idle[k])
            count = n-m-skip
            span = max(0,lo-skip), min(count,hi)
            if span != (0,count):
                limits[k] = span
        self.limits = limits
        clusters = {k:{k} for k in limits}
        for block in active:
            keys = [k for i,k in block if k in limits]
            if keys:
                merged = set().union(*(clusters[k] for k in keys))
                for k in merged:
                    clusters[k] = merged
        self.blocks = defaultdict(list)
        for block in active:
            names = next((tuple(sorted(clusters[k])) for i,k in block if k in limits), ())
            bits = {k:1 << j for j,k in enumerate(names)}
            choices = {(0,(0,)*len(actions)):()}
            for i,k in block:
                for (mask,values), hits in list(choices.items()):
                    updated = tuple(map(max, values, vectors[i]))
                    choices.setdefault((mask|bits.get(k,0), updated), hits+(i,))
            self.blocks[names].append([(mask,v,hits,sum(v)) for (mask,v),hits in choices.items()])

    def separate(self, mix, ref):
        """Minimize expected margin for a fixed comparison. Return a feasible completion."""
        require(sum(mix.values()) == 1 and min(mix.values()) >= 0, "invalid distribution")
        den = lcm(*(p.denominator for p in mix.values()))
        weights = [(self.indices[k],int(p*den)) for k,p in mix.items() if p]
        r = self.ref[ref]
        hits = set()
        for names, blocks in self.blocks.items():
            menus = []
            for choices in blocks:
                menu = {}
                for mask, v, items, total in choices:
                    cost = sum(w*v[i] for i,w in weights)-den*v[r]
                    candidate = (cost,total-len(v)*v[r],items)
                    if mask not in menu or candidate < menu[mask]:
                        menu[mask] = candidate
                menus.append(menu)
            if names:
                for items in best_component(names,self.limits,menus):
                    hits.update(items)
            else:
                for m in menus:
                    hits.update(m[0][2])
        counts = Counter(k for block in self.active for k in {k for i,k in block if i in hits})
        for k,(_,_,_,lo,hi) in self.records.items():
            hits.update(self.idle[k][:max(0,lo-counts[k])])
        pay = column(self.actions, self.groups, self.records, hits, ref)
        return dict(value=sum(p*pay[k] for k,p in mix.items()), ref=ref,
                    hits=pack_hits(hits,self.size), pay=pay)


def solve(oracle, menu, initial):
    """Exact constraint generation. The finite master is a rational matrix game."""
    pool = []
    attack = min((oracle.separate(initial,r) for r in REFS), key=lambda a:a["value"])
    scale = 4*len(oracle.groups)
    while True:
        require(all(a["pay"] != attack["pay"] for a in pool), "repeated violated constraint")
        pool.append(attack)
        cols = [[F(a["pay"][k],scale) for k in menu] for a in pool]
        v, row, col = matrix_game(cols)
        value = v*scale
        mix = {k:p for k,p in zip(menu,row) if p}
        attacks = [oracle.separate(mix,r) for r in REFS]
        attack = min(attacks,key=lambda a:a["value"])
        if attack["value"] == value:
            break
        require(attack["value"] < value, "master inconsistency")
    dual = [dict(probability=p, ref=a["ref"], hits=a["hits"])
            for p,a in zip(col,pool) if p]
    result = dict(value=value, mix=mix, dual=dual, constraints=len(pool),
                  floors={a["ref"]:a["value"] for a in attacks})
    certify(oracle,menu,result)
    return result


def certify(oracle, menu, game):
    """Check a proposed strategy and its dual independently of the master iterations."""
    mix = {k:F(p) for k,p in game["mix"].items()}
    value = F(game["value"])
    require(set(mix) <= set(menu) and min(mix.values()) > 0 and sum(mix.values()) == 1,
            "infeasible strategy")
    floors = {r:oracle.separate(mix,r)["value"] for r in REFS}
    require(min(floors.values()) == value and all(floors[k] == F(game["floors"][k]) for k in REFS),
            "invalid private lower bound")
    cap = dict.fromkeys(menu, F(0))
    total = F(0)
    for entry in game["dual"]:
        p = F(entry["probability"])
        require(p > 0, "nonpositive adversary mass")
        total += p
        pay = column(oracle.actions, oracle.groups, oracle.records,
                     unpack_hits(entry["hits"],oracle.size),entry["ref"])
        for k in menu:
            cap[k] += p*pay[k]
    require(total == 1 and max(cap.values()) == value, "invalid upper bound")
    return cap
