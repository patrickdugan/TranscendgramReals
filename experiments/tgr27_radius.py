"""Cover mixed-cycle Hamming balls by phase-weighted marginal moments."""
from collections import defaultdict
from fractions import Fraction as F
from math import prod

from omega_bounds import require
from omega_rate import log2_bounds
from tgr19_game import unpack_hits
from tgr25_channel import prepare
from tgr26_gibbs import G, row_tables

BITS = 128
MASK = (1 << BITS)-1


def marked_rows(m,d,actions):
    """Multiplicity and two occurrence counts per label for each payoff vector."""
    selected = [dict(parts) for _,_,parts in actions]
    dist = {bytes(len(actions)):(1,0)}
    offset = 0
    for j in range(37,43):
        ids = m.cycles[j]
        n = len(ids)
        nxt = {}
        for k in range(n):
            v = [d[ids[(i+k)%n]] for i in range(n)]
            require(all(x in (2,3,4) for x in v),"mixed range")
            # Even fields count twos, odd fields count fours.
            code = sum(1 << (BITS*(2*(offset+i)+int(x==4)))
                       for i,x in enumerate(v) if x!=3)
            inc = [sum(v[i] for i in a.get(j,())) for a in selected]
            for row,(count,marks) in dist.items():
                key = bytes(x+y for x,y in zip(row,inc))
                prev,old = nxt.get(key,(0,0))
                nxt[key] = (prev+count,old+marks+count*code)
        dist = nxt
        offset += n
    return dist


def check_baseline(m,response):
    """Each unselected mixed block must already realize its outside option."""
    _,ref,raw = response
    r = m.refs[ref]
    hits = unpack_hits(raw,len(m.mu))
    for block in m.mixed:
        moving = [i for i,k in block if i in m.index]
        if not moving:
            continue
        static = [i for i,k in block if i not in m.active]
        cap = min([0]+[m.mu[i]-r[i] for i in static])
        on = [i for i,k in block if i in hits]
        require(all(r[i]+cap<=3 for i in moving) and
                all(r[i]+cap==3 for i in moving if i in hits), "moving price")
        require(all(d[i]-r[i]>=cap for i,k in block if i in m.active and i not in m.index
                    for _,d in m.support), "outside alternative")
        if not hits.intersection(moving):
            require(not m.active.intersection(on) and
                    max([0]+[m.mu[i] for i in on])-max([0]+[r[i] for i in on])==cap,
                    "outside price")
    return hits


def marginals(m,channel):
    actions = prepare(m,channel)
    z = F(channel["tilt"])
    weights = [w for w,_,_ in channel["responses"]]
    q = [F(w,sum(weights)) for w in weights]
    labels = [i for ids in m.cycles[37:43] for i in ids]
    signs = [[1 if i in hits else -1 for i in labels]
             for hits in (check_baseline(m,b) for b in channel["responses"])]
    groups = defaultdict(list)
    for p,d in m.support:
        groups[tuple(bytes(d[i] for i in ids) for ids in m.cycles[37:43])].append((p,d))
    total = [F(0)]*len(actions)
    plus = [[F(0)]*len(labels) for _ in actions]
    minus = [[F(0)]*len(labels) for _ in actions]
    size = prod(map(len,m.cycles[37:43]))
    require(size<=MASK, "mark field")
    for group in groups.values():
        hist = marked_rows(m,group[0][1],actions)
        require(sum(c for c,_ in hist.values())==size,"phase count")
        values = [set(row[i] for row in hist) for i in range(len(actions))]
        for p,d in group:
            tables = row_tables(m,d,z,actions,q,values)
            packed = [0]*len(q)
            masses = [0]*len(q)
            for row,(count,marks) in hist.items():
                cells = [t[x][0] for t,x in zip(tables,row)]
                den = sum(cells)
                require(den>0, "partition")
                for a,u in enumerate(cells):
                    scale = 1+G*(u+1)//den
                    masses[a] += count*scale
                    packed[a] += marks*scale
            for a,mask in enumerate(packed):
                require(masses[a]<=MASK,"weighted field")
                factor = p/(q[a]*G*size)
                total[a] += factor*masses[a]
                for i,sign in enumerate(signs[a]):
                    x,y = mask&MASK,(mask>>BITS)&MASK
                    mask >>= 2*BITS
                    require(x+y<=masses[a],"mark count")
                    plus[a][i] += factor*(y if sign>0 else x)
                    minus[a][i] += factor*(x if sign>0 else y)
    return total,plus,minus


def envelope(z,summary,k):
    """Holder over at most k distinct flips, padded with identity factors."""
    require(k>=1 and z>1,"radius or tilt")
    bound = F(0)
    for mass,positive,negative in zip(*summary):
        factors = [mass+(z**k-1)*a+(z**(-k)-1)*b for a,b in zip(positive,negative)]
        top = sorted(factors+[mass]*k,reverse=True)[:k]
        # Keep logarithms small without relying on floating point.
        logs = [log2_bounds(F(-(-v*10**18//1),10**18))[1] for v in top]
        bound = max(bound,sum(logs)/k)
    return bound


def cover(m,channel,restricted):
    summary = marginals(m,channel)
    z = F(channel["tilt"])
    out = {}
    for k in range(1,13):
        loss = envelope(z,summary,k)
        rate = F((restricted-loss)*10**14//1,10**14)
        out[str(k)] = rate
        if rate<=F(7,20):
            break
    return out


def study():
    from tgr13_ingest import canonical, digest
    from tgr19_bank import read_pin
    from tgr24 import setup
    from tgr26 import load
    from tgr27 import DIR, PIN, PREV
    from tgr27_price import revised

    previous = read_pin(PREV,PIN)
    pin = "b478e48c395b780c8c6ef76c101410300998e015a1bf480b7dd4c0a6347a85c9"
    base = read_pin(DIR,pin)
    original,m = setup()
    channel = revised(m,load("channel"))
    require(original["certificates"]["lottery"]==base["lottery"]==previous["lottery"]
            and digest(canonical(channel))==base["certificates"]["channel"],"wrong game")
    rates = cover(m,channel,F(base["candidate_orbits"]["lower"]))
    budget = F(7,20)
    radius = max(int(k) for k,v in rates.items() if v>budget)
    delta = (rates[str(radius)]-budget)/log2_bounds(F(channel["tilt"]))[1]
    require(radius==4 and rates["5"]<=budget,"radius drift")
    return dict(schema="TGR27.radius.v1",receipt=pin,labels=sum(map(len,m.cycles[37:43])),
                rate_lower=rates,budget=budget,certified_radius=radius,
                excess_lower=F(delta*10**14//1,10**14),unrestricted=False)


if __name__=="__main__":
    import argparse
    from omega_phase import encode
    from tgr27 import DIR

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--check",action="store_true")
    args = parser.parse_args()
    path = DIR/"radius.json"
    result = study()
    raw = encode(result)
    if args.write:
        path.write_text(raw,encoding="utf-8",newline="\n")
    require(path.read_text(encoding="utf-8")==raw,"radius receipt drift")
    print(raw)
