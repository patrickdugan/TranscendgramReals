"""Exact phase compression and outward-rounded Gibbs certificates."""
from collections import Counter, defaultdict
from fractions import Fraction as F
from functools import lru_cache

from omega_bounds import require
from omega_rate import ln_scaled, log2_bounds, LN2_LO, LN2_HI, SCALE
from tgr25_channel import prepare, prices

G = 1 << 72
LOG2 = LN2_LO*G//SCALE


@lru_cache(None)
def anchor(m):
    return ln_scaled(F(m,1024))[0]*G//SCALE


def log_box(x):
    """Integer bounds on G ln(x/G) for a positive scaled integer."""
    k = x.bit_length()-1
    require(10 <= k <= 120, "partition outside grid")
    m = x >> (k-10)
    a = m << (k-10)
    t = (x-a)*G//a
    total = (k-72)*LOG2+anchor(m)
    u = t
    for j in range(1,8):
        total += u//j if j%2 else -(u//j)
        u = u*t//G
    # Series tail < 1 grid unit. Covers anchor, seven products, divisions,
    # argument truncation and up to 62 signed multiples of ln 2.
    return total-200,total+200


def histograms(m,d,actions):
    """Combine equal mixed payoffs, retaining exact multiplicities."""
    selections = [dict(parts) for _,_,parts in actions]
    table = {0:1}
    for j in range(37,43):
        ids = m.cycles[j]
        n = len(ids)
        # Pack one byte per action. There are at most 45 moving mixed roots.
        require(all(sum(len(v.get(h,())) for h in range(37,43))*4 < 256
                    for v in selections), "packed total overflow")
        dist = Counter(int.from_bytes(bytes(sum(d[ids[(i+k)%n]] for i in v.get(j,()))
                                             for v in selections),"little") for k in range(n))
        nxt = defaultdict(int)
        for x,a in table.items():
            for y,b in dist.items():
                nxt[x+y] += a*b
        table = nxt
    return [(k.to_bytes(len(actions),"little"),n) for k,n in table.items()]


def isolated(m,d,z,entry):
    base,free,cycles = entry
    mean = offset = base+sum(d[i] for i in free)
    norm = F(1)
    for j,offsets in cycles:
        if 37<=j<=42:
            continue
        ids = m.cycles[j]
        hist = Counter(sum(d[ids[(i+k)%len(ids)]] for i in offsets)
                       for k in range(len(ids)))
        pay,_,ratio,low = prices(z,tuple(sorted(hist.items())))
        offset += low
        mean += pay
        norm *= ratio
    return norm*z**(-int(offset)),mean


def row_tables(m,d,z,actions,prior,values):
    tables = []
    for j,(entry,q) in enumerate(zip(actions,prior)):
        factor,mean = isolated(m,d,z,entry)
        tab = {}
        for x in values[j]:
            f = q*factor*z**(-x)*G
            tab[x] = (f//1, (f*(mean+x))//1)
        tables.append(tab)
    return tables


def evaluate(m,channel):
    """Bracket the threshold for these response orbits. Upper bound is universal."""
    actions = prepare(m,channel)
    z = F(channel["tilt"])
    weights = [a for a,_,_ in channel["responses"]]
    prior = [F(w,sum(weights)) for w in weights]
    require(z>1, "tilt direction")
    n = len(actions)
    grouped = defaultdict(list)
    for p,d in m.support:
        grouped[tuple(bytes(d[i] for i in ids) for ids in m.cycles[37:43])].append((p,d))
    lo = hi = elo = ehi = F(0)
    totals = [F(0)]*n
    compressed = 0
    for group in grouped.values():
        hist = histograms(m,group[0][1],actions)
        values = [set(row[i] for row,_ in hist) for i in range(n)]
        compressed += len(group)*len(hist)
        mult = sum(u for _,u in hist)
        for p,d in group:
            tab = row_tables(m,d,z,actions,prior,values)
            logsum = error = low = high = 0
            post = [0]*n
            for row,count in hist:
                cells = [t[j] for t,j in zip(tab,row)]
                den = sum(v for v,c in cells)
                num = sum(c for v,c in cells)
                l,h = log_box(den)
                logsum += count*l
                error += count*(h-l+1+n*G//den)
                low += count*(num*G//(den+n if num>=0 else den))
                high += count*(1+(num+n)*G//(den if num+n>=0 else den+n))
                for i,(v,_) in enumerate(cells):
                    post[i] += count*(1+(v+1)*G//den)
            scale = p/(mult*G)
            lo -= scale*(logsum+error)
            hi -= scale*logsum
            elo += scale*low
            ehi += scale*high
            for i,v in enumerate(post):
                totals[i] += scale*v
    violation = max(x/q for x,q in zip(totals,prior))
    require(lo>0 and elo<=ehi<=0 and violation>=1,"Gibbs certificate failure")
    lower = lo*SCALE/LN2_HI-log2_bounds(violation)[1]
    upper = hi*SCALE/LN2_LO-elo*log2_bounds(z)[1]
    def down(x):
        return F(x*10**15//1,10**15)
    return dict(lower=down(lower), upper=-down(-upper), excess=[down(elo),-down(-ehi)],
                max_normalization_ratio=-down(-violation),orbits=n,grouped_rows=compressed)
