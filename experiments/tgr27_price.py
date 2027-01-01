"""Phase-dependent separation and a constructive refutation of the old family."""
from collections import defaultdict
from fractions import Fraction as F

from omega_bounds import require
from tgr19_game import pack_hits, unpack_hits
from tgr25_channel import prepare
from tgr26_gibbs import G, histograms, row_tables


def entering(m,channel):
    """Add one hit to pattern 8, preserving its complete reference."""
    _,ref,raw = channel["responses"][8]
    hits = unpack_hits(raw,len(m.mu))
    require(3510 not in hits and m.index[3510]==(38,6), "unexpected entering label")
    hits.add(3510)
    return [1,ref,pack_hits(hits,len(m.mu))]


def revised(m,channel):
    weights = [21819521802542,8527025702000,1317181544885,9109287501163,13395094444554,
               9383210294759,20794703584731,7602665897311,8051309228055]
    family = channel["responses"][:8]+[entering(m,channel)]
    return dict(tilt="1.04091373759827",
                responses=[[w,a,r] for w,(_,a,r) in zip(weights,family,strict=True)])


def separate(m,channel,probes):
    """Check any supplied legal columns against the original phase denominator.

    A single strictly positive violation is a global separation witness.
    A pass on an incomplete list is inconclusive.
    """
    z = F(channel["tilt"])
    actions = prepare(m,channel)
    n = len(actions)
    actions += prepare(m,dict(responses=probes))
    weights = [w for w,_,_ in channel["responses"]]
    q = [F(w,sum(weights)) for w in weights]+[F(1)]*len(probes)
    grouped = defaultdict(list)
    for p,d in m.support:
        grouped[tuple(bytes(d[i] for i in ids) for ids in m.cycles[37:43])].append((p,d))
    lo,hi = [F(0)]*len(probes),[F(0)]*len(probes)
    count = 0
    for group in grouped.values():
        hist = histograms(m,group[0][1],actions)
        count += len(group)*len(hist)
        values = [set(x[i] for x,_ in hist) for i in range(len(actions))]
        mult = sum(k for _,k in hist)
        for p,d in group:
            tables = row_tables(m,d,z,actions,q,values)
            low,high = [0]*len(probes),[0]*len(probes)
            for row,k in hist:
                parts = [a[x][0] for a,x in zip(tables,row)]
                den = sum(parts[:n])
                require(den>0, "vanishing partition")
                for j,x in enumerate(parts[n:]):
                    low[j] += k*(G*x//(den+n))
                    high[j] += k*(1+G*(x+1)//den)
            for j in range(len(probes)):
                lo[j] += low[j]*p/(G*mult)
                hi[j] += high[j]*p/(G*mult)
    return dict(grouped_rows=count,ratios=list(zip(lo,hi)))
