"""Finite algebraic certificate conditions for the compressed leakage game."""
from fractions import Fraction as F
from math import lcm, prod

from omega_bounds import require


def structure(m):
    """Count rows of the rotation-averaged problem without materializing it."""
    mixed = {m.index[i][0] for b in m.mixed for i,k in b if i in m.index}
    require(mixed == set(range(37,43)), "unexpected coupled cycles")
    def period(d,ids):
        raw = bytes(d[i] for i in ids)
        return (raw+raw).index(raw,1)
    counts = [prod(period(d,m.cycles[j]) for j in mixed) for p,d in m.support]
    denom = lcm(*((p/n).denominator for n,(p,d) in zip(counts,m.support)))
    return dict(rows=sum(counts), coupled=sorted(mixed), template_rows=counts,
                common_denominator=denom,
                latent_states=len(counts)*prod(map(len,m.cycles)))


def polynomial(terms,z):
    """Evaluate a finite Laurent kernel and z times its derivative."""
    require(z>0 and sum(terms.values())==1 and min(terms.values())>=0,"kernel")
    values = [(degree,F(p)*F(z)**degree) for degree,p in terms.items()]
    return sum(x for k,x in values),sum(k*x for k,x in values)


def check_saddle(p, kernels, q, z):
    """Exact rational special case of the algebraic system in THEORY.md.

    kernels[x][a] is the law of the excess margin over isolated shifts.
    Requires the complete action family. Used on tractable fixtures only.
    """
    require(len(p)==len(kernels) and min(p)>0 and sum(p)==1, "prior")
    require(0<z<1 and sum(q)==1 and min(q)>=0, "parameters")
    masses = [F(0)]*len(q)
    diff = F(0)
    partition = []
    for px,row in zip(p,kernels):
        require(len(row)==len(q), "action count")
        pairs = [polynomial(law,z) for law in row]
        norm = sum(w*v for w,(v,r) in zip(q,pairs))
        partition.append(norm)
        for i,(w,(v,r)) in enumerate(zip(q,pairs)):
            masses[i] += px*v/norm
            diff += px*w*r/norm
    require(max(masses)<=1 and diff==0, "not a saddle")
    den = lcm(*(x.denominator for x in p))
    return prod(v**int(den*px) for v,px in zip(partition,p)),den
