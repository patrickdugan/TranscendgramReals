"""Bit-constrained channels. Exact binary frontier and all-channel bounds."""
from collections import defaultdict
from fractions import Fraction as F
from math import lcm

from omega_bounds import require
from omega_rate import log2_bounds, LN2_HI, SCALE


def entropy(p):
    require(0 <= p <= 1, "probability")
    if p in (0,1):
        return F(0),F(0)
    a,b = log2_bounds(p)
    c,d = log2_bounds(1-p)
    return -p*b-(1-p)*d, -p*a-(1-p)*c


def binary_info(p, gap, steps=56):
    """Minimum mutual information of two channel rows at prescribed TV."""
    def value(u):
        lo,hi = entropy(u+p*gap)
        a,b = entropy(u)
        c,d = entropy(u+gap)
        return lo-(1-p)*b-p*d, hi-(1-p)*a-p*c

    def derivative(u):
        def slope(x):
            return log2_bounds((1-x)/x)
        a,b = slope(u+p*gap)
        c,d = slope(u)
        e,f = slope(u+gap)
        return a-(1-p)*d-p*f, b-(1-p)*c-p*e

    lo,hi = F(0),1-gap
    for _ in range(steps):
        u = (lo+hi)/2
        a,b = derivative(u)
        if b < 0:
            lo = u
        elif a > 0:
            hi = u
        else:
            break
    bottom,top = value(u)
    # Supporting line of the convex information function on [lo,hi].
    return dict(lower=bottom-max(abs(a),abs(b))*(hi-lo), upper=top,
                probability_given_low=u, probability_given_high=u+gap)


def binary(m, private, target):
    ids = m.cycles[14]
    groups = defaultdict(list)
    for t,(p,d) in enumerate(m.support):
        groups[sum(d[i] == 4 for i in ids)].append(t)
    require(sorted(groups) == [2,43], "unknown switch")
    out = []
    actions = []
    for n,ts in sorted(groups.items()):
        weight = sum(m.support[t][0] for t in ts)
        x = list(m.mu)
        for i in m.active:
            x[i] = sum(m.support[t][0]*m.types[t][i] for t in ts)/weight
        value = m.respond(x)
        # Equality in the concavity inequality certifies both linear segments.
        mid = [(a+b)/2 for a,b in zip(x,m.mu)]
        require(2*m.respond(mid) == private+value, "nonlinear binary face")
        cost,_,h = m.respond(mid,True)
        actions.append((cost-sum(mid[i] for i in h),h))
        out.append(dict(count=n, probability=weight, margin=value))
    full = sum(a["probability"]*a["margin"] for a in out)
    tv = (private-target)/(private-full)
    require(0 < tv < 1, "bit does not cross")
    p = out[1]["probability"]
    return actions,dict(cycle=14, wave=1, states=out, margin=full, critical_tv=tv,
                symmetric_flip=(1-tv)/2, entropy=entropy(p), critical_bits=binary_info(p,tv))


def sensitivity(m):
    """Squared component ranges for a chain-rule Pinsker bound.

    A response may be restricted to singleton moving roots. On isolated
    classes at most N-lo roots can be omitted. Rotations preserve totals.
    """
    bounds = {}
    classes = []
    for lo,hi,blocks,constants in m.classes:
        n = len(blocks)+len(constants[0])
        for b in blocks:
            for i,k in b:
                bounds[i] = n-lo if len(b) == 1 else n
        classes.append((max(0,lo-len(constants[0])), min(len(blocks),hi),
                        [[i for i,k in b] for b in blocks]))
    shared = [ids for ids,cap in m.shared+m.special]
    r2 = F(0)
    for p,d in m.support:
        for ids in m.cycles:
            # A shift has the same total duration as its alternatives.
            # Only selected members (or their complement) can change the sum.
            limit = bounds.get(ids[0],len(ids))
            v = [d[i] for i in ids]
            span = max(sum(sorted((max(0,x-y) for x,y in zip(v,v[k:]+v[:k])),
                                  reverse=True)[:limit]) for k in range(len(v)))
            r2 += p*span**2

    # Range across two template means for the same response. For a class,
    # maximize the difference over its feasible moving-root hit counts.
    scale = lcm(*(len(ids) for ids in m.cycles))
    indices = {i for _,_,blocks in classes for b in blocks for i in b} | m.active
    types = [{i:int(d[i]*scale) for i in indices} for d in m.types]
    def high(delta):
        total = 0
        for lo,hi,blocks in classes:
            values = sorted((max(delta[i] for i in b) for b in blocks),reverse=True)
            total += sum(values[:max(lo,min(hi,sum(z>0 for z in values)))])
        return total + sum(max(0,max(delta[i] for i in ids)) for ids in shared)

    # Subtracting the same template-dependent payment from every action
    # does not change the value of information. Find a common shift by
    # difference constraints, verified directly after integer relaxation.
    spans = [[high({i:a[i]-b[i] for i in indices}) for b in types] for a in types]
    def offsets(cap):
        result = [0]*len(types)
        for _ in types:
            new = [max(old,max(v+x-cap for v,x in zip(row,result)))
                   for old,row in zip(result,spans)]
            if new == result:
                return result
            result = new
        return None
    lo = -1
    hi = max(map(max,spans))
    # Round search upward to hundredths of a root-checkpoint.
    while (hi-lo)*100 > scale:
        test = (lo+hi)//2
        if offsets(test) is None:
            lo = test
        else:
            hi = test
    center = offsets(hi)
    require(center is not None and all(v-center[a]+center[b] <= hi
            for a,row in enumerate(spans) for b,v in enumerate(row)), "template radius")
    return F(hi,scale),r2


def orbit_attack(m, actions, target):
    """Send a response type and tilted cyclic translations of isolated labels.

    Decimal only chooses the integer Bernoulli tickets. All guarantees are
    recomputed from those tickets with directed rational bounds.
    """
    from collections import Counter
    from decimal import Decimal, localcontext
    z = F(107309, 100000)
    prior = (F(47,100), F(53,100))
    grid = 10**10

    def up(x):
        return F(-(-x*grid//1),grid)

    def dec(x):
        return Decimal(x.numerator)/Decimal(x.denominator)

    def tilted(law):
        low = min(law)
        weights = {x:n*z**(low-x) for x,n in law.items()}
        norm = sum(weights.values())
        mean = sum(x*w for x,w in weights.items())/norm
        # KL from uniform, using log bounds and the sign of low-mean.
        rate = (low-mean)*log2_bounds(z)[0]+log2_bounds(sum(law.values())/norm)[1]
        return mean,rate,dec(norm)/sum(law.values()),low

    allowed = {i for _,_,blocks,_ in m.classes for b in blocks for i,k in b}
    value = bits = F(0)
    tickets = []
    with localcontext() as ctx:
        ctx.prec = 40
        for t,(p,d) in enumerate(m.support):
            weights, terms = [], []
            for q,(base,h) in zip(prior,actions):
                cost = base + sum(m.types[t][i] for i in h)
                price = F(0)
                normal = dec(q)
                power = cost
                for ids in m.cycles:
                    offsets = [k for k,i in enumerate(ids) if i in h]
                    n = len(ids)
                    if not 0 < len(offsets) < n or ids[0] not in allowed:
                        continue
                    law = Counter(sum(d[ids[(k+s)%n]] for k in offsets) for s in range(n))
                    old = F(sum(x*c for x,c in law.items()),n)
                    mean,rate,factor,low = tilted(law)
                    cost += mean-old
                    price += rate
                    normal *= factor
                    power += low-old
                weights.append(normal*dec(z)**dec(target-power))
                terms.append((cost,price))
            first = round(grid*weights[0]/sum(weights))
            require(0 < first < grid, "state tickets")
            tickets.append(first)
            for w,(c,r),q in zip((F(first,grid),1-F(first,grid)),terms,prior):
                value += p*w*up(c)
                bits += p*w*up(r+log2_bounds(w/q)[1])
    require(value < target, "attack insufficient")
    return dict(margin_upper=up(value), bits_upper=up(bits), tilt=z,
                low_tickets=tickets, denominator=grid, centers=prior)


def information(m, private, target):
    actions,bit = binary(m, private, target)
    orbit = orbit_attack(m,actions,target)
    radius,r2 = sensitivity(m)
    constant = (radius**2+r2)*F(LN2_HI,2*SCALE)
    lower = (private-target)**2/constant
    return dict(binary=bit, template_range=radius, rotation_sum_squares=r2,
                squared_loss_per_bit=constant, critical_bits_lower=lower,
                orbit=orbit, critical_bits_upper=orbit["bits_upper"])
