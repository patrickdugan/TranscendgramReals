"""Exact posterior response for the pinned four-reference lottery."""
from collections import Counter, defaultdict
from fractions import Fraction as F
from math import lcm

from omega_bounds import require
from tgr21_bounds import partition


def minimum(law, other):
    """Independent finite laws with integer multiplicities."""
    out = Counter()
    for x, p in law.items():
        for y, q in other.items():
            out[min(x, y)] += p*q
    return out


def template(d, cycles):
    values = list(d)
    for ids in cycles:
        v = F(sum(d[i] for i in ids), len(ids))
        for i in ids:
            values[i] = v
    return values


class Response:
    """Compute expected posterior optima, using one comparator for the whole ledger."""

    def __init__(self, data, mu, support, cycles):
        rows, _, groups, records, refs = data
        self.mu, self.support, self.refs = mu, support, refs
        self.cycles = cycles
        self.index = {i:(j,k) for j,ids in enumerate(cycles) for k,i in enumerate(ids)}
        active = set(self.index)
        for block in groups:
            for i,k in block:
                if any(d[i] != support[0][1][i] for _,d in support):
                    active.add(i)
        self.active = active
        scale = lcm(*(len(ids) for ids in cycles), *(x.denominator for x in mu))
        self.scale = scale
        self.mean = [int(x*scale) for x in mu]
        self.fixed = [0]*len(refs)
        self.classes = []
        self.shared = []
        self.special = []
        mixed, iso = partition(groups)
        self.mixed = mixed
        self.iso = iso
        self.records = records
        # Each isolated class is invariant under all shifts. A cycle can
        # permute singleton roots, or permute members of one root.
        owner = {i:b for b in groups for i,k in b}
        for key, blocks in iso.items():
            lo,hi = records[key][3:]
            const = []
            moving = []
            for b in blocks:
                (moving if any(i in active for i,k in b) else const).append(b)
            for b in moving:
                for i,k in b:
                    if i not in self.index:
                        continue
                    ids = cycles[self.index[i][0]]
                    require(all(rows[u].cls == key and mu[u] == mu[i]
                                and all(r[u] == r[i] for r in refs)
                                and (owner[u] is b or len(owner[u]) == len(b) == 1)
                                for u in ids), "nonexchangeable class")
            constants = []
            for j,r in enumerate(refs):
                costs = sorted(min(int(mu[i])-r[i] for i,k in b) for b in const)
                if not moving:
                    self.fixed[j] += sum(costs[:max(lo, min(hi, sum(x<0 for x in costs)))])
                constants.append(costs)
            if moving:
                self.classes.append((lo, hi, moving, constants))
        # Reserve static roots for all mandatory counts. Even marking every
        # moving root of a mixed class must leave its upper quota feasible.
        for j,r in enumerate(refs):
            used, extra = Counter(), Counter()
            for b in mixed:
                keys = {k for i,k in b}
                if any(i in active for i,k in b):
                    extra.update(keys)
                    continue
                best = min([0]+[int(mu[i])-r[i] for i,k in b])
                self.fixed[j] += best
                if (any(records[k][3] for k in keys)
                        and max(mu[i] for i,k in b)-max(r[i] for i,k in b) == best):
                    used.update(keys)
                elif best < 0:
                    used[min((mu[i]-r[i], k) for i,k in b)[1]] += 1
            require(all(records[k][3] <= used[k] <= used[k]+extra[k] <= records[k][4]
                        for b in mixed for i,k in b), "mixed count slack")
        for b in mixed:
            ids = [i for i,k in b if i in active]
            if not ids:
                continue
            caps = [min([0]+[int(mu[i])-r[i] for i,k in b if i not in active]) for r in refs]
            if len(set(caps)) == 1 and all(len({r[i] for r in refs}) == 1 for i in ids):
                self.shared.append((ids,caps[0]))
            else:
                self.special.append((ids,caps))
        require(len(self.special) == 1 and len(self.special[0][0]) == 1, "reference coupling")
        self.types = [template(d, cycles) for p,d in support]

    def respond(self, x, witness=False):
        """Actual minimum conditional margin for any posterior vector of means."""
        answers = []
        for j,r in enumerate(self.refs):
            total = F(self.fixed[j])
            selected = set()
            for lo,hi,moving,constants in self.classes:
                costs = [(c,-1) for c in constants[j]]
                costs.extend(min((x[i]-r[i],i) for i,k in b) for b in moving)
                costs.sort()
                take = max(lo, min(hi, sum(v < 0 for v,_ in costs)))
                for cost,i in costs[:take]:
                    total += cost
                    if i >= 0:
                        selected.add(i)
            for ids,cap in self.shared:
                val,i = min([(cap,-1)] + [(x[i]-r[i],i) for i in ids])
                total += val
                if i >= 0:
                    selected.add(i)
            (i,),caps = self.special[0]
            val = min(caps[j],x[i]-r[i])
            if val < caps[j]:
                selected.add(i)
            total += val
            answers.append((total, j, selected))
        best = min(answers, key=lambda a:a[0])
        return best if witness else best[0]

    def shifts(self, i, d, rotate):
        if not rotate or i not in self.index:
            return [d[i]]
        j,_ = self.index[i]
        return [d[u] for u in self.cycles[j]]

    def line(self, t, q, rotate=True):
        """Active affine piece at q, conditional on template t.

        Each tuple (score, prior, signal) is compared by interpolated score.
        Scale first, so all comparisons, including ties, are integer.
        """
        den, num = q.denominator, q.numerator
        s = self.scale
        d = self.support[t][1] if rotate else self.types[t]
        observed = [int(v*s) if not rotate else v*s for v in d]

        def pair(x,y):
            return ((den-num)*x+num*y, x, y)

        def cost(i, r):
            c = r[i]*s
            return pair(self.mean[i]-c, observed[i]-c)

        base = []
        for j,r in enumerate(self.refs):
            x = y = self.fixed[j]*s
            for lo,hi,moving,constants in self.classes:
                costs = [pair(c*s,c*s) for c in constants[j]]
                costs.extend(min(cost(i,r) for i,k in b) for b in moving)
                costs.sort()
                take = max(lo, min(hi, sum(v < 0 for v,_,_ in costs)))
                x += sum(a for _,a,_ in costs[:take])
                y += sum(b for _,_,b in costs[:take])
            base.append((x,y))
        # All but one mixed-root minimum add identically to every reference.
        # Within a root keep the shared shift of members in the same cycle.
        left = right = F(0)
        for ids,cap in self.shared:
            law = Counter({pair(cap*s,cap*s):1})
            by_cycle = defaultdict(list)
            for i in ids:
                by_cycle[self.index[i][0] if rotate and i in self.index else None].append(i)
            for j,items in by_cycle.items():
                if j is None:
                    opts = Counter({min(cost(i,self.refs[0]) for i in items):1})
                else:
                    cycle = self.cycles[j]
                    n = len(cycle)
                    opts = Counter()
                    for shift in range(n):
                        opts[min(pair(self.mean[i]-self.refs[0][i]*s,
                                      observed[cycle[(self.index[i][1]+shift)%n]]-self.refs[0][i]*s)
                                 for i in items)] += 1
                law = minimum(law, opts)
            count = sum(law.values())
            left += F(sum(p*x for (_,x,y),p in law.items()), count)
            right += F(sum(p*y for (_,x,y),p in law.items()), count)
        (i,), caps = self.special[0]
        choices = self.shifts(i, observed, rotate)
        for z in choices:
            candidates = []
            for r,(a,b),cap in zip(self.refs,base,caps):
                c = r[i]*s
                _,x,y = min(pair(cap*s,cap*s), pair(self.mean[i]-c,z-c))
                candidates.append(pair(a+x,b+y))
            _,x,y = min(candidates)
            left += F(x,len(choices))
            right += F(y,len(choices))
        return left/s, right/s

    def envelope(self, q, rotate=True):
        left = right = F(0)
        for t,(p,d) in enumerate(self.support):
            a,b = self.line(t, q, rotate)
            left += p*a
            right += p*b
        return left,right
