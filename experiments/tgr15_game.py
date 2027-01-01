"""Exact finite permutation games. Each permutation maps recipient class to code slot."""
from collections import defaultdict
from fractions import Fraction as F

from omega_bounds import require


def blocks(labels):
    groups = defaultdict(list)
    for i, label in enumerate(labels):
        groups[label].append(i)
    require(groups, "empty partition")
    return list(groups.values())


def project(values, labels):
    """Average over the product of symmetric groups without enumerating it."""
    require(len(values) == len(labels), "dimension mismatch")
    result = [F(0)]*len(labels)
    for group in blocks(labels):
        mean = sum((F(values[i]) for i in group), F(0))/len(group)
        for i in group:
            result[i] = mean
    return result


def from_lengths(lengths, keep_lengths):
    """Orbit means of all three rank rules using only the Omega length vector."""
    n = len(lengths)
    levels = sorted(set(lengths), reverse=True)
    require(n > 1, "need at least two words")
    out = {tag: [None]*n for tag in ("o", "z", "joint")}
    start = 0
    for j, length in enumerate(levels):
        indices = [i for i, x in enumerate(lengths) if x == length]
        b = len(indices)
        omega = F(j, max(1, len(levels)-1))
        mid = F(2*start+b-1, 2*(n-1))
        joint = sum(min(omega, F(k, n-1)) for k in range(start, start+b))/b
        for i in indices:
            out["o"][i], out["z"][i], out["joint"][i] = omega, mid, joint
        start += b
    if not keep_lengths:
        return {tag: [sum(v)/n]*n for tag, v in out.items()}
    return out


def valid(perm, labels):
    return (sorted(perm) == list(range(len(labels))) and
            all(labels[i] == labels[j] for i, j in enumerate(perm)))


def arrange(values, weights, labels, largest=False):
    """Minimize a scalar product, or maximize it. Return a witnessing permutation."""
    require(len(values) == len(weights) == len(labels), "dimension mismatch")
    perm = [None]*len(labels)
    for group in blocks(labels):
        recipients = sorted(group, key=values.__getitem__)
        slots = sorted(group, key=weights.__getitem__, reverse=not largest)
        for i, j in zip(recipients, slots, strict=True):
            perm[i] = j
    return tuple(perm)


def payoff(values, weights, perm):
    return sum((values[i]*weights[j] for i, j in enumerate(perm)), F(0))


def band(values, weights, labels):
    return [payoff(values, weights, arrange(values, weights, labels, high))
            for high in (False, True)]


def combine(rows, mix):
    require(len(mix) == len(rows) and sum(mix) == 1 and min(mix) >= 0, "bad mixture")
    return [sum(x*y for x, y in zip(mix, column)) for column in zip(*rows, strict=True)]


def matrix_game(columns):
    """Exact row maximin by simplex on max 1'y with (A+2)y <= 1. Bland pivots."""
    n, m = len(columns[0]), len(columns)
    require(n and all(len(col) == n and min(col) >= -1 for col in columns), "bad payoff")
    tab = [[F(col[i])+2 for col in columns]+[F(i == j) for j in range(n)]+[F(1)]
           for i in range(n)]
    tab.append([F(-1)]*m+[F(0)]*(n+1))
    basis = list(range(m, m+n))
    while True:
        c = next((j for j, v in enumerate(tab[-1][:-1]) if v < 0), None)
        if c is None:
            break
        r = min((i for i in range(n) if tab[i][c] > 0),
                key=lambda i: (tab[i][-1]/tab[i][c], basis[i]))
        basis[r] = c
        tab[r] = [x/tab[r][c] for x in tab[r]]
        for i in range(n+1):
            if i != r and tab[i][c]:
                z = tab[i][c]
                tab[i] = [x-z*y for x, y in zip(tab[i], tab[r])]
    total = tab[-1][-1]
    row = [v/total for v in tab[-1][m:-1]]
    col = [F(0)]*m
    for i, j in enumerate(basis):
        if j < m:
            col[j] = tab[i][-1]/total
    return 1/total-2, row, col


def certify(rows, weights, labels, result):
    """A row strategy guaranteeing V and a column mixture capping every pure row by V."""
    value = result["value"]
    u = combine(rows, result["selector"])
    worst = arrange(u, weights, labels)
    require(payoff(u, weights, worst) == value, "lower certificate")
    adversary = result["adversary"]
    require(all(valid(a["permutation"], labels) for a in adversary), "illegal permutation")
    upper = combine([[payoff(r, weights, a["permutation"]) for r in rows] for a in adversary],
                    [a["probability"] for a in adversary])
    require(max(upper) == value, "upper certificate")


def solve(rows, weights, labels):
    """Nature knows the policy but not the private draw. One permutation for all waves."""
    require(rows and all(len(r) == len(weights) == len(labels) for r in rows), "bad game")
    attacks, columns = [], []
    perm = arrange(rows[0], weights, labels)
    while True:
        require(perm not in attacks, "repeated violated constraint")
        attacks.append(perm)
        columns.append([payoff(r, weights, perm) for r in rows])
        value, mix, dual = matrix_game(columns)
        u = combine(rows, mix)
        perm = arrange(u, weights, labels)
        if payoff(u, weights, perm) == value:
            result = dict(value=value, selector=mix, constraints=len(columns),
                          adversary=[dict(probability=p, permutation=a)
                                     for a, p in zip(attacks, dual) if p])
            certify(rows, weights, labels, result)
            return result


def slots(omega, zeta, k):
    """Blind and revealed k-subset benchmarks under the full permutation group."""
    n = len(omega)
    require(n == len(zeta) and 0 < k < n and sum(omega) == sum(zeta) == 1, "slot game")
    q = sorted(zeta)
    p = sorted(omega)
    order = sorted(range(n), key=lambda i: omega[i], reverse=True)
    remaining = k
    tie_mass = F(0)
    for level in sorted(set(omega), reverse=True):
        group = [i for i in order if omega[i] == level]
        take = min(remaining, len(group))
        tie_mass += F(take, len(group))*sum(zeta[i] for i in group)
        remaining -= take
    return dict(k=k, blind_deterministic=sum(q[:k]), blind_private=F(k, n),
                revealed=sum(q[-k:]), omega_blind_deterministic=sum(p[:k]),
                omega_revealed=sum(p[-k:]), revealed_omega_uniform_ties_on_zeta=tie_mass,
                tie_gain=sum(q[-k:])-tie_mass)
