"""TGR-OMEGA-02. A finite prerequisite experiment and sharp policy comparisons."""

from fractions import Fraction as F
from itertools import combinations, combinations_with_replacement, product

from omega_bounds import ONE, ZERO, Source, dot, rational, require

# A, B each supply one primitive twice. X, Y each supply two distinct primitives.
# Every action consumes two supervised slots, including duplicates.
BATCHES = {"A": "aa", "B": "bb", "X": "xy", "Y": "zw"}
PAIRS = tuple("".join(pair) for pair in combinations(BATCHES, 2))
CODES = {"0": "C", "100": "R", "11": "S", "101": "S?"}
HINT = (F(1, 4), F(1, 4), F(3, 4))


def source():
    bits = list(CODES)
    require(not any(a != b and b.startswith(a) for a in bits for b in bits), "prefix conflict")
    masses = {label: F(1, 2**len(code)) for code, label in CODES.items()}
    l = tuple(masses[c] for c in "CRS")
    unit = masses["S?"]
    return Source(l, (l[0], l[1], l[2] + unit), unit, unit)


def skills(actions):
    return frozenset(op for a in actions for op in BATCHES[a])


def payoff(actions):
    s = skills(actions)
    return tuple(map(int, ({"a", "b"} <= s, bool(s & {"a", "b"}), {"x", "z"} <= s)))


def difference(x, y):
    return tuple(a-b for a, b in zip(x, y, strict=True))


def marginal(s, a):
    return difference(payoff(s+a), payoff(s))


def interaction(s, a, b):
    return difference(marginal(s+a, b), marginal(s, b))


def policy_value(policy):
    """One common observation, then two paid actions. Same hidden class throughout."""
    if_hint, otherwise = map(payoff, policy)
    return tuple(l*x + (1-l)*y for l, x, y in zip(HINT, if_hint, otherwise))


def posterior_interval(src, d, likelihood, r):
    lo, proof = src.conditional(d, likelihood, r)
    neg, opposite = src.conditional([-x for x in d], likelihood, r)
    return dict(interval=(lo, -neg), lower_proof=proof, negated_upper_proof=opposite)


def edge_test(vertices, before, after, likelihood, threshold=ZERO):
    """Exact test for a realized conditional marginal increase > threshold.

    The belief set is the convex hull of the supplied vertices. Maximize the
    signed numerator, not the ratio. Two vertices suffice by slicing at q.L.
    """
    v = [tuple(map(rational, row)) for row in vertices]
    g, h, ell = (tuple(map(rational, row)) for row in (before, after, likelihood))
    require(bool(v) and all(row and min(row) >= 0 and sum(row) == 1 for row in v), "beliefs")
    require(all(0 <= x <= 1 for x in ell), "likelihood")
    moments = [(dot(p, ell), dot(p, g) + rational(threshold),
                dot(p, tuple(x*y for x, y in zip(ell, h, strict=True)))) for p in v]
    require(all(s > 0 for s, _, _ in moments), "unreachable observation")
    best = None
    for i, j in combinations_with_replacement(range(len(v)), 2):
        s, u, w = moments[i]
        ds, du, dw = difference(moments[j], moments[i])
        # N(t) = E[L after] - E[L] (E[before] + threshold).
        a, b, c = -ds*du, dw - s*du - ds*u, w - s*u
        ts = [ZERO, ONE]
        if a < 0 and 0 < -b/(2*a) < 1:
            ts.append(-b/(2*a))
        for t in ts:
            value = (a*t+b)*t + c
            if best is None or value > best["max_numerator"]:
                q = tuple((1-t)*x + t*y for x, y in zip(v[i], v[j], strict=True))
                best = dict(max_numerator=value, vertices=(i, j), mixing=t, belief=q,
                            increase=value/(s+t*ds) + threshold)
    return best


def run():
    src = source()
    direct = {ab: payoff(ab) for ab in PAIRS}
    primitive = max(PAIRS, key=lambda ab: len(skills(ab)))
    omega = max(PAIRS, key=lambda ab: dot(src.lower, direct[ab]))
    require((primitive, omega) == ("XY", "AB"), "baseline change")
    delta = difference(direct[omega], direct[primitive])
    mix = interaction("", "A", "B")
    adaptive = ("XY", "AB")
    adaptive_delta = difference(policy_value(adaptive), payoff(primitive))
    radii = (ZERO, F(1, 16), F(1, 8), F(5, 32), F(3, 16), F(3, 8))
    cases = {}
    for name, d in (("AB_vs_XY", delta), ("effect_A_on_B", mix),
                    ("hint_policy_vs_XY", adaptive_delta)):
        cases[name] = dict(d=d, first_nonpositive=src.reversal(d),
                           lower={str(r): src.minimize(d, r) for r in radii})
    # Every deterministic policy on the two branches is feasible. Compare using
    # a single adverse prior before either branch, never a new one per outcome.
    policies = list(product(PAIRS, repeat=2))
    r = F(5, 32)
    scores = {"/".join(pi): src.lower_value(difference(policy_value(pi), payoff(primitive)), r)
              for pi in policies}
    require(scores["XY/AB"] == max(scores.values()), "policy is not robust optimal")
    # Independent batch acquisition probabilities. Enumerate both coins to
    # verify the interaction law, including outcomes where neither succeeds.
    pa, pb = F(2, 3), F(3, 4)
    expected = [ZERO] * 3
    for a, b in product((False, True), repeat=2):
        prob = (pa if a else 1-pa) * (pb if b else 1-pb)
        u, v = ("A" if a else ""), ("B" if b else "")
        for i, value in enumerate(interaction("", u, v)):
            expected[i] += prob * value
    require(tuple(expected) == tuple(pa*pb*x for x in mix), "independent acquisition")
    # Exhaust the deterministic state lattice, including redundant alternatives.
    edges = {}
    for k in range(3):
        for done in combinations(BATCHES, k):
            s = "".join(done)
            for a, b in combinations(sorted(set(BATCHES) - set(s)), 2):
                d = interaction(s, a, b)
                edges[f"{s}|{a},{b}"] = dict(d=d, interval=src.interval(d, r))
    # Both pure beliefs show decreasing marginals. An interior belief does not.
    g = (F(3, 4), F(1, 4))
    h = tuple(x-F(1, 16) for x in g)
    edge = edge_test([(1, 0), (0, 1)], g, h, g)
    # A separate fixed-OR example. One record repeats a macro, the other
    # exposes two primitives. Both have cost two. No AND reward is needed.
    raw = (F(1, 2), F(1, 8), F(1, 8))
    fixed = Source(raw, raw, ZERO)
    macro = (1, -1, -1)
    separate = dict(codes=("0", "100", "101"), d=macro, first_nonpositive=fixed.reversal(macro),
                    radius=F(1, 8), proof=fixed.minimize(macro, F(1, 8)))
    return dict(codes=CODES, batches=BATCHES, terminal=direct, primitive=primitive,
                fixed_coverage_example=separate,
                adaptive_counterexample=dict(before=g, after=h, likelihood=g, proof=edge),
                omega=omega, cases=cases, marginal_B_before=marginal("", "B"),
                marginal_B_after=marginal("A", "B"), coin_interaction=expected,
                radius=r, interactions=edges, likelihood=HINT, policies=scores,
                costs=dict(common_observation=2, decision_slots=4, replay=0),
                posterior_hint=posterior_interval(src, delta, HINT, F(1, 32)),
                posterior_other=posterior_interval(src, delta, tuple(ONE-x for x in HINT),
                                                    F(1, 32)))
