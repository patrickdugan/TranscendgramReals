"""Exact Omega/zeta finite support, with a two-state sequential minimax experiment."""
from fractions import Fraction as F
from math import comb
from collections import defaultdict
from omega_bounds import require


def normalize(weights):
    total = sum(weights.values())
    return {k: F(w, total) for k, w in weights.items()}


def prior(programs, zeta=False, mean=True):
    """Programs are verified (code, semantic label) pairs. Collapse identical codes."""
    unique = {}
    for p, label in programs:
        require(set(p) <= {"0", "1"} and unique.setdefault(p, label) == label, "invalid code")
    order = sorted(unique)
    require(order and not any(b.startswith(a) for a, b in zip(order, order[1:])), "bad support")
    classes = defaultdict(list)
    for p, s in unique.items():
        classes[s].append(F(1, int("1"+p, 2) if zeta else 2**len(p)))
    return normalize({s: sum(w)/(len(w) if mean else 1) for s, w in classes.items()})


def box(p, ratio, tv):
    """Sharp event band under a multiplicative box, then free TV."""
    require(0 <= p <= 1 and ratio >= 1 and 0 <= tv <= 1, "bad ambiguity set")
    p, ratio, tv = F(p), F(ratio), F(tv)
    return max(F(0), p/(p+ratio*(1-p))-tv), min(F(1), p*ratio/(1-p+p*ratio)+tv)


def payoff(n, noise, policy):
    """Expected correct assignments under each fixed latent need, A then C."""
    scores = [F(0), F(0)]
    for (i, j), choose in policy.items():
        for state, prob in enumerate((noise, 1-noise)):
            mass = comb(i, j)*prob**j*(1-prob)**(i-j)
            scores[state] += mass*(choose if state else 1-choose)/n
    return scores


def minimax(n, low, high, noise):
    """The minimax rule for an action-independent binary sensor with known crossover."""
    require(1 <= n and 0 <= low <= high <= 1 and 0 < noise <= F(1, 2), "invalid fixture")
    p = max(low, min(high, F(1, 2)))
    policy = {}
    for i in range(n):
        for j in range(i+1):
            odds = p*(1-noise)**j*noise**(i-j)-(1-p)*noise**j*(1-noise)**(i-j)
            policy[i, j] = F(1, 2) if not odds else F(int(odds > 0))
    a, c = payoff(n, noise, policy)
    lower = min((1-v)*a+v*c for v in (low, high))
    require(lower == (1-p)*a+p*c, "no saddle")
    return dict(low=low, high=high, least_favorable=p, crossover=noise, value=lower,
                state_values=[a, c],
                chance_compound=[[policy[i, j] for j in range(i+1)] for i in range(n)])


def fixtures():
    # The output labels are verified by a literal two-state lookup, 0* -> C and 1* -> A.
    def compile_codes(words):
        return [(p, "A" if p[0] == "1" else "C") for p in words]
    base = ["0000", "00010", "1110", "1111"]
    arms = [base, base+["1101"], ["00000", *base[1:]], base+["0011"]]
    table = [{kind: prior(compile_codes(v), z, mean)["C"] for kind, z, mean in
              (("omega", False, True), ("zeta", True, True), ("sum", False, False))}
             for v in arms]
    require(table[0]["omega"] < F(1, 2) < table[0]["zeta"], "missing reversal")
    points = [x[k] for x in table for k in ("omega", "zeta")]
    lo, hi = min(points)-F(1, 32), max(points)+F(1, 32)
    require(0 < lo < hi < 1, "bad TV")
    outcomes = {}
    for e in (F(1, 10), F(1, 4), F(1, 2)):
        solved = minimax(5, lo, hi, e)
        # Even the deterministic controller with a primitive first action can use the last bit.
        # Conditional on j positive bits, the last one was positive with probability j/i.
        follow = {(i, j): F(j, i) if i else F(0) for i in range(5) for j in range(i+1)}
        a, c = payoff(5, e, follow)
        solved.update(balanced=F(1, 2), static_omega=1-hi, primitive=1-hi,
                      static_zeta=lo, last_bit=(1-hi)*a+hi*c)
        outcomes[str(e)] = solved
    return dict(programs=arms, compound_probability=table, tv=F(1, 32), games=outcomes,
                anchor_case=minimax(5, F(1, 20), F(1, 10), F(1, 2)),
                compound_case=minimax(5, F(9, 10), F(19, 20), F(1, 2)))
