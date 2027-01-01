"""OMEGA-10. Draw, leak and replay with an explicit causal transcript."""

from fractions import Fraction as F
from functools import lru_cache

from omega_allocation import Block, Schedule, TOL, account, atoms, certify, solve
from omega_bounds import require
from omega_channel import (blend, canonical_response, images, lookup, pick,
                           respond_to_signal, test_permutation)
from omega_leakage import SPECIAL, draw
from omega_leakage_proof import LIMIT, language, transport
from omega_rate import distribution
from omega_signal_game import symmetries
from omega_transfer import RADIUS


def emit(block, pooled, policy, ids, rng):
    """Only this channel reads the input. Hide its private bucket and randomness."""
    part = policy[pick(tuple(F(p["weight"]) for p in policy), rng)]
    index = part["atom"]
    atom = atoms(block, pooled)[index]
    if block.layout == "ring":
        return index, rng.randrange(2)
    ids = tuple(sorted(ids))
    orders = canonical_response(block.family, atom.radius, atom.mode)[2]
    order = orders[lookup()[ids][0]]
    n = len(order)//5
    j = pick(distribution(part["tickets"]), rng)
    bucket = set(order[j*n:(j+1)*n])
    possible = [i for i, k in enumerate(images(ids)) if k in bucket]
    require(len(possible) == 48, "invalid relabeling channel")
    return index, possible[rng.randrange(48)]


@lru_cache(2048)
def answer(block, pooled, signal):
    """Recover a comparator and the whole law without access to the draw."""
    index, label = signal
    a = atoms(block, pooled)[index]
    if block.layout == "individual":
        return respond_to_signal(block.family, a.radius, (a.mode, label))
    p = language(block.family, 0, ring=True)[2]
    q = blend(transport(p, range(40, 60), LIMIT), p, a.radius/LIMIT)
    g = symmetries("ring")[label]
    ids = tuple(sorted(g.index(i) for i in (0, 1, 2)))
    mapping = tuple(i+offset for offset in (0, 5, 10) for i in g[:5])
    return ids, tuple(q[i] for i in test_permutation(mapping))


def play(schedule, proof, rng):
    """One path from the saddle strategies. None means no further disclosure."""
    certify(schedule, proof)
    for b in schedule.blocks:
        ids, _ = draw(b.layout, rng)
        policy = proof["channel"][schedule.groups.index(b)]
        signal = emit(b, schedule.pooled, policy, ids, rng)
        comparator, law = answer(b, schedule.pooled, signal)
        for j in range(b.length):
            yield ids, signal if not j else None, comparator, law


# A genuine signal-dependent allocation. Both branches spend at most three bits.
STAGE = Block(SPECIAL, RADIUS)
RATES = (F(1), F(1, 4), F(7, 4))


def branches(signal):
    return (1, 2) if symmetries("individual")[signal[1]][0] % 5 < 2 else (2, 1)


def branch_probabilities(policy):
    """Probability of branch (1,2) for each possible first omission."""
    # Split on the publicly observable relabeling of column 0.
    out = []
    for omitted in range(5):
        ids = tuple(10+i for i in range(5) if i != omitted)
        prob = F(0)
        for item in policy:
            atom = atoms(STAGE, False)[item["atom"]]
            order = canonical_response(SPECIAL, RADIUS, atom.mode)[2][-1]
            p = distribution(item["tickets"])
            for label, image in enumerate(images(ids)):
                if branches((item["atom"], label)) == (1, 2):
                    prob += F(item["weight"])*p[order.index(image)]/48
        out.append(prob)
    require(min(out) < max(out), "branch independent of the first omission")
    return out


def adaptive_play(channels, rng):
    order = [0]
    for j in range(3):
        ids, _ = draw("individual", rng)
        signal = emit(STAGE, False, channels[order[j]], ids, rng)
        yield ids, signal, *answer(STAGE, False, signal)
        if not j:
            order.extend(branches(signal))


def check_adaptive(proof, games):
    s = Schedule([STAGE]*3, 3)
    low, _ = certify(s, proof)
    channels = []
    ceiling = F(0)
    for rate, game in zip(RATES, games, strict=True):
        one = Schedule([STAGE], rate)
        _, top = certify(one, game)
        policy = game["channel"][0]
        require(account(one, [policy])[0][0] <= rate, "adaptive rate exhausted")
        channels.append(policy)
        ceiling += top/3
    require(sum(RATES) == 3 and low <= ceiling <= low+TOL, "adaptive plan suboptimal")
    return dict(lower=low, upper=ceiling, branch_probabilities=branch_probabilities(channels[0]))


def adaptive_witness():
    proof = solve(Schedule([STAGE]*3, 3))["proof"]
    games = [solve(Schedule([STAGE], rate))["proof"] for rate in RATES]
    return dict(proof=proof, games=games, **check_adaptive(proof, games))
