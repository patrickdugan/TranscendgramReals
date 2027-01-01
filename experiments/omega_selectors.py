"""Equal-cost, two-quota CPU selectors. Floats propose, integers score."""

from dataclasses import dataclass
from math import exp, fsum, lcm, sqrt
from random import Random

from omega_fixture import BLOCKS

RESTARTS, STEPS = 2, 48


@dataclass(frozen=True)
class Quadratic:
    scale: int
    linear: tuple
    overlaps: tuple

    def value(self, ids):
        chosen = set(ids)
        return sum(self.linear[i] for i in ids) - sum(
            w for i, j, w in self.overlaps if i in chosen and j in chosen)

    def gradient(self, probabilities):
        g = list(self.linear)
        for i, j, w in self.overlaps:
            g[i] -= w * probabilities[j]
            g[j] -= w * probabilities[i]
        return g


def compile_qubo(rows, weights):
    """Reward for the OR of two witnesses is exactly w*(x+y-xy)."""
    scale = lcm(*(w.denominator for w in weights))
    linear = [0] * len(rows)
    overlaps = []
    for c, weight in enumerate(weights):
        witnesses = [i for i, row in enumerate(rows) if c in row]
        if len(witnesses) > 2:
            raise ValueError("coverage needs higher order terms or auxiliary bits")
        w = int(weight * scale)
        for i in witnesses:
            linear[i] += w
        if len(witnesses) == 2:
            overlaps.append((*witnesses, w))
    return Quadratic(scale, tuple(linear), tuple(overlaps))


def random_selection(rng):
    return tuple(sorted(i for group, k in BLOCKS for i in rng.sample(group, k)))


def anneal(q, seed):
    """Metropolis search over feasible swaps on the binary quadratic reward."""
    rng = Random(seed)
    for _ in range(RESTARTS):
        state = random_selection(rng)
        current = q.value(state)
        yield state
        for step in range(1, STEPS):
            group, _ = rng.choice(BLOCKS)
            old = rng.choice([i for i in group if i in state])
            new = rng.choice([i for i in group if i not in state])
            proposal = tuple(sorted(set(state) - {old} | {new}))
            value = q.value(proposal)
            yield proposal
            temperature = max(1, max(q.linear)) * 0.001 ** (step / (STEPS - 1))
            if value >= current or rng.random() < exp((value - current) / temperature):
                state, current = proposal, value


def sigmoid(x):
    return 1 / (1 + exp(-x))


def retract(logits):
    """Constant costs cancel. Enforce sum of probabilities = quota in each block."""
    for group, k in BLOCKS:
        lo = -max(logits[i] for i in group) - 32
        hi = -min(logits[i] for i in group) + 32
        for _ in range(48):
            mid = (lo + hi) / 2
            if fsum(sigmoid(logits[i] + mid) for i in group) < k:
                lo = mid
            else:
                hi = mid
        for i in group:
            logits[i] += (lo + hi) / 2
    probs = list(map(sigmoid, logits))
    if any(abs(fsum(probs[i] for i in group) - k) > 1e-10 for group, k in BLOCKS):
        raise ArithmeticError("retraction drift")
    return probs


def project(vector, normal):
    for group, _ in BLOCKS:
        dot = fsum(vector[i] * normal[i] for i in group)
        norm2 = fsum(normal[i] ** 2 for i in group)
        for i in group:
            vector[i] -= normal[i] * (dot / norm2)


def rco(q, seed):
    """RCO specialization with the exact multilinear gradient and top-k rounding."""
    rng = Random(seed)
    n = len(q.linear)
    for _ in range(RESTARTS):
        logits = [rng.gauss(0, 0.35) for _ in range(n)]
        p = retract(logits)
        m, v = [0.] * n, [0.] * n
        for t in range(1, STEPS + 1):
            normal = [x * (1 - x) for x in p]
            grad = [a * b / q.scale for a, b in zip(q.gradient(p), normal)]
            project(grad, normal)
            for i, g in enumerate(grad):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                logits[i] += 0.2 * (m[i] / (1 - 0.9**t)) / (sqrt(v[i] / (1 - 0.999**t)) + 1e-10)
            p = retract(logits)
            project(m, [x * (1 - x) for x in p])  # transport first moment
            yield tuple(sorted(i for group, k in BLOCKS
                               for i in sorted(group, key=p.__getitem__, reverse=True)[:k]))


def best(q, proposals):
    # Lexicographically smallest record tuple wins ties, independent of evaluation.
    return min(proposals, key=lambda ids: (-q.value(ids), ids))
