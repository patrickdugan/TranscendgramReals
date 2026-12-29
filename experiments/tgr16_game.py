"""Sharp within-length allocation game with a bounded calibration error."""
from fractions import Fraction as F
from itertools import accumulate
from omega_bounds import require


def center(x):
    avg = sum(x, F(0))/len(x)
    return [v-avg for v in x]


def tie_mean(x, labels):
    """Average over permutations that preserve the sorted signal tiers."""
    out = []
    i = 0
    while i < len(x):
        j = i+1
        while j < len(x) and labels[i] == labels[j]:
            j += 1
        out.extend([sum(x[i:j], F(0))/(j-i)]*(j-i))
        i = j
    return out


def dot(x, y):
    return sum((a*b for a, b in zip(x, y, strict=True)), F(0))


def lower(x, lo, hi):
    return sum((v*(l if v > 0 else h) for v, l, h in zip(x, lo, hi, strict=True)), F(0))


def certify(weights, signal, radius, result):
    """Check membership by majorization and a matching feasible upper adversary."""
    d = center(sorted(weights, reverse=True))
    x = result["policy"]
    v = result["value"]
    u = result["adversary"]
    require(len(x) == len(d) == len(u) == len(signal) and sum(x) == 0, "bad policy")
    require(all(a <= b for a, b in zip(accumulate(sorted(x, reverse=True)), accumulate(d))),
            "policy outside permutation hull")
    lo = [max(F(0), g-radius) for g in signal]
    hi = [min(F(1), g+radius) for g in signal]
    require(all(a <= z <= b for a, z, b in zip(lo, u, hi)), "bad calibration witness")
    require(lower(x, lo, hi) == v == dot(d, sorted(u, reverse=True)), "duality gap")
    require(v >= 0, "uniform mean always feasible")


def game(weights, signal, radius):
    """Maximize expected gain over uniform within a block. Nature sees the mixture."""
    require(len(weights) == len(signal) > 0 and 0 <= radius <= 1 and
            all(0 <= g <= 1 for g in signal) and min(weights) >= 0 and sum(weights) > 0,
            "bad block")
    order = sorted(range(len(signal)), key=signal.__getitem__, reverse=True)
    g = [F(signal[i]) for i in order]
    lo = [max(F(0), a-radius) for a in g]
    hi = [min(F(1), a+radius) for a in g]
    d = center(sorted(map(F, weights), reverse=True))
    prefix = list(accumulate(d, initial=F(0)))
    caps = sorted(set(prefix))

    def policy(h):
        curve = [min(h, v) for v in prefix]
        return [b-a for a, b in zip(curve, curve[1:])]

    def value(j):
        return lower(policy(caps[j]), lo, hi)

    # The objective is concave piecewise linear. Take the smallest maximizing cap.
    left, right = 0, len(caps)-1
    while left < right:
        j = (left+right)//2
        if value(j) < value(j+1):
            left = j+1
        else:
            right = j
    cap = caps[left]
    x = tie_mean(policy(cap), g)
    # The minimizer is a common level clipped to each interval. Its cost is
    # piecewise linear, with possible minima at the interval endpoints.
    def clipped(t):
        return [max(a, min(t, b)) for a, b in zip(lo, hi)]
    level = min(sorted(set(lo+hi)), key=lambda t: dot(d, clipped(t)))
    u = clipped(level)
    inverse = sorted(range(len(order)), key=order.__getitem__)

    def original(y):
        return [y[i] for i in inverse]

    result = dict(value=lower(x, lo, hi), cap=cap, level=level, policy=original(x),
                  adversary=original(u), pure_value=lower(d, lo, hi),
                  tier_value=lower(tie_mean(d, g), lo, hi))
    certify(weights, signal, radius, result)
    require((result["value"] > 0) == (max(d) > 0 and g[0]-g[-1] > 2*radius),
            "strictness criterion")
    return result
