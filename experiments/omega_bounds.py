"""Sharp lower expectations for conditional prefix distributions. Rationals only."""

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import combinations

ZERO, ONE = F(0), F(1)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rational(x):
    require(type(x) in (int, F), "exact integer or Fraction required")
    return F(x)


def dot(x, y):
    return sum((a * b for a, b in zip(x, y, strict=True)), ZERO)


def tv(p, q):
    return sum((abs(x - y) for x, y in zip(p, q, strict=True)), ZERO) / 2


@dataclass(frozen=True)
class Source:
    """Raw mass l <= m <= u, sum(m-l) <= pending. Normalize only after completion."""
    lower: tuple
    upper: tuple
    pending: F
    atom: F | None = None

    def __post_init__(self):
        lo, hi = tuple(map(rational, self.lower)), tuple(map(rational, self.upper))
        e = rational(self.pending)
        require(len(lo) == len(hi) and all(0 <= a <= b <= 1 for a, b in zip(lo, hi)),
                "invalid class intervals")
        require(e >= 0 and 0 < sum(lo) <= 1 - e, "invalid verified or unresolved mass")
        if self.atom is not None:
            unit = rational(self.atom)
            require(unit > 0 and e % unit == 0 and all((b - a) % unit == 0
                    for a, b in zip(lo, hi)), "nonintegral unresolved atoms")

    @property
    def total(self):
        return sum(self.lower, ZERO)

    @property
    def limit(self):
        return min(self.total + self.pending, sum(self.upper, ZERO))

    def parameters(self, advantages, radius):
        d, r = tuple(map(rational, advantages)), rational(radius)
        require(len(d) == len(self.lower) and 0 <= r <= 1, "invalid dimension or TV radius")
        order = sorted(range(len(d)), key=d.__getitem__)
        return d, r, order

    def cuts(self, d, r, order):
        """Each positive cost gap times max of three lines in y = 1 / total."""
        left = cap = ZERO
        total = self.total
        for i, j in zip(order, order[1:]):
            left += self.lower[i]
            cap += self.upper[i]
            if d[j] > d[i]:
                yield d[j] - d[i], ((ZERO, ZERO), (-cap, 1 - r), (total - left, -r))

    def fill(self, order, z):
        extra = z - self.total
        raw = list(self.lower)
        for i in order:
            x = min(extra, self.upper[i] - raw[i])
            raw[i] += x
            extra -= x
        return tuple(raw)

    def witness(self, d, r, order, z):
        raw = self.fill(order, z)
        q = [x / z for x in raw]
        left = r
        for i in reversed(order[1:]):
            x = min(left, q[i])
            q[i] -= x
            q[order[0]] += x
            left -= x
        return dict(raw=raw, deployment=tuple(q), value=dot(q, d))

    def minimize(self, advantages, radius=ZERO):
        d, r, order = self.parameters(advantages, radius)
        cuts = list(self.cuts(d, r, order))
        a, b = 1 / self.limit, 1 / self.total
        candidates = {a, b}
        for _, lines in cuts:
            for (s, c), (t, e) in combinations(lines, 2):
                if s != t:
                    y = (e - c) / (s - t)
                    if a <= y <= b:
                        candidates.add(y)

        def objective(y):
            return min(d) + sum(g * max(s*y+c for s, c in lines) for g, lines in cuts)

        y = min(candidates, key=lambda x: (objective(x), x))
        # A convex combination of active left/right lines supports the minimum.
        active = []
        for _, lines in cuts:
            top = max(s*y+c for s, c in lines)
            active.append(sorted((s, k) for k, (s, c) in enumerate(lines) if s*y+c == top))
        low = sum((g * v[0][0] for (g, _), v in zip(cuts, active)), ZERO)
        high = sum((g * v[-1][0] for (g, _), v in zip(cuts, active)), ZERO)
        mix = ZERO if high == low or y == b else ONE if y == a else -low / (high - low)
        dual = []
        for v in active:
            weights = [ZERO] * 3
            weights[v[0][1]] += 1 - mix
            weights[v[-1][1]] += mix
            dual.append(tuple(weights))
        relaxed = self.witness(d, r, order, 1 / y)
        if self.atom is None:
            result = relaxed
        else:
            result = min((self.witness(d, r, order, z) for z in self.neighbors(1 / y)),
                         key=lambda w: w["value"])
        certificate = dict(relaxed=relaxed, dual=tuple(dual), result=result)
        self.check(d, r, certificate)
        return certificate

    def neighbors(self, z):
        k = (z - self.total) // self.atom
        below = self.total + k * self.atom
        return (below,) if below == z else (below, below + self.atom)

    def check(self, advantages, radius, cert):
        """Feasibility plus a global affine minorant. No search for a minimizing y."""
        d, r, order = self.parameters(advantages, radius)
        cuts = list(self.cuts(d, r, order))
        for key in ("relaxed", "result"):
            w = cert[key]
            raw, q = tuple(map(rational, w["raw"])), tuple(map(rational, w["deployment"]))
            z = sum(raw, ZERO)
            require(len(raw) == len(q) == len(d) and z <= self.limit and
                    all(l <= x <= u for l, x, u in zip(self.lower, raw, self.upper)), "source")
            if key == "result" and self.atom is not None:
                require(all((x-l) % self.atom == 0 for l, x in zip(self.lower, raw)), "atom")
            require(min(q) >= 0 and sum(q) == 1 and tv([x / z for x in raw], q) <= r,
                    "deployment")
            require(rational(w["value"]) == dot(d, q), "primal payoff")
        slope, intercept = ZERO, min(d)
        for weights, (gap, lines) in zip(cert["dual"], cuts, strict=True):
            v = tuple(map(rational, weights))
            require(len(v) == 3 and sum(v) == 1 and min(v) >= 0, "dual simplex")
            slope += gap * dot(v, [s for s, _ in lines])
            intercept += gap * dot(v, [c for _, c in lines])
        bound = intercept + min(slope / self.total, slope / self.limit)
        require(bound == cert["relaxed"]["value"], "primal-dual mismatch")
        if self.atom is not None:
            # Convexity leaves only the adjacent attainable totals. At fixed
            # total the three-line lower bound is simultaneously attainable.
            z0 = sum(cert["relaxed"]["raw"])
            bound = min(min(d) + sum(g * max(s/z+c for s, c in lines)
                                    for g, lines in cuts) for z in self.neighbors(z0))
        require(bound == cert["result"]["value"], "incorrect sharp bound")
        return bound

    def lower_value(self, d, radius=ZERO):
        return self.minimize(d, radius)["result"]["value"]

    def interval(self, d, radius=ZERO):
        d = tuple(d)
        return self.lower_value(d, radius), -self.lower_value([-x for x in d], radius)

    def reversal(self, advantages):
        """Small-instance minimum TV to make the advantage nonpositive, or None."""
        d, _, order = self.parameters(advantages, ZERO)
        require(self.atom is not None or self.total == self.limit, "need a finite mass grid")
        if min(d) > 0:
            return None
        best = ONE
        unit = self.atom or ONE
        for k in range(1 + (self.limit - self.total) // unit):
            z = self.total + k * unit
            p = [x / z for x in self.fill(order, z)]
            value, cost = dot(p, d), ZERO
            for i in reversed(order):
                if value <= 0 or d[i] == min(d):
                    break
                delta = d[i] - min(d)
                step = min(p[i], value / delta)
                cost += step
                value -= step * delta
            best = min(best, cost)
        return best

    def conditional(self, advantages, likelihood, radius=ZERO):
        """Exact fractional optimization under one common pre-observation law."""
        d, r, _ = self.parameters(advantages, radius)
        h = tuple(map(rational, likelihood))
        require(len(h) == len(d) and all(0 <= x <= 1 for x in h), "invalid likelihood")
        require(self.lower_value(h, r) > 0, "history can have probability zero")
        v = max(d)
        while True:
            transformed = [x * (a - v) for x, a in zip(h, d)]
            proof = self.minimize(transformed, r)
            if proof["result"]["value"] == 0:
                return v, proof
            q = proof["result"]["deployment"]
            post = [x * y for x, y in zip(h, q)]
            nxt = dot(post, d) / sum(post)
            require(nxt < v, "ratio iteration did not descend")
            v = nxt
