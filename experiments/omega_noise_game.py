"""TGR-OMEGA-12. Private binary outcomes and certified controller bounds."""

from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache

from omega_bounds import rational, require
from omega_channel import pick
from omega_leakage import draw
from omega_leakage_proof import GAMES, MODES, actions, primary, FOLLOW
from omega_phase import deployment
from omega_rate import log2_bounds
from omega_stop_witness import EPS, power_upper
from omega_stopping import LIMIT, P, Q, UNEDITED, check_lift, log_interval


@dataclass(frozen=True)
class Game:
    name: str
    n: int
    radius: F        # pointwise cap
    flip: F          # independent bit flip after sampling a single task
    idle: F = F(0)   # N*(1 - mean TV/cap), zero for fixed caps

    def __post_init__(self):
        require(self.name in UNEDITED and self.n in (3, 4), "unsupported binary game")
        require(0 < rational(self.radius) <= LIMIT and 0 <= rational(self.flip) <= F(1, 2),
                "invalid cap or binary channel")
        require(0 <= rational(self.idle) < 1 and (not self.idle or self.radius == LIMIT),
                "invalid pooled game")

    @property
    def mean(self):
        return self.radius*(1-self.idle/self.n)

    @property
    def floor(self):
        return MODES[self.name][0].base-2*self.mean

    @property
    def passes(self):
        h = MODES[self.name][0].base+F(1, 10)
        return tuple(self.flip+(1-2*self.flip)*v for v in (h-self.radius, h))


@lru_cache(None)
def verify_tasks(name):
    """Joint gap and binary success domination, including all nominal mixtures."""
    check_lift(name)
    f = GAMES[name]
    require(not f.shorten and not f.extend, "need unedited references")
    rows = []
    for head in f.headers:
        law = deployment(f.realize(head, [0]*15), FOLLOW)

        def success(a):
            return sum(x for j, x in enumerate(law) if a.solved >> j & 1)

        vals = [success(a) for a in actions("individual")[-1]]
        best = max(map(success, primary("individual").values()))
        require(best == F(1, 10) and min(vals) == max(vals) and
                vals[0] >= best+MODES[name][0].base, "nominal score bound")
        rows.append((head, vals[0], best))
    require(min(h for _, h, _ in rows) == F(1, 10)+MODES[name][0].base, "missing endpoint")
    return rows


def policy(proof):
    base, extra = F(proof["base"]), F(proof["extra"])
    require(0 <= base <= base+extra <= 1, "invalid keep probabilities")
    return base, extra


def sample_bit(records, law, flip, rng):
    """Evaluator side only. Send just the resulting boolean to the selector."""
    require(0 <= rational(flip) <= F(1, 2), "invalid crossover probability")
    law = tuple(map(rational, law))
    require(len(law) == 100 and min(law) >= 0 and sum(law) == 1, "bad deployment law")
    action = next(a for a in actions("individual")[-1] if a.ids == records)
    passed = bool((action.solved >> pick(law, rng)) & 1)
    return passed ^ (rng.randrange(flip.denominator) < flip.numerator)


class BinarySelector:
    """One public restart. The only input after each use is the private pass bit."""

    def __init__(self, n, proof, rng):
        require(n in (3, 4), "need three or four uses")
        self.base, self.extra = policy(proof)
        self.n, self.rng = n, rng
        self.clean, self.used = True, False
        self.records = draw("individual", rng)[0]

    def observe(self, passed):
        require(self.n and type(passed) is bool, "need a live use and a binary outcome")
        self.clean &= passed
        self.n -= 1
        restart = False
        if self.n == 2:
            prob = self.base+self.extra*self.clean
            restart = self.rng.randrange(prob.denominator) >= prob.numerator
        elif self.n == 1:
            restart = not self.used
        if restart:
            self.used = True
            self.records = draw("individual", self.rng)[0]
        if not self.n:
            self.records = None
        return restart


def pwr(x, u):
    """Rational enclosure of x**u. Integer log checks validate the proposals."""
    if not u:
        return F(1), F(1)
    if u == 1:
        return x, x
    a, b = log_interval(x)
    return power_upper(a*u)-EPS, power_upper(b*u)


def achieved(g, bits, proof):
    """Evaluate the policy on the entire adversarial family at one dual price."""
    base, extra = policy(proof)
    x = F(proof["x"])
    require(0 < x < 1, "bad information price")
    t0, t1 = (-v for v in reversed(log_interval(x)))
    h = g.n-2
    p1, p2 = P+Q*x, P+Q*x*x
    b0, b1 = g.passes
    u, v = base+extra*b0**h, base+extra*b1**h
    if h == 2:
        # Mixed partial of the two-score risk is nonnegative.
        separation = -log2_bounds(p1)[1] if g.idle else t0
        margin = separation-t1*extra*g.radius
        require(margin > 0 and F(69, 100)*margin**2 >= t1*extra*g.radius**2,
                "mixed partial needs a smaller step")
    low0, high0 = pwr(p1/p2, u)
    _, high1 = pwr(x*p1/p2, v)
    require(u*low0 >= v*x**(h-1)*high1, "unaligned continuation")
    risk = P*high0+Q*x**h*high1
    if g.idle:
        # The entire zero-shift response has a single common outcome rate.
        neutral = p1**h*pwr(p1*p1/p2, v)[1]
        require(neutral <= risk, "zero-shift response is active")
    num = -log_interval(p2*risk)[1]+g.idle*log2_bounds(p1)[0]-bits
    require(num > 0, "unhelpful price")
    return num/t1
