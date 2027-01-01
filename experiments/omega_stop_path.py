"""An explicit matched transcript for OMEGA-11's two-level stopping rule."""

from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations

from omega_bounds import require
from omega_channel import pick, respond_to_signal
from omega_signal_game import symmetries
from omega_stopping import P, Q, UNEDITED, compare_coin, log_interval, moment
from omega_leakage_proof import LIMIT, MODES

TRIPLES = tuple(combinations(range(5), 3))


@lru_cache(4096)
def state(n, k, x):
    """Leading and trailing coordinates and mean of the continuation vector."""
    if not n:
        return F(1), F(1), F(1)
    k = min(n, k)
    if k == 1:
        return F(1), x**n, P+Q*x**n
    top = state(n-1, k-1, x)[2]
    a, _, c = state(n-1, k, x)
    require(c <= top <= a, "cannot redistribute the continuation weights")
    bottom = x*(c-P*top)/Q
    return top, bottom, P*top+Q*bottom


def posterior(n, k, x):
    a, b, c = state(n, k, x)
    return a/(5*c), b/(5*c)


def chance(n, k, x, bad_prior):
    """Fraction assigned to the previous triple in addition to uniform relabeling."""
    hi, lo = posterior(n, k, x)
    require(lo < hi and F(1, 5) <= bad_prior <= hi, "bad posterior transition")
    return (bad_prior-F(1, 5))/(hi-F(1, 5))


def information_bounds(a, b):
    halves = [log_interval(5*x) if x else (0, 0) for x in (a, b)]
    return tuple(3*a*halves[0][j]+2*b*halves[1][j] for j in (0, 1))


def transcript(n, k, x):
    """Exact mean favorable scores and outward bounds for all conditional MI charges."""
    require(0 < x < 1 and 1 <= k <= n, "interior game required")

    @lru_cache(None)
    def fresh(i, j):
        j = min(i, j)
        a, b = posterior(i, j, x)
        info1, info2 = information_bounds(a, b)
        if j == 1:
            return 2*i*b, info1, info2, F(1)
        if j == i:
            # Spend all remaining draws, even at a favorable outcome.
            return 2*i*b, i*info1, i*info2, F(i)
        keep = 3*a*x+2*b
        high, low = a*x/keep, b/keep
        require(3*high+2*low == 1, "retained prior not normalized")
        chance(i-1, j, x, high)
        jl, ju = information_bounds(high, low)
        carried, left, right, draws = fresh(i-1, j)
        other, lo, hi, count = fresh(i-1, j-1)
        return (2*b+keep*carried+(1-keep)*other,
                info1+keep*(left-ju)+(1-keep)*lo,
                info2+keep*(right-jl)+(1-keep)*hi,
                keep*draws+(1-keep)*(1+count))

    utility, lower, upper, refreshes = fresh(n, k)
    c, elasticity = moment(n, k, x)
    require(state(n, k, x)[2] == c and utility == elasticity, "transcript score mismatch")
    require(1 <= refreshes <= k, "draw budget mismatch")
    return dict(expected_draws=refreshes, score=utility, bits=(lower, upper))


@lru_cache(None)
def label(triple):
    return next(i for i, g in enumerate(symmetries("individual"))
                if tuple(j for j in range(5) if g[j] % 5 < 3) == triple)


def play(name, rho, n, k, x, rng):
    """Generate a path. The mechanism reads the private draw, the responder sees a triple.

    The scheduler uses only its own gap and an independent coin. If one draw
    remains the response repeats without further messages.
    """
    require(name in UNEDITED and 0 < rho <= LIMIT and 0 < x < 1, "interior game required")
    floor = MODES[name][0].base-2*rho
    old, prior, omitted = None, F(1, 5), rng.randrange(5)
    while n:
        k = min(k, n)
        a, b = posterior(n, k, x)
        w = chance(n, k, x, prior)
        marginal = [(1-w)/10+w*(triple == old) for triple in TRIPLES]
        joint = [p*(a if omitted in triple else b) for p, triple in zip(marginal, TRIPLES)]
        denom = prior if old is None or omitted in old else (1-3*prior)/2
        require(sum(joint) == denom, "Bayes normalization")
        triple = TRIPLES[pick(tuple(v/denom for v in joint), rng)]
        comparator, law = respond_to_signal(name, rho, (0, label(triple)))
        ids = tuple(10+i for i in range(5) if i != omitted)
        score = floor if omitted in triple else floor+rho
        if k == 1:
            for j in range(n):
                yield ids, triple if not j else None, comparator, law, False
            return
        restart = k == n or compare_coin(x, score, floor, rho, rng)
        yield ids, triple, comparator, law, restart
        if restart:
            k -= 1
            old, prior, omitted = None, F(1, 5), rng.randrange(5)
        else:
            old, prior = triple, a*x/(3*a*x+2*b)
        n -= 1
