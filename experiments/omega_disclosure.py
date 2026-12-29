"""OMEGA-08. Exact erasure frontier and sampling a certified semantic selector."""

from fractions import Fraction as F
from math import lcm

from omega_bounds import rational, require
from omega_decision import targeted
from omega_recode import selected
from omega_reference import compile_prior
from omega_signal_game import actions, disclosure


def line(result, reveal):
    return (1-reveal)*result["hidden"]+reveal*result["public"]


def frontier(layout, family, rho):
    """All erasure probabilities. Each knot has both a strategy and a dual."""
    points = {}

    def solve(t):
        if t not in points:
            points[t] = disclosure(layout, 0, family, rho, t)
        return points[t]

    def refine(a, b):
        l, r = solve(a), solve(b)
        # A fixed policy has an affine payoff. If tight at both ends
        # it matches the convex upper chord on this entire interval.
        if line(l, b) == r["value"] or line(r, a) == l["value"]:
            return
        d0 = l["hidden"]-r["hidden"]
        d1 = r["public"]-l["public"]
        t = d0/(d0+d1)
        require(a < t < b, "crossing outside interval")
        mid = solve(t)
        require(mid["value"] >= line(l, t) == line(r, t), "inconsistent erasure game")
        if mid["value"] > line(l, t):
            refine(a, t)
            refine(t, b)

    refine(F(0), F(1))
    knots = sorted(points)
    # Retain just the corners and endpoints, with a common attaining policy
    # for each open interval (including policies discovered between corners).
    segments = []
    for a, b in zip(knots, knots[1:]):
        row = next(x for x in points.values() if
                   line(x, a) == points[a]["value"] and line(x, b) == points[b]["value"])
        require(row["hidden"] >= row["public"], "more disclosure helped")
        if segments and segments[-1][2]["mix"] == row["mix"]:
            segments[-1] = (segments[-1][0], b, row)
        else:
            segments.append((a, b, row))
    return points, segments


def select(layout, mix, rng, prior=None):
    """Draw an orbit then a record set using exact integer tickets.

    A positive prior exposes its support. Equal-support record ties are
    resolved to the drawn IDs, which matters for the disclosure channel.
    """
    blocks = actions(layout)
    weights = tuple(map(rational, mix))
    require(len(weights) == len(blocks) and sum(weights) == 1 and min(weights) >= 0,
            "bad policy")
    if prior is not None:
        winners = set(selected(layout, prior))
        require(all(a in winners for block, p in zip(blocks, weights) if p for a in block),
                "policy is not supported by prior")
    total = lcm(*(p.denominator for p in weights))
    ticket = rng.randrange(total)
    for block, p in zip(blocks, weights):
        ticket -= int(total*p)
        if ticket < 0:
            a = block[rng.randrange(len(block))]
            return a.ids, compile_prior(targeted(layout, a) if prior is None else prior)
    raise ValueError("ticket out of range")
