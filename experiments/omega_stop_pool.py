"""OMEGA-11. Matched interior pooled-TV certificates, three uses and two draws."""

from fractions import Fraction as F

from omega_bounds import require
from omega_stopping import LIMIT, P, Q, WIDTH, log_interval, moment

M = F(1, 8)
POOLED = LIMIT*(1-M/3)
ALLOWANCES = (F(1, 4), F(1, 2), F(3, 4))


def joint_price(x):
    c, e = moment(3, 2, x)
    z = P+Q*x
    slope = e-M*Q*x/z
    a, b = log_interval(c)
    u, v = log_interval(z)
    low, high = a-M*v, b-M*u
    lo, hi = log_interval(x)
    require(slope > 0 and M <= x < 1, "outside supporting interval")
    return slope*lo-high, slope*hi-low, slope, high


def joint_bound(bits, proof):
    require(bits in ALLOWANCES, "unsupported pooled allowance")
    a, b = F(proof["left"]), F(proof["right"])
    require(M <= a < b < 1, "bad pooled price bracket")
    require(joint_price(a)[0] >= bits and joint_price(b)[1] <= bits, "no pooled crossing")
    _, _, slope, high = joint_price(b)
    lower = (bits+high)/log_interval(b)[0]
    # For x<M use C >= P**2 and y <= 1 uniformly in the second price.
    tail = (2*log_interval(1/P)[1]-bits)/3
    require(lower > tail and 0 <= slope-lower < WIDTH, "pooled certificate did not close")
    return LIMIT*lower/3, LIMIT*slope/3


def joint_solve(bits):
    a, b = M, F(1)
    for _ in range(48):
        x = (a+b)/2
        lo, hi, _, _ = joint_price(x)
        if lo >= bits:
            a = x
        elif hi <= bits:
            b = x
        else:
            break
    proof = dict(left=a, right=b)
    return proof, joint_bound(bits, proof)
