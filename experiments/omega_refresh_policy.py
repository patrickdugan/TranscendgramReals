"""Online semantic selector. Observe one scored response before deciding whether to refresh."""

from omega_bounds import rational, require
from omega_leakage import SPECIAL, draw
from omega_leakage_proof import actions
from omega_stop_pool import POOLED, joint_solve
from omega_stop_witness import EXAMPLES, omission_scores, should_keep
from omega_stopping import LIMIT, MODES, UNEDITED, compare_coin, policy_parameter, reference


class Selector:
    def __init__(self, name, n, k, bits, radius, rng, pooled=False):
        require(type(n) is type(k) is int and 1 <= k <= n and rational(bits) >= 0,
                "bad horizon or budget")
        require(0 <= rational(radius) <= LIMIT and type(pooled) is bool, "bad shift convention")
        self.example = None
        if name == SPECIAL:
            self.example = next((a for a in EXAMPLES if a[:3] == (pooled, radius, bits)), None)
            require((n, k) == (3, 2) and self.example, "uncertified recoded witness")
            self.x = None
        else:
            require(name in UNEDITED, "unknown family")
            if pooled:
                require((n, k, radius) == (3, 2, POOLED), "uncertified pooled schedule")
                self.x = joint_solve(bits)[0]["right"]
            else:
                self.x = policy_parameter(reference(n, k, bits))
        self.name, self.n, self.k = name, n, k
        self.rho, self.pooled, self.rng = radius, pooled, rng
        self.records = draw("individual", rng)[0]

    def observe(self, comparator, law, shift=None):
        """Return the public refresh flag. Read .records for the next private draw."""
        require(self.n > 0, "schedule complete")
        if self.pooled:
            require(shift is not None and 0 <= rational(shift) <= LIMIT, "need charged TV radius")
        else:
            shift = self.rho
        restart = False
        if self.k > 1:
            if self.k == self.n or (self.x is None and not self.example) or not self.rho:
                restart = True
            else:
                gaps = omission_scores(comparator, tuple(map(rational, law)))
                j = next(i for i, a in enumerate(actions("individual")[-1]) if a.ids == self.records)
                if self.example:
                    restart = not should_keep(self.example, gaps, j, shift, self.rng)
                else:
                    scale = LIMIT if self.pooled else self.rho
                    base = MODES[self.name][0].base-2*shift
                    restart = compare_coin(self.x, gaps[j], base, scale, self.rng, 1-shift/scale)
        self.n -= 1
        if restart:
            self.k -= 1
            self.records = draw("individual", self.rng)[0]
        if not self.n:
            self.records = None
        return restart
