"""Synthetic adversarial cases are never included in model timings."""

import unittest

import numpy as np
from geometry import POLICIES, Nested

from kernel import fraction_id
from reference import exact


def identity(w):
    return np.zeros(w.shape[1], "f"), np.eye(w.shape[1], dtype="f"), w.copy()


class GeometryTests(unittest.TestCase):
    def test_strict_exact_tie_with_nonmonotone_token_ids(self):
        w = np.zeros((33, 64), "f")
        w[3, 0] = w[24, 0] = 1
        w[24, 1:3] = [2, -2]
        x = np.ones(64, "f")
        for mode in POLICIES:
            reader = Nested(w, identity(w), mode, 4)
            for fuel in (1, 2, 3):
                token, stats = reader.one(x, None, np.array([1, 0], "f"), fuel)
                self.assertEqual(token, 3 if fuel == 3 else -1)
                self.assertEqual(stats["exact_rows"], 33 if fuel == 3 else 0)

    def test_late_winner_when_solve_is_inaccurate(self):
        # A completely wrong solve for the last row would prune the winner
        # without the offline reconstruction term.
        w = np.zeros((41, 64), "f")
        w[0, 0] = 1
        w[-1, 0] = 2
        c, u, beta = identity(w)
        beta[-1, 0] = 0
        head = Nested(w, (c, u, beta), "both", 8)
        out, stats = head.one(np.ones(64, "f"), None, np.array([1, 0], "f"))
        self.assertEqual((out, stats["coarse"]), (40, 41))

    def test_break_and_budget(self):
        w = np.zeros((67, 64), "f")
        w[-1] = 2
        head = Nested(w, identity(w), "both", 8)
        for fuel in (1, 2, 3):
            out, stats = head.one(np.ones(64, "f"), None, np.array([1, 0], "f"), fuel)
            self.assertEqual(
                (out, stats["coarse"], stats["pruned"], stats["groups"]), (66, 8, 8, 2)
            )
            self.assertEqual(stats["full"], 0)

    def test_signed_prior_and_subnormal(self):
        w = np.zeros((23, 64), "f")
        w[11, 0] = 1
        w[-1, 1] = np.nextafter(np.float32(0), np.float32(1))
        q = np.zeros(23, "f")
        q[17] = q[22] = -32
        ab = np.array([1, -8], "f")
        x = np.ones(64, "f")
        for policy in POLICIES:
            head = Nested(w, identity(w), policy, 4, log_prior=True)
            self.assertEqual(head.one(x, q, ab, 2)[0], -1)
            self.assertEqual(head.one(x, q, ab)[0], 22)
        self.assertEqual(fraction_id(w, x, q, ab), 22)

    def test_domains(self):
        w = np.zeros((15, 64), "f")
        for index, value in [
            (0, np.nan),
            (0, 2.01),
            (1, np.inf),
            (1, 64.0),
            (2, 511.0),
            (2, 513.0),
        ]:
            args = identity(w)
            args[index].fill(value)
            with self.assertRaises(ValueError):
                Nested(w, args, "both", 2)
        args = identity(w)
        args[1][3, 1] = 0.5
        with self.assertRaises(ValueError):
            Nested(w, args, "both", 2)
        h = Nested(w, identity(w), "both", 3)
        with self.assertRaises(ValueError):
            h.one(np.full(64, np.inf, "f"), None, np.array([1, 0], "f"))

    def test_random_against_independent_oracle(self):
        rng = np.random.default_rng(44211)
        for d in (64, 128, 512):
            v = 71
            for scale in (0.5, 1.0, 2.0):
                beta = np.ascontiguousarray(rng.normal(0, 0.02, (v, d)), "f")
                beta[30:] *= 0.02
                u = (
                    np.triu(rng.normal(0, 0.005, (d, d))).astype("f")
                    + np.eye(d, dtype="f") * scale
                )
                center = rng.normal(0, 0.05, d).astype("f")
                w = beta @ u + center
                x = rng.uniform(-32, 32, (30, d)).astype("f")
                q = np.zeros((30, v), "f")
                q[10:] = rng.uniform(-32, 32, (20, v))
                ab = rng.choice([-8, -1, 0, 1, 8], (30, 2)).astype("f")
                truth = exact(w, x, q, ab)
                for k in POLICIES:
                    reader = Nested(w, (center, u, beta), k, 7)
                    for j in range(len(x)):
                        for fuel in (1, 2, 3):
                            got = reader.one(x[j], q[j], ab[j], fuel)[0]
                            self.assertTrue(got == truth[j] or (fuel < 3 and got == -1))
