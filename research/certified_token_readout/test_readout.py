"""Synthetic edge cases only. No data, downloads or torch required."""

import ctypes as c
import unittest

import numpy as np

from kernel import Head, Pilot, fraction_id
from reference import exact

CERT = ("bounded", "adaptive", "ball", "ordered")


def oracle(w, x, q, ab):
    return int(exact(w, x[None], None if q is None else q[None], ab[None])[0])


class Certify(unittest.TestCase):
    def setUp(self):
        self.w = np.zeros((512, 64), "f")
        self.x = np.ones(64, "f")
        self.q = np.zeros(512, "f")
        self.ab = np.ones(2, "f")

    def fixture(self, winner, ambiguous=True):
        args = self.x, self.q, self.ab
        self.assertEqual(fraction_id(self.w, *args), winner)
        self.assertEqual(oracle(self.w, *args), winner)
        pilot = Pilot(self.w)
        self.assertEqual(pilot.one(*args), winner)
        if ambiguous:
            for fuel in (1, 2):
                self.assertEqual(pilot.one(*args, fuel), -1)
        for mode in CERT:
            head = Head(self.w, mode, 8)
            if ambiguous:
                for fuel in (1, 2):
                    self.assertEqual(head.one(*args, fuel)[0], -1)
            j, counters = head.one(*args)
            self.assertEqual(j, winner)
            if ambiguous:
                self.assertEqual(counters["exact_rows"], 512)

    def test_mantissa_near_tie(self):
        self.w[[4, 7], 0] = 1
        self.w[7, 1] = 2**-30
        self.fixture(7)
        self.assertEqual(Head(self.w, "dense").one(self.x, self.q, self.ab)[0], 4)

    def test_subnormal_and_extreme_cancellation(self):
        self.w[[23, 101], :2] = [2, -2]
        self.w[101, 2] = self.x[2] = np.nextafter(np.float32(0), np.float32(1))
        self.x[:2] = 32
        self.fixture(101)

    def test_exact_tie_reverse_scan_order(self):
        self.w[397, 0] = 1
        self.w[12, :3] = [1, 2, -2]
        self.fixture(12)

    def test_ordinary_copy_and_all_budgets(self):
        rng = np.random.default_rng(982)
        self.w[:] = rng.uniform(-0.1, 0.1, self.w.shape)
        self.w[350] = 1
        self.fixture(350, False)
        for budget in (1, 2, 3):
            self.assertEqual(Pilot(self.w).one(self.x, self.q, self.ab, budget), 350)
            self.assertEqual(
                Head(self.w, "ordered", 32).one(self.x, self.q, self.ab, budget)[0], 350
            )

    def test_signed_prior_can_reverse_winner(self):
        self.w[:4, 0] = 1
        for b, prior in [(8, 32), (-8, -32)]:
            self.ab[1] = b
            self.q[-1] = prior
            self.fixture(511, False)

    def test_invalid(self):
        args = self.x, self.q, self.ab
        for reader in [Pilot(self.w), Head(self.w, "ordered", 8)]:
            for arr, limit in zip(args, (32, 32, 8)):
                for bad in (np.nan, -np.inf, np.inf, -limit - 1, limit + 1):
                    prev = arr[-1]
                    arr[-1] = bad
                    with self.assertRaises(ValueError):
                        reader.one(*args)
                    arr[-1] = prev
            with self.assertRaises(ValueError):
                reader.one(*args, 0)
            with self.assertRaises(ValueError):
                reader.one(self.x[:-1], self.q, self.ab)
        self.q[-1] = 0.1
        with self.assertRaises(ValueError):
            Head(self.w, "ball", 8, log_prior=True).one(*args)
        with self.assertRaises(ValueError):
            Head(self.w, "ball", 8).one(self.x, None, self.ab)
        for bad in (2.001, np.nan):
            self.w[-1, -1] = bad
            with self.assertRaises(ValueError):
                Head(self.w, "ordered")
            with self.assertRaises(ValueError):
                Pilot(self.w)

    def test_non_nearest_rejected(self):
        readers = [Head(self.w, "ball", 8), Pilot(self.w)]
        libc = c.CDLL(None)
        original = libc.fegetround()
        try:
            self.assertEqual(libc.fesetround(0x400), 0)  # glibc x86-64 FE_DOWNWARD
            for r in readers:
                with self.assertRaises(ValueError):
                    r.one(self.x, self.q, self.ab)
            with self.assertRaises(ValueError):
                Pilot(self.w)
            with self.assertRaises(ValueError):
                Head(self.w, "adaptive")
        finally:
            libc.fesetround(original)

    def test_prune_ragged_last_group(self):
        w = np.full((19, 64), -1, "f")
        w[0] = 1
        j, stats = Head(w, "ball", 8).one(self.x, None, np.array([1, 0], "f"))
        self.assertEqual(
            (j, stats["groups"], stats["pruned"], stats["coarse"]), (0, 3, 2, 8)
        )

    def test_extrema_and_quantizer_boundaries(self):
        rng = np.random.default_rng(8502)
        for d in (64, 128, 512):
            for t in range(18):
                v = 19
                w = rng.uniform(-2, 2, (v, d)).astype("f")
                x = rng.uniform(-32, 32, d).astype("f")
                if t % 3 == 0:
                    x[::2] = 32
                    w[:, ::2] = rng.choice([2.0, -2.0, 0.5 / 32, 1.5 / 32], (v, d // 2))
                if t % 3 == 1:
                    x *= np.float32(2.0**-26)
                q = rng.uniform(-32, 32, v).astype("f")
                ab = rng.choice([-8.0, -1.0, 0.0, 1.0, 8.0], 2).astype("f")
                truth = oracle(w, x, q, ab)
                if t <= 2:
                    self.assertEqual(truth, fraction_id(w, x, q, ab))
                for mode in CERT:
                    head = Head(w, mode, 7)
                    for level in (1, 2, 3):
                        got = head.one(x, q, ab, level)[0]
                        self.assertIn(got, [truth, -1] if level < 3 else [truth])
