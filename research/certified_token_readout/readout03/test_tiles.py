"""Synthetic-only regression suite, including a slow independent layout."""

import unittest

import numpy as np
from reader import Tiles

from kernel import fraction_id
from reference import exact


def identity(w):
    return np.zeros(w.shape[1], "f"), np.eye(w.shape[1], dtype="f"), w.copy()


class TestTiles(unittest.TestCase):
    def test_random_agreement(self):
        rng = np.random.default_rng(771)
        for d, v in ((64, 17), (64, 65), (128, 192), (512, 417)):
            w = rng.uniform(-1, 1, (v, d)).astype("f")
            w *= np.exp2(-(np.arange(v)[:, None] % 4)).astype("f") / 8
            w[v // 2 :] *= 0.02
            x = rng.uniform(-32, 32, (12, d)).astype("f")
            x[-1] *= 1e-10
            truth = exact(w, x, None, np.tile(np.array([1, 0], "f"), (len(x), 1)))
            for gate in (False, True):
                vector = Tiles(w, identity(w), 1, gate=gate)
                scalar = Tiles(w, identity(w), 1, gate=gate, scalar=True)
                order = rng.permutation(len(x))
                a = vector.measure(x, order)[0]
                b = scalar.measure(x, order)[0]
                np.testing.assert_array_equal(a, b)
                np.testing.assert_array_equal(a[:, 0], truth[order])
                for j in range(len(x)):
                    winner, counts, ids = vector.one(x[j], trace=True)
                    self.assertEqual(winner, truth[j])
                    self.assertIn(winner, ids)
                    self.assertEqual(len(ids), len(set(ids)))
                    self.assertEqual(counts[2], len(ids))

    def test_tie_and_exhaustion(self):
        w = np.zeros((131, 64), "f")
        w[120, :3] = [2, -2, 1]
        w[3, 0] = 1
        reader = Tiles(w, identity(w), 1)
        x = np.ones(64, "f")
        for fuel in (1, 2):
            self.assertEqual(reader.one(x, fuel)[0], -1)
        j, c, _ = reader.one(x)
        self.assertEqual((j, c[3], c[6]), (3, 1, 131))

    def test_near_tie_and_tiny(self):
        for eps in (2**-30, np.nextafter(np.float32(0), np.float32(1))):
            w = np.zeros((66, 64), "f")
            w[:, 0] = 1
            w[65, 4] = eps
            x = np.ones(64, "f")
            self.assertEqual(
                fraction_id(w, x, np.zeros(66, "f"), np.array([1, 0], "f")), 65
            )
            self.assertEqual(Tiles(w, identity(w), 1).one(x)[0], 65)

    def test_gate_and_late_winner(self):
        w = np.zeros((205, 64), "f")
        w[0, 0] = 1
        x = np.ones(64, "f")
        reader = Tiles(w, identity(w), 1)
        self.assertEqual(reader.one(x)[1][1], 64)
        c, u, beta = identity(w)
        w2 = w.copy()
        w2[-1, 0] = 2
        # Deliberately inaccurate proposal. Reconstruction guard must save it.
        self.assertEqual(Tiles(w2, (c, u, beta), 1).one(x)[0], 204)

    def test_extrema_and_padding(self):
        for d in (64, 512):
            w = np.full((67, d), -1, "f")
            w[66] *= 0.5
            for sign in (1, -1):
                x = np.full(d, 32 * sign, "f")
                truth = exact(w, x[None], None, np.array([[1, 0]], "f"))[0]
                self.assertEqual(Tiles(w, identity(w), 1).one(x)[0], truth)
            w = np.full((65, d), 127 / 64, "f")
            w[0] = 2
            x = np.full(d, 127 / 4, "f")
            self.assertEqual(Tiles(w, identity(w), 1).one(x)[0], 0)

    def test_bad_domain(self):
        w = np.zeros((7, 64), "f")
        t = Tiles(w, identity(w), 1)
        for val in (np.inf, np.nan, 32.01):
            with self.assertRaises(ValueError):
                t.one(np.full(64, val, "f"))
        bad = w.copy()
        bad[0, 0] = -2.01
        with self.assertRaises(ValueError):
            Tiles(bad, identity(bad), 1)
        with self.assertRaises(ValueError):
            t.one(np.zeros(64, "f"), fuel=0)
