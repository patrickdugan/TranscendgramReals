"""Synthetic kernel checks, including a genuine cancellation and reordered tie."""

import ctypes as c
import unittest

import numpy as np
import torch

from audit import ints
from bench import draft
from engine import lib, project
from model import D, V


class Fixture(unittest.TestCase):
    def test_periodic_drafts(self):
        self.assertEqual(draft([1, 2, 3, 1, 2], 4), [2, 3])
        self.assertEqual(draft([8, 7, 8, 7, 8, 7, 8], 4), [8, 7, 8, 7])
        self.assertEqual(draft([1, 1, 1, 1, 1], 3), [1, 1, 1])
        self.assertEqual(draft([1, 2, 3, 4, 5, 3], 3), [3])
        self.assertEqual(draft([1, 2, 3, 1, 2, 3], 1), [3])

    def test_integer_units(self):
        z = np.array([-1, 0, 2.25, 2.0**-149], dtype="f")
        self.assertEqual(ints(z), [-(2**149), 0, 9 * 2**147, 1])

    def test_linear_shape(self):
        torch.manual_seed(779)
        w = torch.randn(1024, D, dtype=torch.bfloat16)
        x = torch.randn(4, D, dtype=torch.bfloat16)
        one = torch.stack([project(w, h) for h in x])
        for k in (2, 3, 4):
            self.assertTrue(torch.equal(project(w, x[:k]), one[:k]))
        torch.testing.assert_close(
            project(w, x[0], True), w.float() @ x[0].float(), atol=0.001, rtol=0.0001
        )
        with self.assertRaises(ValueError):
            project(w, x.expand(2, 4, D))


class Stress(unittest.TestCase):
    # Synthetic identity geometry. Rows are ordered by decreasing norm.
    @classmethod
    def setUpClass(cls):
        w = np.zeros((V, D), "f")
        w[20, :2] = [2, -1]
        w[3, 0] = 1
        w[8, 0] = 1
        w[8, 2] = np.nextafter(np.float32(0), np.float32(1))
        w[V - 1, 3] = 0.125
        w[22, 4:] = 127 / 64
        ids = np.arange(V, dtype="i")
        for j, k in enumerate((22, 20, 8, 3, V - 1)):
            q = int(np.flatnonzero(ids == k)[0])
            ids[j], ids[q] = ids[q], ids[j]
        rad = np.full(V, 2.0**-24)
        rad[:5] += np.linalg.norm(w[ids[:5]].astype("d"), axis=1)
        cls.buffers = [
            w,
            np.zeros(D, "f"),
            np.eye(D, dtype="f"),
            rad,
            np.array([2.0**-14, 46.0]),
            ids,
        ]
        cls.ptr = []
        for k in (0, 1):
            p = lib.make04(*(x.ctypes.data for x in cls.buffers), k)
            assert p
            cls.ptr.append(p)

    @classmethod
    def tearDownClass(cls):
        for p in cls.ptr:
            lib.free04(p)

    def rank(self, p, x, seed=1):
        stats = (c.c_int * 3)()
        return lib.rank04(p, x.ctypes.data, stats, seed), tuple(stats)

    def test_tie_id_and_tiny(self):
        x = np.zeros(D, "f")
        x[:2] = 1
        for p in self.ptr:
            k, s = self.rank(p, x)
            self.assertEqual((k, s[2]), (3, 1))
        x[2] = 1
        for p in self.ptr:
            k, s = self.rank(p, x)
            self.assertEqual((k, s[2]), (8, 1))

    def test_wide_quantization_and_cutoff(self):
        x = np.full(D, 127 / 4, dtype="f")
        for p in self.ptr:
            k, s = self.rank(p, x)
            self.assertEqual(k, 22)
            self.assertLess(s[0], V)
            self.assertEqual(self.rank(p, x, 2374)[0], 22)
        x = np.zeros(D, "f")
        x[3] = 512
        for p in self.ptr:
            self.assertEqual(self.rank(p, x)[0], V - 1)

    def test_invalid(self):
        for p in self.ptr:
            for v in (float("nan"), float("inf"), 513):
                self.assertEqual(self.rank(p, np.full(D, v, "f"))[0], -2)
            self.assertEqual(self.rank(p, np.ones(D, "f"), 0)[0], -2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
