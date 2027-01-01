"""Count coverage, harmonic pricing and unrestricted Distillfall regression."""
from fractions import Fraction as F
from itertools import product
import unittest

from tgr28 import DIR, RATE, encode, integers_only, study
from tgr28_bound import N, ONE, R, SIZE, UNIT, cosine, counts, majorant, partition, plane

ROOTS = (((42, 1), (37, 0)), ((42, 21), (38, 0)), ((42, 25), (37, 1)),
         ((42, 42),), ((40, 0), (41, 0)))


def choices():
    for hits in product(*[(None,)+block for block in ROOTS]):
        cycles = [c for hit in hits if hit for c, _ in [hit]]
        yield tuple(cycles.count(i) for i in range(37, 43)), [
            i for hit in hits if hit for c, i in [hit] if c == 42]


class Checks(unittest.TestCase):
    def test_counts(self):
        modes = counts(ROOTS)
        self.assertEqual({h+(i,) for h, k in modes.items() for i in range(k+1)},
                         {h for h, _ in choices()})
        self.assertEqual(modes[2, 1, 0, 0, 0], 1)

    def test_partition(self):
        full = [(0, n) for n in SIZE]
        left = full[:-1]+[(0, 1)]
        right = full[:-1]+[(2, 4)]
        modes = counts(ROOTS)
        self.assertEqual(len(partition(modes, [right, left])), 2)
        for bad in ([left], [left, right, right], [right], [full, left],
                    [left, full[:-1]+[(3, 4)]], [full, full[:-1]+[(5, 6)]]):
            self.assertRaises(ValueError, partition, modes, bad)

    def test_signed_plane(self):
        for sign in (1, -1):
            prices = (UNIT//8, -UNIT//11, 0, UNIT//9, UNIT//12, sign*(UNIT//33))
            b = plane(ROOTS, prices)
            for h, mask in choices():
                paid = sum(x*y for x, y in zip(h, prices))
                norm = sum(cosine(2*(i-j)) for i in mask for j in mask)/R**2
                self.assertLessEqual(b+paid, UNIT-norm)
        self.assertRaises(ValueError, plane, ROOTS, (0,)*5)

    def test_bad_certificate(self):
        self.assertFalse(integers_only([[1, 2], [True]]))
        self.assertFalse(integers_only([0.5]))
        box = [(0, n) for n in SIZE]
        args = ([F(1)], ([0], [([0]*ONE, [0]*6)], [], ROOTS),
                [((0, 0, [0]*6), 0)], [((0,)*5, 0)])
        def verify(diag, cuts):
            return majorant(*args, [box, [0]*6, [0], diag, cuts])
        self.assertGreater(verify([1]*N, []), 1)
        self.assertRaisesRegex(ValueError, "diagonal", verify, [1]*(N-1)+[-1], [])
        self.assertRaisesRegex(ValueError, "pivot", verify, [-1]+[1]*(N-1), [])
        self.assertRaisesRegex(ValueError, "continuous", verify, [1]*N+[-1], [[1, 2, N]])
        self.assertRaisesRegex(ValueError, "signed triple", verify, [1]*(N+1), [[1, 2, 3]])


class Ledger(unittest.TestCase):
    def test_reproduction(self):
        r = study()
        self.assertEqual(encode(r), (DIR/"receipt.json").read_text(encoding="utf-8"))
        self.assertEqual((r["templates"], r["cycles"], r["cells"]), (77, 44, 30))
        self.assertEqual(r["supervised_tokens"], 2048000)
        self.assertEqual(set(r["feasible_counts"].values()), {320510, 330795})
        self.assertTrue(r["old"][0] < RATE < F("0.350203427771") < r["lower"] < r["upper"])
        self.assertTrue(r["resolved_at_035"])
        self.assertFalse(r["exact"])
        at = r["at_035"]
        self.assertLessEqual(at["attack_rate_upper"], RATE)
        self.assertTrue(F(".0044064183") < at["universal_excess_lower"]
                        <= at["attack_excess_upper"] < F(".614649"))
