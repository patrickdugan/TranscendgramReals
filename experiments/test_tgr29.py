"""Exact split and template-ceiling checks plus ledger reproduction."""
from fractions import Fraction as F
from itertools import product
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tgr29 import DIR, encode, study
from tgr29_bound import ONE, children, leaves
from tgr29_ceiling import ceiling, full_average


class Checks(unittest.TestCase):
    def test_projection_coverage(self):
        d = [4, -3, 1, 2]+[0]*(ONE-4)
        sets = [(0, 3, 1)]
        a, b = children(sets, d, 0)
        self.assertEqual((a[1:], b[1:]), ((-3, 0), (1, 6)))
        for x in product((0, 1), repeat=4):
            if sum(x[:3]) == 1:
                v = sum(t*u for t, u in zip(d, x))
                self.assertEqual(sum(l <= v <= r for _, l, r in (a, b)), 1)
        self.assertRaises(ValueError, children, sets, d, 6)
        self.assertRaises(ValueError, children, sets, d[:-1], 0)
        incomplete = [[], [0], [], [], [], []]
        with self.assertRaisesRegex(ValueError, "projection shape"):
            list(leaves(sets, [d, 0, incomplete, incomplete]))

    def test_phase_average(self):
        m = SimpleNamespace(cycles=[[]]*37+[[0, 1], [2, 3]])
        d = [1, 3, 0, 2]
        z = F(2)
        f, e = full_average(m, d, z, (-2, [], [(37, [0]), (38, [1])]))
        costs = [x+y-2 for x in d[:2] for y in d[2:]]
        self.assertEqual(f, sum(z**(-v) for v in costs)/4)
        self.assertEqual(e, sum(v*z**(-v) for v in costs)/(4*f))

    def test_tangent_near_stationary_point(self):
        # Costs -1 and +1 with probabilities 1/5 and 4/5 respectively.
        m = SimpleNamespace(support=[(F(1), [])])
        c = dict(tilt="2.0000000000001", responses=[[1, 0, None], [4, 0, None]])
        with patch("tgr29_ceiling.prepare", return_value=[(-1, [], []), (1, [], [])]):
            r = ceiling(m, c)
        self.assertLess(r["derivative"][1], 0)
        self.assertTrue(F(".321928094887") < r["at_tilt_lower"] <=
                        r["upper"] < F(".321928094888"))


class Ledger(unittest.TestCase):
    def test_reproduction(self):
        r = study()
        self.assertEqual(encode(r), (DIR/"receipt.json").read_text(encoding="utf-8"))
        self.assertEqual((r["cells"], r["leaves"], r["supervised_tokens"]), (30, 43, 2048000))
        self.assertTrue(F(".3562468") < r["lower"] < r["upper"] < F(".384311"))
        self.assertGreater(r["probe"]["ratios"][0][0], F("1.00186"))
        self.assertLess(r["template_ceiling"]["upper"], r["attack"]["lower"])
        self.assertFalse(r["exact"])
