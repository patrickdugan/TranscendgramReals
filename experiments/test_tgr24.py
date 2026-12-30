"""Independent checks on response compression and disclosure thresholds."""
import unittest
from collections import Counter
from fractions import Fraction as F
from itertools import product
from random import Random

from tgr21_bounds import profile
from tgr22_lp import instance
from tgr24 import DIR, encode, setup, study
from tgr24_info import binary_info, entropy
from tgr24_response import minimum


class Small(unittest.TestCase):
    def test_independent_min(self):
        a,b = (1,1,3,4), (0,3,5)
        self.assertEqual(minimum(Counter(a),Counter(b)),
                         Counter(min(x,y) for x,y in product(a,b)))

    def test_symmetric_information(self):
        for gap in [F(1,8), F(1,2), F(9,10)]:
            a,b = entropy((1-gap)/2)
            info = binary_info(F(1,2),gap)
            self.assertLessEqual(info["lower"],1-a)
            self.assertGreaterEqual(info["upper"],1-b)
            self.assertLess(info["upper"]-info["lower"],F(1,10**18))

    def test_common_component(self):
        # Exhaust a three-state, binary-output channel grid. Each response
        # knows the output. Removing the row minimum leaves fixed residual mass.
        for nums in product(range(5),repeat=3):
            loss = sum(nums)-max(nums)+sum(4-x for x in nums)-max(4-x for x in nums)
            self.assertGreaterEqual(loss,2*(4-max(nums)+min(nums)))


class Ledger(unittest.TestCase):
    def test_receipt(self):
        result = study()
        self.assertEqual(encode(result),(DIR/"receipt.json").read_text(encoding="utf-8"))
        self.assertGreater(result["draw"]["values"]["1/5"],3663)
        self.assertLess(result["draw"]["values"]["11/50"],3663)
        self.assertGreater(result["information"]["critical_bits_lower"],F(71,1000))
        self.assertLess(result["information"]["critical_bits_upper"],F(3,5))

    def test_posterior_oracle(self):
        _,m = setup()
        _,_,groups,rec,refs = instance()
        rng = Random(24)
        for t,q in [(0,F(1)),(33,F(1,3)),(72,F(3,4))]:
            d = list(m.support[t][1])
            for ids in m.cycles:
                values = [d[i] for i in ids]
                shift = rng.randrange(len(ids))
                for j,i in enumerate(ids):
                    d[i] = values[(j+shift)%len(ids)]
            for signal in (d,m.types[t]):
                x = [(1-q)*a+q*b for a,b in zip(m.mu,signal)]
                alt = min(profile(groups,rec,x,r)[0] for r in refs)
                self.assertEqual(m.respond(x),alt)
                if signal is not d:
                    left,right = m.line(t,q,False)
                    self.assertEqual((1-q)*left+q*right,alt)
