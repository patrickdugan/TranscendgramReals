"""Check the mixed-cycle radius certificate against explicit finite games."""
from fractions import Fraction as F
from itertools import combinations
from types import SimpleNamespace
import unittest

from omega_phase import encode
from omega_rate import log2_bounds
from tgr27 import DIR
from tgr27_radius import BITS, MASK, envelope, marked_rows, study


class PhaseChecks(unittest.TestCase):
    def test_conditional_counts(self):
        # Marks must survive a merge of equal payoff vectors.
        cycles = [[0,1,2],[3,4]]+[[5],[6],[7],[8]]
        d = [2,3,4,2,4,3,3,3,3]
        m = SimpleNamespace(cycles=[[]]*37+cycles)
        actions = [(0,[],[(37,[0,1,2]),(38,[0])]),(0,[],[(38,[1])])]
        hist = marked_rows(m,d,actions)
        self.assertEqual(len(hist),2)
        for row,(n,packed) in hist.items():
            self.assertEqual(n,3)
            self.assertEqual(sum(row),15)
            for i in range(9):
                values = [d[(i+k)%3] for k in range(3)] if i<3 else [
                    row[0]-9 if i==3 else row[1] if i==4 else 3]*3
                self.assertEqual([packed&MASK,(packed>>BITS)&MASK],
                                 [values.count(2),values.count(4)])
                packed >>= 2*BITS
            self.assertEqual(packed,0)

    def test_correlated_toggles(self):
        z = F(5,4)
        laws = [(F(1,4),[1,1,1,-1]),(F(1,3),[0,1,-1,0]),(F(5,12),[-1,0,1,0])]
        def masses(sign):
            return [sum(p for p,row in laws if row[i]==sign) for i in range(4)]
        summary = ([F(1)],[masses(1)],[masses(-1)])
        for k in range(1,5):
            bound = envelope(z,summary,k)
            for size in range(k+1):
                for subset in combinations(range(4),size):
                    mass = sum(p*z**sum(row[i] for i in subset) for p,row in laws)
                    self.assertLessEqual(log2_bounds(mass)[0],bound)
        self.assertRaises(ValueError,envelope,z,summary,0)

    def test_equal_changes(self):
        # Equality in Holder for proportional factors.
        z = F(3,2)
        summary = ([F(1)],[[F(1,2)]*2],[[F(1,2)]*2])
        exact = log2_bounds((z**2+z**-2)/2)
        self.assertLess(abs(envelope(z,summary,2)-exact[0]),F(1,10**16))


class Ledger(unittest.TestCase):
    def test_radius(self):
        r = study()
        self.assertEqual(encode(r),(DIR/"radius.json").read_text(encoding="utf-8"))
        self.assertEqual(r["labels"],74)
        self.assertGreater(r["excess_lower"],F("0.09869"))
        self.assertFalse(r["unrestricted"])
