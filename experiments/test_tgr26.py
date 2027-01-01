"""Cross-check the new inequalities on explicit subsets and phase products."""
from collections import Counter
from decimal import Decimal, localcontext
from fractions import Fraction as F
from itertools import product
from math import prod
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from omega_rate import log2_bounds
from tgr25_moments import UNIT, exp_box, shifts
from tgr26 import DIR, encode, load, study
from tgr26_bound import DEN, cut, majorant
from tgr26_gibbs import G, evaluate, histograms, log_box
from tgr26_triples import certify, powers, small, triples


class Certificates(unittest.TestCase):
    def test_logarithm_grid(self):
        with localcontext() as ctx:
            ctx.prec = 80
            for k in (10,11,39,71,72,90,120):
                for x in (1<<k, (1<<k)+1, (1025<<(k-10))-1, (2<<k)-1):
                    value = (Decimal(x)/G).ln()*G
                    lo,hi = log_box(x)
                    self.assertTrue(lo<=value<=hi)
        self.assertRaises(ValueError,log_box,0)

    def test_histograms(self):
        cycles = [[0,1,2],[3,4]]+[[5]]*4
        m = SimpleNamespace(cycles=[[]]*37+cycles)
        d = [2,3,4,4,2,1]
        actions = [(0,[],[(37,[0]),(38,[1])]),(0,[],[(37,[0,2]),(39,[0])])]
        expected = Counter(bytes((d[i]+d[3+j],d[i]+d[(i+2)%3]+1))
                           for i,j in product(range(3),range(2)))
        self.assertEqual(dict(histograms(m,d,actions)),expected)

    def test_exact_channel(self):
        # Uniform five-state matching, f = -1 for match and +1 otherwise.
        m = SimpleNamespace(cycles=[[]]*37+[[5]]*6,
            support=[(F(1,5),[0 if a==x else 2 for a in range(5)]+[0]) for x in range(5)])
        c = dict(tilt="2",responses=[[1,j,None] for j in range(5)])
        with patch("tgr26_gibbs.prepare",return_value=[(-1,[j],[]) for j in range(5)]):
            # At exact equality the checker needs a nonpositive *upper* endpoint.
            c["tilt"] = "2.00000000000001"
            r = evaluate(m,c)
            c["tilt"] = "1.99"
            self.assertRaises(ValueError,evaluate,m,c)
        l,u = log2_bounds(F(5,4))
        self.assertTrue(r["lower"]<=l<=u<=r["upper"])
        self.assertLess(r["upper"]-r["lower"],F(1,10**13))

    def test_pattern_probabilities_and_powers(self):
        keys,patterns = triples()
        self.assertEqual((len(keys),len(patterns)),(310,2296))
        d = tuple(i%3-1 for i in range(43))
        c2,c3 = powers(d)
        for y in ([int(i%5==0 or i<13) for i in range(43)],[1]*43,[0]*43):
            p = [sum(prod(y[(i+j)%43] for i in u) for j in range(43)) for u in keys]
            raw = [sum((sum(d)-43*d[i])*y[(i+j)%43] for i in range(43)) for j in range(43)]
            for order,c in ((2,c2),(3,c3)):
                self.assertEqual(sum(a*b for a,b in zip(p,c)),sum(x**order for x in raw))
            for t,key in enumerate(keys[23:]):
                counts = Counter(tuple(y[(i+j)%43] for i in key) for j in range(43))
                for bits,row in zip(product((0,1),repeat=3),patterns[8*t:8*t+8]):
                    self.assertEqual(sum(p[i]*v for i,v in row.items()),counts[bits])

    def test_cycle_discounts(self):
        proof = load("proof")
        s = F(proof["s"])
        for code,cert in proof["cycles"].items():
            row = tuple(int(x)-3 for x in code)
            top,slope = certify(row,s,cert)
            for k in (0,2,13,18,21,22,27,38,43):
                for step in (1,5):
                    self.check_cycle(row,s,top,slope,[i*step%43 for i in range(k)])
        row = (1,1,0,-1,-1)
        for y in product(range(2),repeat=5):
            self.check_cycle(row,s,*small(row,s),[i for i,a in enumerate(y) if a])

    def check_cycle(self,row,s,top,slope,ids):
        n,k = len(row),len(ids)
        ceiling = F(top-slope*((n-2*k)**2-n%2),UNIT)
        cost = shifts(row,ids)
        observed = sum(exp_box(s*(F(sum(cost),n)-x))[0] for x in cost)/n
        self.assertLessEqual(observed,exp_box(ceiling)[1])

    def test_signed_cut(self):
        matrix = [[0]*3 for _ in range(3)]
        for bad,p in [([1,-1,2],-1),([1,2,3],1),([0,1,2],-1)]:
            self.assertRaises(ValueError,cut,matrix,bad,p)
        cut(matrix,[1,-2,3],-UNIT)
        for u in product((-1,1),repeat=3):
            self.assertGreaterEqual(sum(u[i]*u[j]*matrix[i][j]
                                        for i,j in product(range(3),repeat=2)),DEN)

    def test_branch_sign(self):
        inputs = ([F(1)],[0],[[0]],[],[0],[UNIT,UNIT,-1,-1],[],
                  [(0,0,[0]*6)],[(9,[0])]*6,(-1,1))
        self.assertRaises(ValueError,majorant,*inputs)


class Ledger(unittest.TestCase):
    def test_receipt(self):
        r = study()
        self.assertEqual(encode(r),(DIR/"receipt.json").read_text(encoding="utf-8"))
        self.assertTrue(F(342,1000)<r["lower"]<r["upper"]<F(385,1000))
        self.assertLess(r["upper"],r["original_orbits"]["lower"])
        for family in ("original_orbits","candidate_orbits"):
            result = r[family]
            self.assertTrue(0<=result["upper"]-result["lower"]<F(1,10**9))
            self.assertLessEqual(result["excess"][1],0)
        self.assertFalse(r["exact"])
