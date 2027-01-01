"""Independent finite checks and reproduction of the pinned interval."""
from fractions import Fraction as F
from itertools import combinations, product
import unittest

from tgr25 import DIR, encode, study
from tgr25_bound import majorant, positive
from tgr25_channel import prices
from tgr25_exact import check_saddle
from tgr25_moments import UNIT, bonus, exp_box, shifts


class Certificates(unittest.TestCase):
    def test_exact_saddle(self):
        p = [F(1,5)]*5
        game = [[{(-1 if a==x else 1):1} for a in range(5)] for x in range(5)]
        self.assertEqual(check_saddle(p,game,p,F(1,2)),(F(4,5)**5,5))
        self.assertRaises(ValueError,check_saddle,p,game,p,F(1,3))
        self.assertRaises(ValueError,check_saddle,p,game,[1,0,0,0,0],F(1,2))

    def test_cardinality_elimination(self):
        # The negative direction (1,1,0) is excluded by h1+h2=1.
        a = [[1,-2,0],[-2,1,0],[0,0,1]]
        self.assertRaises(ValueError,positive,a,[])
        positive([[100,-200,0],[-200,100,0],[0,0,100]],[(0,2,1)])

    def test_scalar_majorant(self):
        for x in [-UNIT//10, UNIT//10]:
            box = majorant([F(1)],[0],[[x]],[],[0],[UNIT//10,UNIT//10])
            self.assertGreaterEqual(box,exp_box(F(max(0,x),UNIT))[0])
        self.assertRaises(ValueError,majorant,[F(1)],[0],[[UNIT]],[],[0],[0,0])

    def test_window_convex_order(self):
        for n in range(3,10):
            for l,k in product(range(1,n),repeat=2):
                row = [1]*l+[0]*(n-l)
                best = sorted(shifts(row,range(k)),reverse=True)
                for subset in combinations(range(n),k):
                    got = sorted(shifts(row,subset),reverse=True)
                    self.assertTrue(all(sum(got[:i])<=sum(best[:i]) for i in range(n+1)))

    def test_centered_moments(self):
        s = F(313,10000)
        for row in [(1,1,0,-1,-1), (1,)*13+(0,)*18+(-1,)*12]:
            ceiling = exp_box(F(bonus(row,s),UNIT))[1]
            for k in range(len(row)+1):
                for ids in (range(k),sorted(range(len(row)),key=lambda i:i*7%len(row))[:k]):
                    values = shifts(row,ids)
                    avg = F(sum(values),len(values))
                    got = sum(exp_box(s*(avg-x))[0] for x in values)/len(values)
                    self.assertLessEqual(got,ceiling)

    def test_tilt(self):
        mean,rate,ratio,low = prices(F(2),((0,1),(1,2)))
        self.assertEqual((mean,ratio,low),(F(1,2),F(2,3),0))
        self.assertTrue(0 < rate < F(1,10))


class Ledger(unittest.TestCase):
    def test_receipt(self):
        report = study()
        self.assertEqual(encode(report),(DIR/"receipt.json").read_text(encoding="utf-8"))
        self.assertGreater(report["lower"],F(32,100))
        self.assertLess(report["upper"],F(387,1000))
        self.assertFalse(report["exact"])
