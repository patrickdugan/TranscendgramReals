"""Exact fixtures for the phase inequality and Distillfall crossing."""
from fractions import Fraction as F
from itertools import product
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tgr25_moments import UNIT, exp_box, shifts
from tgr27 import DIR, encode, load, study
from tgr27_bound import PI, R, certify, cosine, intercept
from tgr27_budget import at_budget
from tgr27_price import separate


class Checks(unittest.TestCase):
    def test_pi_and_angle_grid(self):
        def series(x,n):
            return sum((-1)**i*F(1,(2*i+1)*x**(2*i+1)) for i in range(n))
        self.assertGreater(16*series(5,18)-4*series(239,7),PI)
        self.assertLess(16*series(5,19)-4*series(239,6),PI+F(1,10**20))
        self.assertEqual(cosine(0),UNIT)
        for i in range(86):
            self.assertEqual(cosine(i),cosine(-i))
            self.assertTrue(0<=cosine(i)+cosine(i+43)<=2)

    def test_conflict_price(self):
        # Three incompatible pairs and one optional free position.
        groups = (((42,1),(37,0)),((42,21),(38,0)),((42,25),(37,1)),((42,42),))
        prices = (UNIT//11,UNIT//13,0,0,0)
        b = intercept(groups,prices)
        for choices in product(*[(None,)+g for g in groups]):
            mask = [i for v in choices if v for j,i in [v] if j==42]
            paid = sum(prices[v[0]-37] for v in choices if v and v[0]!=42)
            norm = sum(cosine(2*(i-j)) for i in mask for j in mask)/R**2
            self.assertLessEqual(b+paid,UNIT-norm)
        self.assertRaises(ValueError,intercept,groups,())

    def test_harmonic_cubic(self):
        proof = load("proof")
        s = F(proof["s"])
        for code,cert in proof["cycles"].items():
            d = tuple(int(v)-3 for v in code)
            top,r,g = certify(d,s,cert)
            for step,k in product((1,2,11),(0,3,13,21,22,30,43)):
                mask = [i*step%43 for i in range(k)]
                norm = sum(cosine(2*(i-j)) for i in mask for j in mask)/R**2
                limit = F(top-r*((43-2*k)**2-1),UNIT)-F(g,UNIT)*(1-norm/UNIT)
                obs = sum(exp_box(s*(F(k*sum(d),43)-x))[1] for x in shifts(d,mask))/43
                self.assertLessEqual(obs,exp_box(limit)[1])
        self.assertRaises(ValueError,certify,d,s,[0,[],-1])

    def test_omitted_response(self):
        # A probe that splits rows grouped by the original response.
        m = SimpleNamespace(cycles=[[]]*37+[[0,1]]+[[2]]*5,
                            support=[(F(1),[1,3,0])])
        c = dict(tilt="2",responses=[[1,0,None]])
        with patch("tgr27_price.prepare",side_effect=[[(2,[],[])],[(0,[],[(37,[0])])]]):
            out = separate(m,c,[[1,0,None]])
        self.assertEqual(out["grouped_rows"],2)
        l,h = out["ratios"][0]
        self.assertTrue(1<l<=F(5,4)<=h)

    def test_fixed_rate(self):
        # One action at a constant cost of three has value three at budget zero.
        m = SimpleNamespace(cycles=[[]]*37+[[0]]*6,support=[(F(1),[0])])
        c = dict(tilt="2",responses=[[1,0,None]])
        with patch("tgr27_budget.prepare",return_value=[(3,[],[])]):
            r = at_budget(m,c,F(1,10**12))
        self.assertTrue(r["family_excess_lower"]<=3<=r["excess_upper"])
        self.assertGreater(r["family_excess_lower"],3-F(1,10**10))


class Ledger(unittest.TestCase):
    def test_reproduction(self):
        r = study()
        self.assertEqual(encode(r),(DIR/"receipt.json").read_text(encoding="utf-8"))
        self.assertTrue(F("0.3453")<r["lower"]<r["upper"]<F("0.384557"))
        self.assertGreater(r["probe"]["ratios"][0][0],F("1.000578"))
        self.assertGreater(r["improvement_floor"],F("0.000056"))
        self.assertFalse(r["resolved_at_035"])
        at = r["at_035"]
        self.assertLessEqual(at["rate_upper"],F("0.35"))
        self.assertLess(at["universal_excess_lower"],0)
        self.assertGreater(at["family_excess_lower"],F(".6146"))
        self.assertLess(at["excess_upper"]-at["family_excess_lower"],F(1,10**8))
