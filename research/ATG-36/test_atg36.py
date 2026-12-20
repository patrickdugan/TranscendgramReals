import json
import math
import unittest
from itertools import product, permutations
from fractions import Fraction as F
from copy import deepcopy
import replay
import readout
import phases
import moments as mo
import numpy as np


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = replay.load()
        cls.saved = json.loads((replay.ROOT/'receipt.json').read_text())

    def test_discrete_moments(self):
        # Bind the target r to an exact lambda to avoid numerical root finding.
        checked = 0
        for xs in product(range(5), repeat=4):
            if not sum(xs):
                continue
            p = F(sum(x*x for x in xs),sum(xs)**2)
            for l in (F(1,16),F(1),F(4),F(64)):
                r = sum(F(x)/(x+l) for x in xs)
                bound = mo.scalar_bound(4,r,p)
                if bound is None:
                    continue
                cross = sum(mo.h.sd(x*x/(x+l)) for x in xs)
                self.assertLessEqual(2-2*cross/mo.h.su(r*sum(xs)),bound**2+F(1,10**13))
                checked += 1
        self.assertGreater(checked,1200)

    def test_rank_failure_and_projection(self):
        self.assertIsNone(mo.integer_certificate([[1,0],[0,0]],1))
        self.assertEqual(mo.integer_certificate([[1,0],[0,1]],1),(F(1,2),0))
        self.assertIsNone(mo.integer_certificate([[0,0],[0,0]],1))
        self.assertIsNone(mo.route(np.full((2,2),np.nan))[0])
        self.assertIsNone(mo.route(np.eye(4),4)[0])
        with self.assertRaises(ValueError):
            mo.scalar_bound(3,1,F(1,10))

    def test_transpose_and_scale(self):
        x = mo.h.fixture(64,16,'flat',34201)
        z,rec = mo.route(x)
        self.assertEqual(rec['method'],'moment')
        for p in (-30,0,30):
            y,record = mo.route(x.T*2.**p)
            self.assertEqual(record['method'],'moment')
            np.testing.assert_allclose(z,y.T,atol=1.e-12)

    def test_inherited_oracles(self):
        mo.h.test_theorem()
        mo.h.test_exact_moments()
        mo.h.test_outputs()

    def test_rank_is_not_norm(self):
        a = np.zeros((8,8))
        a[0,0] = 4096
        self.assertEqual(np.linalg.matrix_rank(np.kron(a,a)),1)
        self.assertEqual(np.linalg.norm(np.kron(a,a)),4096**2)

    def test_spectrum(self):
        for n in range(1,7):
            for p in permutations(range(n)):
                s = phases.spectrum(p)
                mat = np.eye(n)-np.eye(n)[list(p)]
                self.assertEqual(s['order'],n-np.linalg.matrix_rank(mat))
        with self.assertRaises(ValueError):
            phases.spectrum([1,1])

    def test_phase_gap(self):
        for m,row in zip(self.data['models'],self.saved['phases'],strict=True):
            t = phases.verify(m,row['proof'])
            self.assertTrue(t>F(row['fixed'])>0)
            for attack in ('primal','dual'):
                corrupt = deepcopy(row['proof'])
                if attack=='primal':
                    corrupt['x'][-1]=str(t+F(1,10**30))
                else:
                    corrupt['dual'].pop()
                with self.assertRaises(ValueError):
                    phases.verify(m,corrupt)

    def test_integer_support(self):
        for x in product(range(-2,3),repeat=2):
            rows = list(product(range(-2,3),repeat=2))
            for j in (0,1):
                for block in (1,3,4,10,25):
                    for s in readout.build(rows,block,j):
                        g = rows[s[0]:s[0]+s[1]]
                        # Test a continuum guard against every discrete maximizer.
                        y = max(readout.dot(w,x) for w in g)
                        self.assertFalse(readout.skip(s,x,y,0,True))
                        for t in (y+1,y+3,y+6,y+9):
                            if readout.skip(s,x,t,0,False):
                                self.assertTrue(readout.skip(s,x,t,0,True))

    def test_ties(self):
        w = [(1,1),(0,3),(1,1),(-2,3),(0,2)]
        g = readout.build(w,2,0)
        for b in (-3,0,3):
            for x in product(range(-2,3),repeat=2):
                p = [0,1,0,1,2]
                top = max((readout.dot(v,x)+b*p[i],-i) for i,v in enumerate(w))
                self.assertEqual(top,readout.search(w,g,x,p,b,True)[0])
        self.assertEqual(readout.search(w,g,(0,0),[0]*5,0,True)[0],(0,0))

    def test_archive(self):
        result = readout.archive(self.data)
        self.assertEqual(result,self.saved['archive'])
        d = deepcopy(self.data)
        d['timings'].pop()
        with self.assertRaises(ValueError):
            readout.archive(d)


if __name__=='__main__':
    unittest.main()
