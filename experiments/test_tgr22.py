"""Independent small cases and verification of the full pinned certificate."""
import json
from itertools import product
from random import Random
import unittest

from tgr19_game import column, unpack_hits
from tgr18_bounds import durations
from tgr22 import DIR, load, study, encode
from tgr22_cut import upper, verify_tree, SCALE
from tgr22_lp import Linear, instance


class IntegerProof(unittest.TestCase):
    def test_order_statistic(self):
        for deltas in product(range(-3,4),repeat=3):
            for l in range(4):
                for h in range(l,4):
                    brute=min(sum(d*x for d,x in zip(deltas,hit))
                              for hit in product((0,1),repeat=3) if l<=sum(hit)<=h)
                    dual=max(q*(l if q>=0 else h)-sum(max(q-d,0) for d in deltas)
                             for q in range(-3 if h<3 else 0,4 if l else 1))
                    self.assertEqual(brute,dual)

    def test_padding(self):
        # Two full blocks can fill one demand. One additional singleton has a cap.
        rng=Random(222)
        for _ in range(120):
            costs=[(0,rng.randrange(-3,4),rng.randrange(-3,4),rng.randrange(2))
                   for j in range(3)]
            brute=min(sum(c[i] for c,i in zip(costs,action))
                      for action in product(range(4),range(4),range(3))
                      if action.count(3)>=1 and action.count(2)<=1)
            dual=max(q-p+sum(min(0,c[1],c[2]+p,c[3]-q if j<2 else 0)
                             for j,c in enumerate(costs))
                     for p in range(4) for q in range(5))
            self.assertEqual(brute,dual)

    def test_invalid_branches_and_weights(self):
        m=Linear()
        m.var(-3,1)
        m.le([(0,2)],-1)
        self.assertEqual(upper(m.constraints,m.bounds,[(0,SCALE//2)],SCALE),-SCALE//2)
        for tree in (["dp"],[0,1,[[]],[[]]],[[[0,1]]]):
            self.assertRaises(ValueError,verify_tree,m,dict(cuts=[],tree=tree))
        for dual in [[(0,-1)],[(0,0.5)],[(1,2)]]:
            self.assertRaises(ValueError,upper,m.constraints,m.bounds,dual,SCALE)


class Ledger(unittest.TestCase):
    def test_receipt(self):
        raw=(DIR/"receipt.json").read_text(encoding="utf-8")
        self.assertEqual(encode(study()),raw)

    def test_all_attacks(self):
        rows,replay,groups,rec,refs=instance()
        receipt=json.loads((DIR/"receipt.json").read_text(encoding="utf-8"))
        plan=load("schedule")["waves"]
        self.assertEqual([[i for i in wave if rows[i].replay] for wave in plan],replay)
        d=durations(plan,len(rows))
        for name,ref in zip(("0zzzz","0llll","1zzzz","1llll"),refs):
            case=receipt["cases"][name]
            hits=unpack_hits(case["hits"],len(rows))
            pay=column({"plan":d,name[1:]:ref},groups,rec,hits,name[1:])
            self.assertEqual(pay["plan"],case["value"])
        self.assertEqual(receipt["lower"],3663)
        self.assertEqual(receipt["upper"],3663)
        self.assertEqual(sorted(x["shortfall"] for x in receipt["dp"]["exceptions"]),[5,9])


if __name__=="__main__":
    unittest.main()
