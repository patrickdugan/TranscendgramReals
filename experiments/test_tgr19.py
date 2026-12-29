"""Independent small games and verification of stored Distillfall certificates."""
from collections import Counter
from copy import deepcopy
from fractions import Fraction as F
from itertools import product
import json
from random import Random
from types import SimpleNamespace
import unittest

from tgr15_game import matrix_game
from tgr19 import conflict, interval, menus
from tgr19_bank import DIR, load_bank
from tgr19_game import REFS, Oracle, certify, column, solve, unpack_hits

Z,L = REFS


def exhaustive(o):
    columns = set()
    for positives in product((False,True),repeat=o.size):
        counts = Counter(k for g in o.groups for k in {k for i,k in g if positives[i]})
        if any(not lo <= counts[k] <= hi for k,(_,_,_,lo,hi) in o.records.items()):
            continue
        scores = {k:sum(max([d[i] for i,_ in g if positives[i]] or [0]) for g in o.groups)
                  for k,d in o.actions.items()}
        for ref in REFS:
            columns.add(tuple(scores[k]-scores[ref] for k in o.names))
    return sorted(columns)


class Theory(unittest.TestCase):
    def test_crossed(self):
        o = Oracle({Z:[2,1],L:[1,2]}, [[(0,0)],[(1,0)]], {0:(2,0,0,0,2)})
        game = solve(o,o.names,{Z:F(1)})
        self.assertEqual(game["value"],-F(1,2))
        self.assertEqual(game["mix"],{Z:F(1,2),L:F(1,2)})
        self.assertEqual(len(conflict(o)),2)
        self.assertEqual(o.separate({Z:F(1)},L)["value"],-1)
        for field,value in (("value",0),("mix",{Z:F(1)})):
            self.assertRaises(ValueError,certify,o,o.names,dict(game,**{field:value}))
        for field,value in (("probability","1/3"),("hits","00")):
            wrong = deepcopy(game)
            wrong["dual"][0][field] = value
            self.assertRaises(ValueError,certify,o,o.names,wrong)

    def test_shared_versus_separate(self):
        o = Oracle({Z:[2,2],L:[2,2],"x":[3,1],"y":[1,3]},
                   [[(0,0),(1,0)]], {0:(1,0,0,0,1)})
        game = solve(o,["x","y"],{"x":F(1)})
        self.assertEqual(game["value"],0)
        for k in ("x","y"):
            self.assertEqual(o.separate({k:F(1)},Z)["value"],-1)
        # Both unknown items must be positive simultaneously to attain +1.
        self.assertEqual(interval(o,game["mix"],Z,[SimpleNamespace(credit=None)]*2),[0,1])

    def test_binding_lower_limit(self):
        o = Oracle({Z:[1,1],L:[1,1],"x":[2,2]}, [[(0,0)],[(1,0)]], {0:(2,0,0,1,2)})
        self.assertEqual(solve(o,o.names,{Z:F(1)})["value"],1)

    def test_exhaustive(self):
        rng = Random(190)
        for _ in range(60):
            groups, sizes, n = [], Counter(), 0
            for j in range(rng.randint(1,4)):
                block = []
                for t in range(rng.randint(1,2)):
                    block.append((n,rng.randrange(3)))
                    n += 1
                groups.append(block)
                sizes.update({k for i,k in block})
            records = {k:(m,0,0,*sorted([rng.randrange(m+1),rng.randrange(m+1)]))
                       for k,m in sizes.items()}
            actions = {k:[rng.randint(1,4) for i in range(n)] for k in [Z,L,"x","y"]}
            for i in range(n):
                if rng.random() < .2:
                    for d in actions.values():
                        d[i] = 3
            o = Oracle(actions,groups,records)
            cols = exhaustive(o)
            probs = [F(x,10) for x in (1,2,3,4)]
            mix = dict(zip(o.names,probs))
            exact = min(sum(p*x for p,x in zip(probs,c)) for c in cols)
            self.assertEqual(min(o.separate(mix,r)["value"] for r in REFS),exact)
            v,_,_ = matrix_game([[F(x,16) for x in c] for c in cols])
            self.assertEqual(solve(o,o.names,mix)["value"],16*v)


class Distillfall(unittest.TestCase):
    def test_witnesses(self):
        receipt = json.loads((DIR/"receipt.json").read_text(encoding="utf-8"))
        games,sha = load_bank()
        self.assertEqual(sha,receipt["membership_sha256"])
        for j,(actions,groups,records,_) in enumerate(games):
            o = Oracle(actions,groups,records)
            fold = receipt["folds"][j]
            self.assertEqual(len(o.active),[133,122][j])
            self.assertFalse(o.limits)
            self.assertEqual(conflict(o),fold["conflict"])
            self.assertEqual(fold["full"]["value"],["-34/3","-240/23"][j])
            for tag,menu in menus(o.names).items():
                game = fold[tag]
                cap = certify(o,menu,game)
                tight = sorted(k for k,v in cap.items() if v == F(game["value"]))
                self.assertEqual(tight,sorted(game["mix"]))
                self.assertEqual(len(tight),2)
                self.assertEqual(game["value"],game["separate_labels"])
                self.assertEqual(sorted(c["ref"] for c in game["dual"]),sorted(REFS))
                slopes = []
                for c in game["dual"]:
                    pay = column(actions,groups,records,unpack_hits(c["hits"],o.size),c["ref"])
                    self.assertEqual(max(pay[r] for r in REFS),0)
                    slopes.append(pay[tight[0]]-pay[tight[1]])
                self.assertLess(slopes[0]*slopes[1],0)


if __name__ == "__main__":
    unittest.main()
