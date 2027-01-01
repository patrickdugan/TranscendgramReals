"""Independent finite checks of constrained profile and occurrence calculations."""
from collections import Counter
from fractions import Fraction as F
from itertools import product
import json
from random import Random
import unittest

from tgr13_controller import inputs
from tgr13_ingest import canonical, digest
from tgr14_languages import dictionary, prior
from tgr15_game import from_lengths
from tgr16 import masked_plan
from tgr17 import suite
from tgr17_calibration import calibrate, counts, positives, split
from tgr17_game import curve, solve
from tgr18 import DIR, PREV, PIN
from tgr18_bounds import envelope, minimum, root_options
from tgr18_search import TYPES, Planner, profile_options, assignment


class Theory(unittest.TestCase):
    def test_profile_envelope(self):
        # All integer spacings with fixed mass 20, radius 3, TV 4.
        w = [7,5,4,2,2]
        top = envelope(w,3)
        self.assertEqual(top,[7,5,4,3,1])
        count = 0
        for v in product(range(1,8),repeat=5):
            if sorted(v,reverse=True) != list(v) or sum(v) != 20 or max(curve(v)) != 4:
                continue
            count += 1
            self.assertTrue(all(a <= b for a,b in zip(curve(v),curve(top))))
            lo,hi = [0,0,0,1,1],[0,1,1,1,1]
            self.assertLessEqual(solve(v,lo,hi)["value"],solve(top,lo,hi)["value"])
        self.assertGreater(count,1)
        self.assertRaises(ValueError, envelope,w,1)

    def test_shared_root(self):
        groups = [[(0,"a"),(1,"a"),(2,"b")],[(3,"b")]]
        records = {"a":(1,0,0,1,1),"b":(2,0,0,1,1)}
        a,b = [4,1,1,4],[4,2,4,4]
        self.assertEqual(minimum(groups,records,a),1)
        self.assertEqual(minimum(groups,records,a,b),-3)
        self.assertEqual(minimum(groups,records,a,a),0)
        self.assertEqual(dict(root_options(((1,1,4),(2,2,1))))[3],-2)

    def test_enumerated_labelings(self):
        rng = Random(180)
        for _ in range(100):
            groups, sizes, n = [], Counter(), 0
            for _ in range(rng.randint(1,4)):
                block = []
                for _ in range(rng.randint(1,3)):
                    block.append((n,rng.randrange(3)))
                    n += 1
                groups.append(block)
                sizes.update({k for i,k in block})
            rec = {k:(m,0,0,*sorted([rng.randrange(m+1),rng.randrange(m+1)]))
                   for k,m in sizes.items()}
            a,b = [[rng.randint(1,4) for _ in range(n)] for _ in range(2)]
            vals = []
            for x in product([0,1],repeat=n):
                hits = Counter(k for g in groups for k in {j for i,j in g if x[i]})
                if all(l <= hits[k] <= h for k,(_,_,_,l,h) in rec.items()):
                    v,w = [sum(max(y[i]*x[i] for i,k in g) for g in groups) for y in (a,b)]
                    vals.append((v,v-w))
            self.assertEqual(min(z[0] for z in vals),minimum(groups,rec,a))
            self.assertEqual(min(z[1] for z in vals),minimum(groups,rec,a,b))
            self.assertEqual(max(z[1] for z in vals),-minimum(groups,rec,b,a))


class Ledger(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc = json.loads((DIR/"receipt.json").read_text())
        cls.rows = inputs()[0]

    def test_search_certificates(self):
        self.assertEqual(digest((PREV/"receipt.json").read_text(encoding="utf-8").encode()),PIN)
        for fold in self.doc["folds"]:
            grid = fold["candidates"]
            self.assertEqual(set(grid),{"".join(x) for x in product("zlb",repeat=len(fold["active"]))})
            for code,row in grid.items():
                self.assertEqual(row["margin"],min(row["worst"].values()))
            for tag,key in fold["winner_codes"].items():
                order = ("absolute","margin") if tag=="absolute" else ("margin","absolute")
                def score(r):
                    return r[order[0]],r[order[1]],F(r["value"]),-r["prompt"]
                self.assertEqual(score(grid[key]),max(map(score,grid.values())))
                self.assertEqual(grid[key]["order"],fold["reports"][tag]["ordered_sha256"])
                for ref in TYPES[:2]:
                    self.assertEqual(grid[key]["worst"][ref],
                                     fold["pairs"][tag+"_vs_"+ref]["count_bounds"][0])
            self.assertEqual(fold["audit"]["failures"],[])
            self.assertEqual(max(F(x["value"]) for x in grid.values()),
                             F(fold["selected"]["band"]["value"]))

    def test_fast_path(self):
        self.assertRaises(ValueError, Planner, self.rows)
        masked = tuple(r._replace(credit=None) for r in self.rows)
        labels = split(masked, PREV/"folds.txt")
        words = dictionary(masked, family=True)
        keys = sorted(words)
        base = dict(zip(keys,from_lengths([len(words[k]) for k in keys],True)["z"]))
        obs = positives(r for r in self.rows if not r.replay and labels[r.root] == 1)
        boxes,_ = calibrate(keys, counts(masked), labels, 0, obs)
        cases = suite(keys,words,prior(masked,"family")[0])
        options = profile_options(cases,boxes,base)
        scores,_ = assignment(options, ("linear","band","zeta","linear","zeta","zeta"))
        fast = Planner(masked)
        order = fast.plan(scores)
        self.assertEqual(order, masked_plan(masked,scores))
        self.assertEqual(digest(canonical(order)),self.doc["folds"][0]["candidates"]["lbzl"]["order"])

    def test_pooled_intervals(self):
        for name, pair in self.doc["pooled"].items():
            a,b = pair["count_bounds"]
            self.assertLessEqual(a,pair["known_delta"])
            self.assertLessEqual(pair["known_delta"],b)
            x,y = map(F,pair["paired"])
            self.assertLessEqual(x,F(pair["known_delta"],47660))
            self.assertLessEqual(F(pair["known_delta"],47660),y)
            self.assertEqual([a,b],[sum(f["pairs"][name]["count_bounds"][j]
                                         for f in self.doc["folds"]) for j in (0,1)])


if __name__ == "__main__":
    unittest.main()
