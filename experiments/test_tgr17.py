"""Independent checks of the spacing theorem, finite sampling and ledger lineage."""
from fractions import Fraction as F
from itertools import combinations, permutations, product
import json
from math import comb
from random import Random
import unittest

from tgr13_controller import inputs
from tgr13_ingest import digest
from tgr14_languages import dictionary, prior
from tgr15_game import matrix_game
from tgr16_game import center, dot, game
from tgr17 import DIR, PREV, PIN, suite
from tgr17_calibration import audit, calibrate, counts, interval, positives, split, tail
from tgr17_game import curve, shapes, solve, tv_range, worst_gap


class Spacing(unittest.TestCase):
    def test_box_vertices(self):
        rng = Random(170)
        for n in (2, 3, 4):
            for _ in range(15):
                raw = [F(rng.randint(1, 15)) for i in range(n)]
                w = [a/sum(raw) for a in raw]
                pairs = [sorted([F(rng.randrange(11),10), F(rng.randrange(11),10)])
                         for i in range(n)]
                lo, hi = zip(*pairs)
                vertices = product(*pairs)
                actions = list(permutations(center(w)))
                columns = [[dot(x, u) for x in actions] for u in vertices]
                self.assertEqual(solve(w, lo, hi)["value"], matrix_game(columns)[0])

    def test_common_radius(self):
        w = [F(x, 20) for x in (8, 7, 3, 2)]
        for g in product([F(0), F(1, 4), F(1)], repeat=4):
            e = F(1, 8)
            sol = solve(w, [max(0,x-e) for x in g], [min(1,x+e) for x in g])
            self.assertEqual(sol["value"], game(w,g,e)["value"])

    def test_sharp_directional_bounds(self):
        a = [F(x, 20) for x in (8, 6, 5, 1)]
        b = [F(x, 20) for x in (9, 5, 3, 3)]
        for e in (F(0), F(1, 8), F(2, 3)):
            values = []
            for g in product([F(0), F(1, 2), F(1)], repeat=4):
                l = [max(0,t-e) for t in g]
                h = [min(1,t+e) for t in g]
                values.append(solve(a,l,h)["value"]-solve(b,l,h)["value"])
            self.assertEqual(max(values), worst_gap(a,b,e))
            self.assertEqual(min(values), -worst_gap(b,a,e))
        self.assertGreater(worst_gap(a,b), 0)
        self.assertGreater(worst_gap(b,a), 0)

    def test_envelopes(self):
        w = [F(x, 60) for x in [15, 13, 11, 9, 7, 5]]
        profiles = shapes(w)
        for v in profiles.values():
            self.assertEqual(sum(v), sum(w))
            self.assertEqual(max(curve(v)), max(curve(w)))
        for v in ("cap", "chord"):
            self.assertEqual(max(profiles[v]), max(w))
            self.assertEqual(min(profiles[v]), min(w))
        self.assertEqual(worst_gap(w, profiles["cap"]), 0)
        self.assertEqual(worst_gap(profiles["chord"], w), 0)
        self.assertGreater(worst_gap(profiles["cap"], w), 0)
        self.assertRaises(ValueError, solve, w, [1]*6, [0]*6)

    def test_tv_extrema(self):
        w = [F(x,24) for x in (10,8,4,2)]
        lo, hi = [F(0),F(3,4),F(1,3),F(0)], [F(1,4),F(1),F(1,2),F(1)]
        v = tv_range(w, lo, hi)
        choices = []
        for a,b,c in product(range(13),repeat=3):
            d = 24-a-b-c
            if a >= b >= c >= d >= 0:
                z = [F(x,24) for x in (a,b,c,d)]
                if max(curve(z)) == max(curve(w)):
                    choices.append(solve(z,lo,hi)["value"])
        self.assertEqual([min(choices),max(choices)], [v["lower"],v["upper"]])


class Calibration(unittest.TestCase):
    def test_exhaustive_subsets(self):
        for n in range(1,9):
            for m in range(n+1):
                for k in range(n+1):
                    obs = [sum(i<k for i in s) for s in combinations(range(n),m)]
                    for x in range(m+1):
                        self.assertEqual(tail(n,k,m,x), sum(v>=x for v in obs))
                    for d in [5,20]:
                        missed = 0
                        for x in obs:
                            a,b = interval(n,m,x,d)
                            missed += not a <= k-x <= b
                        self.assertLessEqual(d*missed, 2*comb(n,m))

    def test_quarantine(self):
        mapping = {"a":0,"b":1}
        with self.assertRaises(ValueError):
            calibrate(["k"], {"k":set(mapping)}, mapping, 0, {("k","a")})
        with self.assertRaises(ValueError):
            audit({}, mapping, 0, {("k","b")})
        self.assertEqual(interval(40,0,0,40), (0,40))

    def test_pinned_receipt(self):
        rows, _ = inputs()
        doc = json.loads((DIR/"receipt.json").read_text())
        self.assertEqual(digest((PREV/"receipt.json").read_text(encoding="utf-8").encode()), PIN)
        labels = split(rows, DIR/"folds.txt")
        words = dictionary(rows, family=True)
        keys = sorted(words)
        cases = suite(keys, words, prior(rows, "family")[0])
        for f, fold in enumerate(doc["folds"]):
            train = positives(r for r in rows if not r.replay and labels[r.root] != f)
            test = positives(r for r in rows if not r.replay and labels[r.root] == f)
            self.assertFalse({r for _,r in train} & {r for _,r in test})
            boxes, rec = calibrate(keys, counts(rows), labels, f, train)
            self.assertEqual(rec, fold["calibration"])
            self.assertEqual(audit(rec, labels, f, test)["failures"], fold["audit"]["failures"])
            for length, (block, arms, _) in cases.items():
                lo, hi = zip(*(boxes[k] for k in block))
                for name,w in arms.items():
                    cert = fold["games"][name]["blocks"][str(length)]
                    u = [max(x,min(F(cert["level"]),y)) for x,y in zip(lo,hi)]
                    self.assertEqual(dot(center(w),sorted(u,reverse=True)), F(cert["value"]))
        self.assertEqual(sum(f["audit"]["roots"] for f in doc["folds"]),11915)
        for pair in doc["pooled"].values():
            lo, hi = map(F,pair["paired"])
            self.assertLessEqual(lo,F(pair["known_delta"],47660))
            self.assertLessEqual(F(pair["known_delta"],47660),hi)


if __name__ == "__main__":
    unittest.main()
