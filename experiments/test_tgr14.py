"""Independent finite checks for serialization, policy sensitivity and support."""
from fractions import Fraction as F
from itertools import product
import json
from types import SimpleNamespace
import unittest

from tgr13_controller import inputs, plan
from tgr13_ingest import canonical, digest
from tgr13_priors import prior as exact
from tgr14 import DIR, paired, schedule_summary
from tgr14_languages import (UNIT, dictionary, frame_prefix, header_ratio, prepend,
                             prior, score_maps, tv_cap)


class Math(unittest.TestCase):
    def test_inverting_and_prepending(self):
        for n in range(1, 8):
            for x in range(1 << n):
                q = (UNIT << n)//((1 << n)+x)
                for h in ("", "0", "01", "1010", "1"*32):
                    a, b = prepend(q, h)
                    actual = F(UNIT << (len(h)+n), (int("1"+h, 2) << n)+x)
                    self.assertLessEqual(a, actual)
                    self.assertLessEqual(actual, b)
        self.assertRaises(ValueError, prepend, 0, "0")
        self.assertRaises(ValueError, header_ratio, "02")

    def test_bound_and_concentration(self):
        for h in ("", "00", "11", "010", "00000000"):
            for labels in product(range(2), repeat=4):
                words = [(h+format(i, "02b"), v) for i, v in enumerate(labels)]
                p, q = exact(words, mean=False), exact(words, True, False)
                tv = sum(abs(p[k]-q[k]) for k in p)/2
                self.assertLessEqual(tv, tv_cap(header_ratio(h), max(p.values())))
        # Extremal free boxes. Multiplying the tail by D attains the cap here.
        self.assertEqual(tv_cap(F(2), F(3, 4)), F(3, 20))
        self.assertLess(abs(tv_cap(F(9, 4))-F(1, 5)), F(1, 10**31))
        self.assertEqual(tv_cap(F(1)), 0)

    def test_rank_persistence(self):
        for h in ("", "01", "0"*80, "1"*110):
            z = exact([(h+w, w) for w in ("1", "00", "01")], True)
            self.assertGreater(z["1"], z["00"])
            self.assertGreater(z["00"], z["01"])
        self.assertRaises(ValueError, score_maps,
                          {"a": (F(1, 2), F(0), F(1)), "b": (F(1, 2), F(0), F(1))})

    def test_sharp_paired_exposure(self):
        rows = [SimpleNamespace(credit=v) for v in [None, None, 1, None, None]]
        a = {"r": {0: 4, 1: 1, 2: 2}, "s": {3: 1, 4: 3}}
        b = {"r": {0: 1, 1: 4, 2: 2}, "s": {3: 4, 4: 2}}
        values = []
        for i, j, u, v in product(range(2), repeat=4):
            flags = [i, j, 1, u, v]
            def score(t):
                return sum(max(x*flags[k] for k, x in root.items()) for root in t.values())
            values.append(F(score(b)-score(a), 8))
        self.assertEqual(paired(a, b, rows), [min(values), max(values)])


class Ledger(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, _ = inputs()
        cls.report = json.loads((DIR/"receipt.json").read_text(encoding="utf-8"))

    def test_frames(self):
        self.assertEqual(frame_prefix(self.rows), "01"+"0"*22)
        self.assertEqual(len(set(r.code for r in self.rows)), 13876)
        self.assertEqual(len({r.root for r in self.rows if not r.replay}), 11915)
        for family in (False, True):
            d = dictionary(self.rows, family=family)
            self.assertEqual(len(set(d.values())), 543)
            self.assertLessEqual(sum(F(1, 1 << len(w)) for w in d.values()), 1)
            self.assertEqual(d, dictionary(reversed(self.rows), family=family))
            # The wire header can always be stripped if the dictionary is fixed.
            stripped = [("001101"+w, k) for k, w in d.items()]
            self.assertEqual(exact([(w[6:], k) for w, k in stripped], True),
                             {k: row[1] for k, row in prior(self.rows, "family" if family
                                                           else "semantic")[0].items()})

    def test_joint_rank_formula(self):
        for name in ("family", "family_flip", "semantic", "semantic_flip"):
            p, _ = prior(self.rows, name)
            maps = score_maps(p)
            omega = maps["rank_o"]
            levels = sorted(set(omega.values()))
            cum = 0
            changed = 0
            for rank in levels:
                size = list(omega.values()).count(rank)
                changed += sum(F(j, len(p)-1) < rank for j in range(cum, cum+size))
                cum += size
            self.assertEqual(changed, sum(omega[k] != maps["rank_joint"][k] for k in p))
            self.assertEqual(changed, 194 if name.startswith("family") else 0)

    def test_semantic_header_limit(self):
        a, b = (score_maps(prior(self.rows, k)[0]) for k in ("semantic", "semantic_h32"))
        self.assertEqual(a["rank_z"], b["rank_z"])
        self.assertNotEqual(a["mass_o"], a["mass_z"])
        self.assertEqual(b["mass_o"], b["mass_z"])

    def test_baseline_and_controls(self):
        table = self.report["languages"]
        self.assertEqual(table["frame"]["scores"], dict(table["trailer"]["scores"],
                         ties_only=table["frame"]["scores"]["ties_only"]))
        self.assertEqual(table["frame"]["comparisons"]["beyond_ties"]["replaced_supervised"], 0)
        self.assertEqual(table["semantic_h32"]["scores"]["rank_z"],
                         table["semantic"]["scores"]["rank_z"])
        self.assertEqual(table["semantic_h32"]["comparisons"]["mass"]["replaced_supervised"], 0)
        self.assertEqual(table["semantic"]["comparisons"]["joint"]["replaced_supervised"], 0)
        self.assertEqual(table["family_h32"]["scores"]["rank_joint"],
                         table["family"]["scores"]["rank_joint"])
        self.assertEqual(table["family_h32"]["comparisons"]["mass"]["replaced_supervised"], 0)
        self.assertGreater(table["family"]["comparisons"]["joint"]["replaced_supervised"], 0)

    def test_rebuild_joint(self):
        scores = score_maps(prior(self.rows, "family")[0])["rank_joint"]
        waves = plan(class_scores=scores)
        summary = schedule_summary(waves, self.rows)
        key = digest(canonical([str(scores[k]) for k in sorted(scores)]))
        self.assertEqual(summary, self.report["schedules"][key])
        waves[0].append(waves[0][0])
        self.assertRaises(ValueError, schedule_summary, waves, self.rows)


if __name__ == "__main__":
    unittest.main()
