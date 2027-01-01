"""Independent small-game enumeration and leakage, score, and replay checks."""
from fractions import Fraction as F
from itertools import permutations, product
import json
from random import Random
import unittest

from tgr13_controller import inputs, plan
from tgr13_ingest import digest
from tgr14 import schedule_summary
from tgr14_languages import dictionary, prior
from tgr15_game import from_lengths, matrix_game
from tgr16 import DIR, PREV, PIN, grounded, masked_plan, signals
from tgr16_game import center, certify, dot, game


class Theory(unittest.TestCase):
    def test_exact_matrix(self):
        rng = Random(16)
        for n in (2, 3, 4):
            for _ in range(10):
                g = [F(rng.randrange(9), 8) for i in range(n)]
                raw = [rng.randrange(1, 12) for i in range(n)]
                w = [F(a, sum(raw)) for a in raw]
                e = F(rng.randrange(6), 10)
                vertices = list(product(*[(max(F(0), a-e), min(F(1), a+e)) for a in g]))
                rows = list(permutations(center(w)))
                matrix = [[dot(r, u) for r in rows] for u in vertices]
                sol = game(w, g, e)
                self.assertEqual(sol["value"], matrix_game(matrix)[0])
                self.assertEqual(sol["pure_value"], max(min(x) for x in zip(*matrix)))
                self.assertGreaterEqual(sol["value"], sol["tier_value"])
                self.assertGreaterEqual(sol["tier_value"], sol["pure_value"])

    def test_strict_threshold(self):
        g = [F(1, 5), F(4, 5)]
        w = [F(1, 3), F(2, 3)]
        for e in [F(0), F(1, 5), F(3, 10), F(2, 5)]:
            self.assertEqual(game(w, g, e)["value"], max(0, (F(3, 5)-2*e)/6))
        self.assertEqual(game([1, 1], g, 0)["value"], 0)
        self.assertEqual(game([1], [1], F(1, 3))["value"], 0)
        self.assertRaises(ValueError, game, w, g, -1)

    def test_hedge_and_tamper(self):
        w, g, e = [F(1, 2), F(3, 10), F(1, 5)], [1, F(1, 2), 0], F(1, 3)
        sol = game(w, g, e)
        self.assertEqual(sol["value"], F(2, 45))
        self.assertEqual(sol["pure_value"], F(7, 180))
        self.assertRaises(ValueError, certify, w, g, e, dict(sol, value=1))
        self.assertRaises(ValueError, certify, w, g, e, dict(sol, policy=[1, 0, -1]))
        self.assertRaises(ValueError, certify, w, g, e, dict(sol, adversary=[0, 0, 1]))

    def test_no_signal(self):
        sol = game([F(1, 3), F(1, 6), F(1, 2)], [F(1, 2)]*3, F(1, 10))
        self.assertEqual(sol["policy"], [0]*3)
        self.assertLess(sol["pure_value"], 0)


class Ledger(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, src = inputs()
        cls.words = dictionary(cls.rows, family=True)
        cls.keys = sorted(cls.words)
        cls.prob = prior(cls.rows, "family")[0]
        cls.counts = json.loads((DIR/"counts.json").read_text())
        cls.doc = json.loads((DIR/"receipt.json").read_text())
        cls.meta = {r.cls: (r.skill, r.family) for r in cls.rows}
        cls.dev = src["evidence"]["dev"]
        cls.signals, cls.matched = signals(cls.meta, cls.dev, cls.counts)

    def test_grounding(self):
        self.assertEqual(digest((PREV/"receipt.json").read_text(encoding="utf-8").encode()), PIN)
        self.assertEqual({k:v for k,v in self.matched.items() if k != "matched_keys"},
                         dict(matched_classes=72, matched_families=13,
                                          matched_bits=49, total_bits=72, positive_counts=144))
        self.assertTrue(self.matched.items() <= self.doc["coverage"].items())
        self.assertEqual(self.doc["coverage"]["robust_changed"], 45)
        self.assertRaises(ValueError, signals, self.meta, self.dev, self.counts[::-1])
        other, _ = signals(self.meta, {}, self.counts)
        self.assertEqual(other["structure"], self.signals["structure"])
        self.assertEqual(set(other["dev"].values()), {F(1, 2)})
        self.assertRaises(ValueError, masked_plan, self.rows, {})

    def test_rank_band_and_ties(self):
        for label, s in self.signals.items():
            profiles, bounds = grounded(self.keys, self.words, self.prob, s)
            if label == "dev":
                mid = from_lengths([len(self.words[k]) for k in self.keys], True)["z"]
                for tag in ("robust", "robust_rank"):
                    self.assertTrue(all(profiles[tag][k] == x for k, x in zip(self.keys, mid)
                                        if k not in self.matched["matched_keys"]))
            self.assertEqual(bounds["totals"]["1/2"]["value"], 0)
            for e, row in bounds["totals"].items():
                self.assertEqual(F(self.doc["bounds"][label]["totals"][e]["value"]), row["value"])
            for length in set(map(len, self.words.values())):
                group = [k for k in self.keys if len(self.words[k]) == length]
                a = sum(len(w) > length for w in self.words.values())
                lo, hi = F(a, 542), F(a+len(group)-1, 542)
                for name, v in profiles.items():
                    self.assertEqual(sum(v[k] for k in group)/len(group), (lo+hi)/2)
                    self.assertTrue(all(lo <= v[k] <= hi for k in group))
                    if name != "shuffle":
                        self.assertEqual(len({(s[k], v[k]) for k in group}), len({s[k] for k in group}))

    def test_baselines(self):
        mid = dict(zip(self.keys, from_lengths([len(self.words[k]) for k in self.keys], True)["z"]))
        redacted = [r._replace(credit=None) for r in self.rows]
        for mode, order in (("inherited", plan(class_scores=mid)), ("masked", masked_plan(redacted, mid))):
            key = self.doc["comparisons"][mode]["dev"]["robust"]["base"]
            self.assertEqual(schedule_summary(order, self.rows), self.doc["schedules"][key])


if __name__ == "__main__":
    unittest.main()
