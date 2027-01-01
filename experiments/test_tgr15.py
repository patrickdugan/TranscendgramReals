"""Small exhaustive permutation games and the pinned offline certificates."""
import json
import unittest
from fractions import Fraction as F
from itertools import combinations, permutations, product

from tgr13_controller import FROZEN, PLAN, inputs, plan
from tgr13_ingest import canonical, digest
from tgr14 import schedule_summary
from tgr14_languages import dense, prior, score_maps
from tgr15 import DIR, PIN, PREV, values
from tgr15_game import (band, certify, combine, from_lengths, payoff, project, slots, solve, valid)


class Games(unittest.TestCase):
    def test_rearrange_and_orbit(self):
        u = [F(1, 5), F(3, 4), F(3, 4), F(0), F(1)]
        w = [F(x, 20) for x in [-3, 4, 2, -3, 0]]
        for labels in ([0]*5, [0, 1, 1, 0, 1], list(range(5))):
            ps = [p for p in permutations(range(5)) if valid(p, labels)]
            payoffs = [payoff(u, w, p) for p in ps]
            self.assertEqual(band(u, w, labels), [min(payoffs), max(payoffs)])
            mean = [sum(w[p[i]] for p in ps)/len(ps) for i in range(5)]
            self.assertEqual(mean, project(w, labels))
            for perm in ps:
                self.assertEqual(project([w[j] for j in perm], labels), mean)

    def test_private_hedging(self):
        labels = [0, 0]
        weights = [F(3, 4), F(1, 4)]
        rows = [[1, 0], [0, 1]]
        sol = solve(rows, weights, labels)
        self.assertEqual(sol["selector"], [F(1, 2)]*2)
        self.assertEqual(sol["value"], F(1, 2))
        self.assertEqual(max(band(r, weights, labels)[0] for r in rows), F(1, 4))
        self.assertRaises(ValueError, certify, rows, weights, labels, dict(sol, value=F(1, 4)))
        self.assertRaises(ValueError, combine, rows, [F(-1), F(2)])
        self.assertFalse(valid((0, 0), labels))

    def test_length_control(self):
        lengths = [2, 2, 1]
        # Words 00, 01, 1. Omega dense ranks [0,0,1], zeta ranks [1/2,0,1].
        self.assertEqual(from_lengths(lengths, True)["z"], [F(1, 4), F(1, 4), 1])
        self.assertEqual(from_lengths(lengths, True)["joint"], [0, 0, 1])
        self.assertEqual(from_lengths(lengths, False)["z"], [F(1, 2)]*3)
        self.assertEqual(from_lengths([2]*4, True)["joint"], [0]*4)

    def test_independent_grid(self):
        for labels in [[1, 1, 1], [1, 1, 2]]:
            w = [F(-3, 10), F(1, 5), F(1, 10)]
            rows = [[F(1), F(0), F(1, 2)], [F(0), F(1), F(1, 2)]]
            g = solve(rows, w, labels)
            brute = max(min(payoff(combine(rows, [t, 1-t]), w, pi)
                            for pi in permutations(range(3)) if valid(pi, labels))
                        for t in (F(j, 40) for j in range(41)))
            self.assertEqual(g["value"], brute)
            self.assertEqual(g["value"], 0)

    def test_slot_game(self):
        p, q = [F(1, 4)]*4, [F(v, 10) for v in [3, 1, 2, 4]]
        sets = list(combinations(range(4), 2))
        result = slots(p, q, 2)
        pay = [[sum(q[pi[i]] for i in s) for s in sets] for pi in permutations(range(4))]
        self.assertEqual(min(map(max, pay)), result["revealed"])
        self.assertEqual(max(map(min, zip(*pay))), result["blind_deterministic"])
        self.assertEqual(min(sum(row)/len(row) for row in pay), result["blind_private"])
        self.assertEqual(result["tie_gain"], F(1, 5))

    def test_no_free_signed_advantage(self):
        d = [F(1, 4), F(-1, 4), F(1, 8), F(-1, 8)]
        for u in product(range(2), repeat=4):
            lo, hi = band(u, d, [0]*4)
            self.assertLessEqual(lo, 0)
            self.assertGreaterEqual(hi, 0)
            self.assertEqual(lo == hi, len(set(u)) == 1)
        self.assertGreater(band([1, 0, 1, 0], d, [0, 1, 0, 1])[0], 0)


class Ledger(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc = json.loads((DIR/"receipt.json").read_text(encoding="utf-8"))
        cls.rows = inputs()[0]

    def test_lineage_and_guard(self):
        self.assertEqual(digest((PREV/"receipt.json").read_text(encoding="utf-8").encode()), PIN)
        for mode in self.doc["modes"].values():
            for trial in mode["revealed"].values():
                for tag in ("joint", "z"):
                    pair = trial[tag]
                    lo = F(pair["paired_exposure_delta"][0])
                    self.assertEqual(pair["guard"], pair["alternative" if lo > 0 else "base"])
            for tag, name in mode["zero_witness"].items():
                x = mode["revealed"][name][tag]
                self.assertEqual(x["guard"], x["base"])

    def test_reconstruct_primal_dual_certificates(self):
        from collections import Counter
        from tgr14_languages import dictionary
        words = dictionary(self.rows, family=True)
        keys = sorted(words)
        probs, _ = prior(self.rows, "family")
        p, q = ([probs[k][i] for k in keys] for i in (0, 1))
        maps = score_maps(probs)
        n = len(keys)
        strength = dense(Counter(r.cls for r in self.rows))
        neutral = [F(1, 2)]*n
        saved = {}
        for key, mode in self.doc["modes"].items():
            labels = [0]*n if key == "all" else [len(words[k]) for k in keys]
            portfolio = mode["portfolio"]
            for trial in mode["revealed"].values():
                self.assertTrue(valid(trial["permutation"], labels))
            arms = dict(neutral=neutral, frozen=neutral, large_first=[strength[k] for k in keys],
                        small_first=[1-strength[k] for k in keys])
            for tag in ("o", "z", "joint"):
                arms["mean_"+tag] = project([maps["rank_"+tag][k] for k in keys], labels)
                self.assertEqual(arms["mean_"+tag],
                                 from_lengths([len(words[k]) for k in keys], key == "length")[tag])
            matrix = []
            for name in portfolio["action_order"]:
                uid = portfolio["actions"][name]
                arm = FROZEN if name == "frozen" else PLAN
                self.assertEqual(uid, digest(canonical([arm, list(map(str, arms[name]))])))
                if uid not in saved:
                    waves = plan(arm, class_scores=dict(zip(keys, arms[name])))
                    self.assertEqual(schedule_summary(waves, self.rows),
                                     self.doc["schedules"][uid]["report"])
                    saved[uid] = values(self.rows, waves, keys)
                matrix.append(saved[uid])
            for name, w in [("omega", p), ("zeta", q), ("difference", [y-x for x,y in zip(p,q)])]:
                g = portfolio["games"][name]
                cert = dict(value=F(g["value"]), selector=list(map(F, g["selector"])),
                            adversary=[dict(a, probability=F(a["probability"])) for a in g["adversary"]])
                certify(matrix, w, labels, cert)


if __name__ == "__main__":
    unittest.main()
