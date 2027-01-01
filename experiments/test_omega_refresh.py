"""Independent checks for the adaptive stopping game and its online policies."""

from fractions import Fraction as F
from itertools import product
import json
import random
import unittest

from omega_adaptive import balanced
from omega_channel import respond_to_signal
from omega_leakage_proof import LIMIT, MODES, actions, primary
from omega_refresh import DIR, RHO, verify_report
from omega_refresh_policy import Selector
from omega_stop_path import TRIPLES, chance, label, play, posterior, state, transcript
from omega_stop_pool import ALLOWANCES, POOLED, joint_bound, joint_solve
from omega_stop_witness import EXAMPLES, coefficients, omission_scores, power_upper, should_keep
from omega_stopping import (P, Q, UNEDITED, bound, check_lift, compare_coin, moment, price_interval,
                            stop_game)


class TwoLevelTests(unittest.TestCase):
    def test_all_failure_sequences(self):
        for n in range(1, 9):
            for k in range(1, n+1):
                lengths = balanced(n, k)
                x = F(3, 7)
                raw = scheduled = F(0)
                for seq in product((0, 1), repeat=n):
                    count = sum(seq)
                    weight = x**(n-count)*(1-x)**count
                    raw += weight*P**min(k, count)
                    pos = occupied = 0
                    for d in lengths:
                        occupied += int(any(seq[pos:pos+d]))
                        pos += d
                    scheduled += weight*P**occupied
                self.assertEqual(raw, moment(n, k, x)[0])
                self.assertEqual(raw, state(n, k, x)[2])
                self.assertEqual(raw < scheduled, 1 < k < n)

    def test_information_identity(self):
        for n, k in ((3, 2), (4, 1), (4, 4), (7, 3), (11, 4)):
            last = F(-1)
            for x in (F(1, 10), F(1, 3), F(1, 2), F(7, 8)):
                row = transcript(n, k, x)
                lo, hi, slope = price_interval(n, k, x)
                self.assertGreater(slope, last)
                last = slope
                self.assertEqual(row["score"], slope)
                self.assertLessEqual(max(lo, row["bits"][0]), min(hi, row["bits"][1]))
                self.assertEqual(row["expected_draws"], k)

    def test_bayes_transitions(self):
        # Directly reconstruct the next prior on all five labels.
        x = F(3, 7)
        for n in range(2, 10):
            for k in range(2, n+1):
                hi, lo = posterior(n, k, x)
                incoming = hi*x/(3*hi*x+2*lo)
                next_hi, next_lo = posterior(n-1, k, x)
                f = chance(n-1, k, x, incoming)
                for i in range(5):
                    actual = sum(((1-f)/10+f*(s == TRIPLES[0]))*
                                 (next_hi if i in s else next_lo) for s in TRIPLES)
                    self.assertEqual(actual, incoming if i < 3 else (1-3*incoming)/2)

    def test_exact_stopping_paths(self):
        for name in UNEDITED:
            check_lift(name)
            for n, k in ((4, 2), (8, 4), (4, 4), (7, 1)):
                x = stop_game(n, k, F(k, 4))["proof"]["right"]
                for seed in range(12):
                    rows = list(play(name, RHO, n, k, x, random.Random(seed)))
                    self.assertEqual(len(rows), n)
                    self.assertEqual(sum(row[-1] for row in rows), k-1)
                    for j, (ids, s, b, q, refresh) in enumerate(rows):
                        if not s:
                            self.assertTrue(j > 0 and rows[j-1][2:4] == (b, q))
                        else:
                            gaps = omission_scores(b, q)
                            for a, gap in zip(actions("individual")[-1], gaps):
                                omitted = next(i for i in range(5) if i+10 not in a.ids)
                                self.assertEqual(gap, MODES[name][0].base-2*RHO+RHO*(omitted not in s))
                        if not refresh and j+1 < n:
                            self.assertEqual(rows[j+1][0], ids)

    def test_price_boundaries(self):
        self.assertEqual(stop_game(4, 2, 0)["upper"], Q)
        self.assertEqual(stop_game(4, 2, 2)["lower"], 0)
        self.assertRaises(ValueError, stop_game, 3, 4, 1)
        self.assertRaises(ValueError, stop_game, 3, 2, 0.25)
        self.assertRaises(ValueError, bound, 4, 2, 1, {"endpoint": "public"})
        self.assertRaises(ValueError, bound, 4, 2, 1, {"left": "9/10", "right": "19/20"})

    def test_pooled_tangents(self):
        for b in ALLOWANCES:
            proof, result = joint_solve(b)
            self.assertLess(result[1]-result[0], F(1, 10**13))
            proof["right"] = F(1, 5)
            self.assertRaises(ValueError, joint_bound, b, proof)


class FeedbackTests(unittest.TestCase):
    def test_near_zero_leakage(self):
        bits = F(1, 10**30)
        proof = stop_game(4, 2, bits)["proof"]
        player = Selector("direct", 4, 2, bits, RHO, random.Random(11))
        self.assertEqual(player.x, proof["right"] if proof["right"] < 1 else proof["left"])
        self.assertTrue(0 < player.x < 1)
        comp, law = respond_to_signal("direct", RHO, (0, 0))
        self.assertEqual(sum(player.observe(comp, law) for _ in range(4)), 1)

    def test_online(self):
        rng = random.Random(11)
        for name, n, k, b, radius, pooled in [
                ("direct", 8, 3, 1, RHO, False), ("specialist", 3, 2, F(1, 2), POOLED, True),
                ("direct", 4, 2, 0, 0, False), ("direct", 5, 2, 3, LIMIT, False),
                *(("specialist_pm1", 3, 2, v, rho, p) for p, rho, v, _, _ in EXAMPLES)]:
            for i in range(6):
                player = Selector(name, n, k, b, radius, rng, pooled)
                count = 1
                for j in range(n):
                    r = LIMIT if pooled and i%2 else radius
                    comp, law = respond_to_signal(name, r, (int(name == "specialist_pm1" and i%2),
                                                            label(TRIPLES[i])))
                    self.assertEqual(len(player.records), 4)
                    count += player.observe(comp, law, r)
                self.assertIsNone(player.records)
                self.assertEqual(count, k)
                self.assertRaises(ValueError, player.observe, comp, law, r)

    def test_fractional_coin(self):
        class Prefix:
            def __init__(self, z):
                self.z = z

            def getrandbits(self, n):
                return int(self.z*(1 << n))

        for u in (F(1, 4), F(7, 8)):
            # The keep threshold is sqrt(1/4)=1/2.
            self.assertEqual(compare_coin(F(1, 4), F(1, 2), F(0), F(1), Prefix(u)), u > F(1, 2))
        self.assertEqual(power_upper(-3), F(1, 8))

    def test_noncanonical_response(self):
        rng = random.Random(8)
        for args in EXAMPLES:
            p, r, _, t, price = args
            two, keep, _ = coefficients(p, r, t, price)
            self.assertGreaterEqual(two, keep)
            for j in range(10):
                _, q = respond_to_signal("specialist_pm1", r, (0, j))
                _, other = respond_to_signal("specialist_pm1", r, (1, j+100))
                law = [(a+3*b)/4 for a, b in zip(q, other)]
                comp = rng.choice(list(primary("individual")))
                gaps = omission_scores(comp, law)
                self.assertIsInstance(should_keep(args, gaps, j%5, r, rng), bool)

    def test_replay_and_tampering(self):
        data = json.loads((DIR/"receipt.json").read_text(encoding="utf-8"))
        verify_report(data)
        self.assertEqual(len(data["fixed"]), 108)
        self.assertEqual(len(data["pooled"]), 6)
        self.assertEqual(len(data["reversals"]), 5)
        data["fixed"][1]["upper"] = "0"
        self.assertRaises(ValueError, verify_report, data)


if __name__ == "__main__":
    unittest.main()
