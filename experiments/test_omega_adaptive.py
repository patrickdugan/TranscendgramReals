"""Independent sequential, joint-budget and finite transcript tests for OMEGA-10."""

from fractions import Fraction as F
from itertools import product
import json
import random
import unittest

from omega_adaptive import (DIR, SHIFT, SPECIAL, balanced, check_cutoff, evaluate, experiment,
                            mixed, partitions, verify_report)
from omega_allocation import (Block, Schedule, TOL, account, atoms, certify, solve, totals)
from omega_bounds import dot, tv
from omega_channel import canonical_response, images
from omega_joint_face import BASE, LEFT, RIGHT, face
from omega_leakage import RADIUS, game
from omega_leakage_proof import GAMES, LIMIT, actions, language, primary
from omega_rate import distribution, log2_bounds
from omega_transcript import (RATES, STAGE, adaptive_play, adaptive_witness, answer, branches,
                              play)


def receipt():
    return json.loads((DIR/"receipt.json").read_text(encoding="utf-8"))


class AllocationTests(unittest.TestCase):
    def test_tensorization(self):
        for name in GAMES:
            for rho in (F(0), SHIFT, LIMIT):
                s = experiment((3, 3, 3), F(3, 2), False, rho, name)
                v = solve(s)
                old = game(name, rho, F(1, 2))
                self.assertLessEqual(max(v["lower"], old["lower"]), min(v["upper"], old["upper"]))

    def test_adaptive_shift_and_reuse(self):
        cap, pool = [solve(experiment((1,)*8, 8, p, F(1, 32))) for p in (False, True)]
        self.assertLess(pool["upper"], 0)
        self.assertGreater(cap["lower"], 0)
        for pooled in (False, True):
            fresh = solve(experiment((1,)*8, 1, pooled))
            replay = solve(experiment((8,), 1, pooled))
            self.assertGreater(fresh["lower"], 0)
            self.assertLess(replay["upper"], 0)
            tie = evaluate((3, 3), 0, pooled)
            check_cutoff(tie, (3, 3), 0, pooled)
            self.assertEqual(tie[0]["schedule"]["blocks"][0][1], LIMIT)

    def test_hard_limits_and_permutations(self):
        for pooled in (False, True):
            s = mixed(pooled)
            v = solve(s)
            other = solve(Schedule(reversed(s.blocks), s.bits, pooled))
            self.assertLess(abs(v["lower"]-other["lower"]), TOL)
            info, shift, _ = totals(s, account(s, v["proof"]["channel"]))
            self.assertLessEqual(info, s.bits)
            self.assertLessEqual(shift, s.tv)
            self.assertEqual(float(info), 1)
            self.assertRaises(ValueError, certify, Schedule(s.blocks, F(1, 2), pooled), v["proof"])
        self.assertRaises(ValueError, experiment, (), 0, False)
        self.assertRaises(ValueError, experiment, (1,), -1, False)
        self.assertRaises(ValueError, experiment, (1,), 0.5, False)
        self.assertRaises(ValueError, Block, SPECIAL, F(1, 16))
        self.assertRaises(ValueError, Block, SPECIAL, F(0), 0)
        self.assertRaises(ValueError, balanced, 3, 4)

    def test_balance_is_minimax(self):
        self.assertEqual(len(list(partitions(11, 4))), 11)
        for flag in (False, True):
            for n, k in ((8, 3), (9, 2)):
                v = solve(experiment(balanced(n, k), 1, flag))
                for lengths in partitions(n, k):
                    other = solve(experiment(lengths, 1, flag))
                    self.assertGreaterEqual(v["upper"], other["lower"])

    def test_joint_face_and_cutoff(self):
        region = face()
        lo, hi = region["tv_price"]
        for rate, rho in product((F(1, 2), F(9, 10), F(6, 5)), (F(9, 320), F(1, 32), F(3, 80))):
            actual = solve(experiment((2,)*5, 5*rate, True, rho))
            self.assertGreaterEqual(actual["upper"], BASE-rate/LEFT-hi*rho)
            self.assertLessEqual(actual["lower"], BASE-rate/RIGHT-lo*rho)
        data = receipt()
        for i, rate in ((6, F(1, 2)), (9, F(1))):
            a, b = [F(p["schedule"]["blocks"][0][1]) for p in data["cutoffs"][i]]
            self.assertLessEqual(a, (BASE-rate/RIGHT)/lo)
            self.assertGreaterEqual(b, (BASE-rate/LEFT)/hi)

    def test_joint_shift_by_exhaustion(self):
        # With no bits, independently enumerate vertices of the two-block
        # budget polytope (one fixed endpoint and one interpolated cost).
        s = Schedule([Block(SPECIAL, F(1, 32), 3), Block("direct", RADIUS)], 0, True)
        options = []
        for b, row in zip(s.groups, s.rows):
            options.append([(b.length*a.radius, b.length*sum(a.costs)/5) for a in row])
        costs = []
        for x, y in (options, options[::-1]):
            for (r, c), (u, d), (v, e) in product(x, y, y):
                if r+u <= s.tv:
                    costs.append(c+d)
                if r+u < s.tv < r+v:
                    costs.append(c+d+(s.tv-r-u)*(e-d)/(v-u))
        self.assertEqual(solve(s)["lower"], min(costs)/s.rounds)

    def test_replay_and_tampering(self):
        data = receipt()
        verify_report(data)
        self.assertEqual(len(data["samples"]), 320)
        self.assertEqual(len(data["balance"]), 22)
        self.assertEqual(len(data["cutoffs"]), 10)
        data["samples"][0]["proof"]["channel"][0][0]["weight"] = "1/2"
        self.assertRaises(ValueError, verify_report, data)
        s = experiment((1, 2, 3, 5), 2, True)
        proof = solve(s)["proof"]
        proof["tv_price"] = "0"
        self.assertRaises(ValueError, certify, s, proof)


class TranscriptTests(unittest.TestCase):
    def test_replay_paths(self):
        rng = random.Random(10)
        for s in (mixed(True), experiment((1, 2, 5), 2, False)):
            path = list(play(s, solve(s)["proof"], rng))
            self.assertEqual(len(path), s.rounds)
            j = 0
            for b in s.blocks:
                ids, signal, comparator, q = path[j]
                self.assertIsNotNone(signal)
                self.assertIn(comparator, primary(b.layout))
                self.assertTrue(min(q) >= 0 and sum(q) == 1)
                for row in path[j+1:j+b.length]:
                    self.assertEqual(row, (ids, None, comparator, q))
                j += b.length

    def test_ring_responses(self):
        for name in GAMES:
            for r in (F(0), F(1, 32), LIMIT):
                b = Block(name, r, layout="ring")
                a = next(a for row in actions("ring") for a in row if a.ids == (0, 6, 8))
                nominal = language(name, 0, ring=True)[2]
                for j in (0, 1):
                    ids, q = answer(b, False, (0, j))
                    self.assertEqual(tv(nominal, q), r)
                    comp = primary("ring")[ids]
                    cost = sum(x*(((a.solved >> i) & 1)-((comp.solved >> i) & 1))
                               for i, x in enumerate(q))
                    self.assertEqual(cost, atoms(b, False)[0].costs[0])

    def test_conditional_leakage(self):
        # Each masked signal alone is independent of a reused omission.
        # Together they determine it. The second conditional increment is log2(5).
        cases = [(a, k, (a+k) % 5) for a in range(5) for k in range(5)]
        for j in (1, 2):
            self.assertEqual(len({(x[0], x[j]) for x in cases}), 25)
        self.assertTrue(all((z-y) % 5 == a for a, y, z in cases))
        self.assertGreater(log2_bounds(F(5))[0], 2)

    def test_signal_dependent_strategy(self):
        record = adaptive_witness()
        channels = [row["channel"][0] for row in record["games"]]
        prob = record["branch_probabilities"]
        self.assertEqual(sum(prob)/5, F(2, 5))
        self.assertGreater(prob[0]-prob[1], F(3, 10))
        # Expand every first-stage output, conditional on the five fresh draws,
        # and verify both follow-up rate assignments from the task tables.
        block = actions("individual")[-1]
        values, rates = [], []
        for channel in channels:
            information = cost = F(0)
            for item in channel:
                j, wt = item["atom"], item["weight"]
                mode = atoms(STAGE, False)[j].mode
                order = canonical_response(SPECIAL, RADIUS, mode)[2][-1]
                p = distribution(item["tickets"])
                for label in range(240):
                    ids, q = answer(STAGE, False, (j, label))
                    comparator = primary("individual")[ids]
                    posterior = [p[order.index(images(a.ids)[label])] for a in block]
                    self.assertEqual(sum(posterior), 1)
                    information += wt*sum(v*log2_bounds(5*v)[1] for v in posterior if v)/240
                    gaps = [sum(x*(((a.solved >> h) & 1)-((comparator.solved >> h) & 1))
                                for h, x in enumerate(q)) for a in block]
                    cost += wt*dot(posterior, gaps)/240
            values.append(cost)
            rates.append(information)
        for label in range(240):
            schedule = (0,)+branches((0, label))
            self.assertEqual(sum(RATES[i] for i in schedule), 3)
            self.assertLessEqual(sum(rates[i] for i in schedule), 3)
            self.assertEqual(sum(values[i] for i in schedule)/3, record["upper"])
        self.assertEqual(len(list(adaptive_play(channels, random.Random(3)))), 3)


if __name__ == "__main__":
    unittest.main()
