"""Independent checks of the binary observations, policy, and minimax certificates."""

from copy import deepcopy
from fractions import Fraction as F
from itertools import product
import json
import math
import random
import unittest

from omega_channel import canonical_response
from omega_leakage_proof import actions
from omega_noise_game import BinarySelector, Game, LIMIT, P, Q, achieved, sample_bit, verify_tasks
from omega_noise_phase import transition
from omega_noise_upper import cover, node, prices, trees
from omega_noisy import DIR, R, UNEDITED, certify, games, phases, run


def report():
    return json.loads((DIR/"receipt.json").read_text(encoding="utf-8"))


class OutcomeTests(unittest.TestCase):
    def test_joint_success(self):
        for name in UNEDITED:
            verify_tasks(name)
            for r in (R, LIMIT):
                for e in (F(0), F(1, 4), F(1, 2)):
                    g = Game(name, 4, r, e)
                    law = canonical_response(name, r, 0)[0]
                    vals = []
                    for a in actions("individual")[-1]:
                        raw = sum(v for i, v in enumerate(law) if a.solved >> i & 1)
                        vals.append(e+(1-2*e)*raw)
                    b, c = g.passes
                    self.assertEqual(sorted(vals), [b]*3+[c]*2)

    def test_private_interface(self):
        rng = random.Random(12)
        cfg = {"base": "0", "extra": "1"}
        for n in (3, 4):
            for stream in product((False, True), repeat=n):
                selector = BinarySelector(n, cfg, rng)
                self.assertRaises(ValueError, selector.observe, 1)
                initial = selector.records
                flags = []
                for j, bit in enumerate(stream):
                    if not any(flags):
                        self.assertEqual(initial, selector.records)
                    self.assertEqual(len(selector.records), 4)
                    flags.append(selector.observe(bit))
                self.assertEqual(sum(flags), 1)
                self.assertEqual(flags.index(True)+1, n-2+all(stream[:n-2]))
                self.assertIsNone(selector.records)
                self.assertRaises(ValueError, selector.observe, True)

    def test_live_grid(self):
        rng = random.Random(242)
        for (g, _), row in zip(games(), report()["games"], strict=True):
            player = BinarySelector(g.n, row["policy"], rng)
            law = canonical_response(g.name, g.mean, 0)[0]
            count = 0
            for _ in range(g.n):
                bit = sample_bit(player.records, law, g.flip, rng)
                self.assertIs(type(bit), bool)
                count += player.observe(bit)
            self.assertEqual(count, 1)

    def test_sampling(self):
        records = actions("individual")[-1][0].ids
        law = canonical_response("direct", R, 0)[0]

        class Rand:
            def __init__(self, last):
                self.last = last

            def randrange(self, size):
                return self.last if size == 2 else 0

        self.assertNotEqual(sample_bit(records, law, F(1, 2), Rand(0)),
                            sample_bit(records, law, F(1, 2), Rand(1)))
        self.assertRaises(ValueError, sample_bit, records, law[:-1], F(0), Rand(0))
        self.assertRaises(ValueError, Game, "direct", 4, R, F(3, 4))
        self.assertRaises(ValueError, Game, "direct", 4, R, 0.1)

    def test_three_use_timing_control(self):
        rows = report()["games"]
        for blind, seen in ((25, 4), (26, 5), (55, 34), (56, 35)):
            a, b = rows[blind], rows[seen]
            self.assertEqual(F(a["policy"]["extra"]), 0)
            self.assertGreater(F(a["lower"]), F(a["balanced"][1]))
            self.assertGreater(F(b["lower"]), F(a["upper"]))


class CertificateTests(unittest.TestCase):
    def test_every_stopping_tree(self):
        # Enumerate even the off-path decisions of an unrestricted Boolean map.
        for n in (3, 4):
            g = Game("direct", n, R, F(1, 10))
            histories = [s for j in range(1, n-1) for s in product((0, 1), repeat=j)]
            laws = set()
            for bits in product((False, True), repeat=len(histories)):
                stop = dict(zip(histories, bits))
                pair = []
                for b in g.passes:
                    mass = [F(0)]*(n-1)
                    for u in product((0, 1), repeat=n-2):
                        j = next((j for j in range(1, n-1) if stop[u[:j]]), n-1)
                        mass[j-1] += b**sum(u)*(1-b)**(len(u)-sum(u))
                    while not mass[-1]:
                        mass.pop()
                    pair.append(tuple(mass))
                laws.add(tuple(pair))
            self.assertEqual(laws, {(l, h) for l, h, _ in trees(g)})

    def test_risk_against_changing_orientations(self):
        # Full enumeration of pairs of canonical score vectors and continuation corners.
        from itertools import combinations
        tri = tuple(combinations(range(5), 3))
        for j in (1, 2, 6, 7, 28, 31):
            row = report()["games"][j]
            g, bits = list(games())[j]
            proof = row["policy"]
            s = achieved(g, bits, proof)
            x, a, d = (float(F(proof[k])) for k in ("x", "base", "extra"))
            p1, p2 = .6+.4*x, .6+.4*x*x
            z = p2**-1*2**(-float(bits)+float(g.idle)*math.log2(p1)+float(s)*math.log2(x))
            l, h = map(float, g.passes)
            choices = [[(1., l) if i in t else (x, h) for i in range(5)] for t in tri]
            if g.idle:
                choices.append([(p1, h)]*5)
            for r, u in product(choices, repeat=2):
                for c in tri:
                    risk = sum(f*k*(p1*(1 if i in c else x)/p2)**(a+d*b*w)
                               for i, ((f, b), (k, w)) in enumerate(zip(r, u)))/5
                    self.assertLessEqual(risk, z+1e-12)

    def test_mesh_tamper(self):
        g = Game("direct", 4, R, F(0))
        self.assertEqual(prices(0), (0,)*4)
        self.assertRaises(ValueError, node, g, F(1), -1)
        self.assertRaises(ValueError, cover, g, F(1, 8), F(1), F(2), [(0, 0)])
        row = deepcopy(report()["games"][1])
        row["meshes"][0].pop()
        self.assertRaises(ValueError, certify, g, F(1, 8), row)
        row = report()["games"][5]
        row["meshes"][1][2][1] = -1
        self.assertRaises(ValueError, certify, *list(games())[5], row)

    def test_transition(self):
        current = report()["phases"]
        for i, (g, row) in enumerate(zip(phases(), current, strict=True)):
            a, b = transition(g, row)["bits"]
            self.assertTrue(0 < a < b < 1)
            if i % 5:
                self.assertLess(b, F(current[i-1]["bits"][0]))
        current[0]["x"][1] = current[0]["x"][0]
        self.assertRaises(ValueError, transition, next(phases()), current[0])

    def test_complete_replay(self):
        r = report()
        output = run(r)
        self.assertEqual(len(output["games"]), 60)
        self.assertEqual(len(output["phases"]), 20)
        self.assertEqual(sum(x["lower"] > x["balanced"][1] for x in output["games"]), 27)
        r["games"].pop()
        self.assertRaises(ValueError, run, r)


if __name__ == "__main__":
    unittest.main()
