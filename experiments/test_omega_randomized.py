"""Independent semantic, posterior, equilibrium and leakage checks for OMEGA-08."""

from fractions import Fraction as F
from itertools import product
import json
import random
import unittest

from omega_bounds import dot
from omega_disclosure import select
from omega_grammar import TESTS, choices
from omega_phase import deployment, optimum
from omega_posterior import materialize, separate
from omega_randomized import DIR, LIMIT, SPECIAL, fixed_prior, specialist
from omega_reference import FAMILIES, normalize
from omega_signal_check import expand, verify_report
from omega_signal_game import (actions, disclosure, matrix_game, posterior, signals,
                               symmetries)
from omega_transfer import FOLLOW, RADIUS, transport


def read():
    return json.loads((DIR/"receipt.json").read_text(encoding="utf-8"))


def transform_task(word, columns, swap_rows):
    # A macro is a verified ordered pair. Exchange only isolated primitive rows.
    leaves = []
    for j, x in enumerate(word):
        row, col = divmod(x-1, 5)
        if len(word) == 2 or (len(word) == 3 and j == 2):
            row ^= swap_rows
        leaves.append(1+5*row+columns[col])
    return tuple(leaves)


class InformationTests(unittest.TestCase):
    def test_group_generators_on_every_table(self):
        # Adjacent transposition and cycle generate the column permutations.
        for layout in ("individual", "ring"):
            g = symmetries(layout)
            if layout == "individual":
                generators = [p for p in g if p[:5] in
                              ((1, 0, 2, 3, 4), (1, 2, 3, 4, 0), (5, 6, 7, 8, 9))]
                self.assertEqual(len(generators), 3)
            else:
                generators = [g[1]]
            lookup = {a.ids: a for a in choices(layout)}
            for mapping in generators:
                cols = tuple(i % 5 for i in mapping[:5])
                change = int(mapping[0] >= 5)
                perm = [TESTS.index(transform_task(w, cols, change)) for w in TESTS]
                self.assertEqual(sorted(perm), list(range(100)))
                for a in lookup.values():
                    b = lookup[tuple(sorted(mapping[i] for i in a.ids))]
                    self.assertEqual((a.primitives, a.macros), (b.primitives, b.macros))
                    transformed = sum(1 << perm[j] for j in range(100) if a.solved >> j & 1)
                    self.assertEqual(b.solved, transformed)

    def test_signal_conditioning(self):
        blocks = actions("individual")
        for k in range(5):
            mix = tuple(F(i == 24) for i in range(len(blocks)))
            mass = F(0)
            for s, entries in signals("individual", k):
                if not all(i >= 10 for i in s):
                    continue
                prob, den = posterior(entries, mix)
                mass += sum(mix[e.row]*e.mass for e in entries)
                for w, n in zip(TESTS, prob):
                    ideal = F(0)
                    if len(w) == 4:
                        unknown = len({w[0]+9, w[2]+9}.difference(s))
                        ideal = 1-F(unknown, 5-k)
                    self.assertEqual(F(n, den), ideal)
            self.assertEqual(mass, 1)

    def test_constant_and_pooled_payoffs(self):
        # A nonbinary posterior, compared to an explicit grid of all mixtures
        # of the two unrecoded specialist references. Include the oracle mix.
        f = FAMILIES[0]
        laws = [deployment(f.realize(h, [0]*15), FOLLOW) for h in f.headers]
        d = tuple((j % 3)-1 if j < 40 else 3 if j < 60 else 2 for j in range(100))
        for rho in (F(0), F(1, 64), F(5, 8), F(1)):
            r = separate(f, d, rho)
            q, proof = materialize(f, d, rho, r)
            self.assertEqual(dot(q, d), r[0])
            share = sum((x["weight"] for x in proof["sources"] if x["header"] == 2), F(0))
            vals = []
            for w in [F(i, 20) for i in range(21)]+[share]:
                p = tuple(w*a+(1-w)*b for a, b in zip(*laws))
                vals.append(transport(p, d, rho)["shifted"])
            self.assertEqual(min(vals), r[0])
        flat = separate(f, (7,)*100, F(1))
        self.assertEqual(flat[0], 7)
        self.assertRaises(ValueError, separate, f, d, 0.25)

    def test_matrix_simplex(self):
        for cols, price in [(((1, -1), (-1, 1)), 0),
                            (((0, 1, -1), (-1, 0, 1), (1, -1, 0)), 0),
                            (((0, 1), (F(1, 2), 0)), F(1, 3)),
                            (((-1, -1), (-1, -1)), -1)]:
            x, y, v = matrix_game(cols)
            self.assertEqual(v, price)
            self.assertEqual(min(dot(x, col) for col in cols), price)
            self.assertEqual(max(dot(y, row) for row in zip(*cols)), price)


class SelectorTests(unittest.TestCase):
    def test_full_ledger_and_tampering(self):
        r = read()
        verify_report(r)
        self.assertEqual(sum(len(row["samples"]) for row in r["cases"]), 63)
        self.assertEqual(sum(len(row["arcs"]) for row in r["cases"]), 17)
        r["cases"][0]["samples"][0]["value"] = "1"
        self.assertRaises(ValueError, verify_report, r)

    def test_exact_sampler(self):
        case = next(c for c in read()["cases"] if c["family"] == "broad"
                    and c["layout"] == "individual")
        weights = expand("individual", case["samples"][0]["policy"])
        self.assertEqual(weights[0], F(12192, 13699))
        self.assertEqual(weights[24], F(1507, 13699))
        # Exhaust the integer ticket allocation at each side of its boundary.
        class Ticket:
            def __init__(self, t):
                self.t = t

            def randrange(self, total):
                if total == 13699:
                    return self.t
                return 0

        for t, row in ((0, 0), (12191, 0), (12192, 24), (13698, 24)):
            ids, code = select("individual", weights, Ticket(t), (1,)*15)
            self.assertEqual(ids, actions("individual")[row][0].ids)
            self.assertEqual(code["prior"], normalize([1]*15))
        ids, _ = select("individual", weights, random.Random(7))
        self.assertIn(ids, [a.ids for i in (0, 24) for a in actions("individual")[i]])
        self.assertRaises(ValueError, select, "individual", weights, random.Random(7),
                          fixed_prior(SPECIAL, "individual"))

    def test_partial_information_surface(self):
        rows = (F(3, 64), F(3, 70), F(3, 80), F(3, 80), F(1, 52))
        for k, radius in enumerate(rows):
            unit = tuple(F(i == k) for i in range(5))
            self.assertEqual(specialist(unit, radius), (0, radius))
            value = disclosure("individual", k, SPECIAL, radius)["value"]
            self.assertEqual(value, 0)
        for k, alpha in product((0, 2), (F(1, 3), F(3, 4))):
            weights = [F(0)]*5
            weights[k], weights[4] = 1-alpha, alpha
            for r in (F(1, 31), LIMIT):
                value = disclosure("individual", k, SPECIAL, r, alpha)["value"]
                self.assertEqual(value, specialist(weights, r)[0])
        self.assertRaises(ValueError, specialist, (1, 0, 0, 0, 0), F(1, 2))

    def test_switch_and_monotonicity(self):
        for case in read()["cases"]:
            prices = [F(r["value"]) for r in case["samples"]]
            self.assertEqual(prices, sorted(prices, reverse=True))
            for arc in case["arcs"]:
                a, b = F(arc["start"]), F(arc["end"])
                alpha = (a+b)/2
                value = (1-alpha)*F(arc["hidden"])+alpha*F(arc["public"])
                # Convexity puts this below the chord through the endpoints.
                self.assertLessEqual(value, (1-alpha)*prices[0]+alpha*prices[-1])
            if case["layout"] == "individual" and case["family"] == "broad":
                split = F(case["arcs"][0]["end"])
                self.assertEqual(split, F(7843, 12249))
                f = next(x for x in FAMILIES if x.name == "broad")
                for a in (F(1, 2), F(3, 4)):
                    v = disclosure("individual", 0, f, RADIUS, a)["value"]
                    arc = case["arcs"][int(a > split)]
                    self.assertEqual(v, (1-a)*F(arc["hidden"])+a*F(arc["public"]))


if __name__ == "__main__":
    unittest.main()
