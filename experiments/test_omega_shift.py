"""Adversarial examples, independent rationals and full receipt replay for TGR-OMEGA-02."""

from copy import deepcopy
from fractions import Fraction as F
from itertools import combinations, product
import json
from math import lcm
from random import Random
import unittest

import omega_fixture as fixture
import omega_sequential as seq
import omega_shift as panel
from omega_bounds import Source, dot, tv


def tiny_simplex(n):
    for i in range(n+1):
        for j in range(n-i+1):
            yield F(i, n), F(j, n), F(n-i-j, n)


def clipped_dual(src, d):
    """Alternate oracle for the 20 typed equal-size atoms, without the y envelope."""
    thresholds = sorted(set(d))
    floor = min(d)
    lines = []
    for k in range(21):
        # For each cap the same k smallest d's minimize the numerator.
        z = sum(src.lower) + k*src.atom
        row = []
        for t in thresholds:
            capped = [min(x, t) for x in d]
            intercept = (dot(src.lower, capped) + src.atom*sum(sorted(capped)[:k])) / z
            row.append((t-floor, intercept))
        lines.append(row)
    return lines


class Bounds(unittest.TestCase):
    def test_untrusted_inputs(self):
        for l, u, e, a in [((0,), (1,), 1, None), ((1,), (1,), 1, None),
                           ((1,), (0,), 0, None), ((1,), (1,), 0., None),
                           ((F(1, 2),), (1,), F(1, 2), F(1, 3))]:
            with self.assertRaises(ValueError):
                Source(l, u, e, a)
        src = seq.source()
        for args in [([1, 1], 0), ([1, 2, 3], 2), ([1, 0.1, 0], 0)]:
            with self.assertRaises(ValueError):
                src.minimize(*args)
        with self.assertRaises(ValueError):
            src.conditional((0, 1, 2), (0, 0, 1), 1)

    def test_enumerate_all_atoms_and_deployments(self):
        # TV-polytope vertices are on the common denominator grid. Do not
        # assume the fractional optimizer or its ordering of source atoms.
        unit = F(1, 8)
        src = Source((unit, 2*unit, unit), (3*unit, 3*unit, 2*unit), 2*unit, unit)
        vectors = [(1, -2, 0), (-2, 1, 3), (1, 1, 1), (0, 0, 1), (0, -1, -1)]
        for r in [0, F(1, 4), F(2, 3), 1]:
            feasible = set()
            for a, b, c in product(range(3), range(2), range(2)):
                if a+b+c > 2:
                    continue
                n = 4+a+b+c
                p = [F(i, n) for i in (1+a, 2+b, 1+c)]
                for q in tiny_simplex(lcm(n, r.denominator)):
                    if tv(q, p) <= r:
                        feasible.add(q)
            for d in vectors:
                vals = [dot(q, d) for q in feasible]
                self.assertEqual(src.interval(d, r), (min(vals), max(vals)))

    def test_grid_gap_and_dual_tamper(self):
        src = Source((F(1, 4),)*3, (F(1, 4), F(1, 2), F(1, 4)), F(1, 4), F(1, 4))
        d, r = (0, 1, 3), F(2, 7)
        cert = src.minimize(d, r)
        self.assertEqual(sum(cert["relaxed"]["raw"]), F(7, 8))
        self.assertEqual(cert["relaxed"]["value"], F(3, 7))
        self.assertEqual(cert["result"]["value"], F(13, 28))
        for key in ["dual", "deployment", "raw", "value"]:
            fake = deepcopy(cert)
            if key == "dual":
                fake[key] = [(F(1), 0, 0)] * 2
            elif key == "value":
                fake["result"][key] = F(3, 7)
            else:
                fake["result"][key] = (0, 0, 1)
            with self.assertRaises(ValueError):
                src.check(d, r, fake)

    def test_fixed_center_dual_and_range(self):
        rng = Random(910)
        for _ in range(100):
            v = [rng.randint(0, 10) for _ in range(6)]
            p = tuple(F(x, sum(v)) for x in v)
            d = tuple(F(rng.randint(-5, 5), 5) for _ in p)
            r = F(rng.randrange(17), 16)
            lo = Source(p, p, 0).lower_value(d, r)
            clipped = max(dot(p, [min(x, t) for x in d]) - r*(t-min(d)) for t in d)
            self.assertEqual(lo, clipped)
            self.assertGreaterEqual(lo, dot(p, d) - r*(max(d)-min(d)))
        self.assertIsNone(Source((1,), (1,), 0).reversal([1]))
        self.assertEqual(Source((1,), (1,), 0).reversal([0]), 0)


class Sequential(unittest.TestCase):
    def test_thresholds_and_conditional_policy(self):
        r = seq.run()
        for name, cutoff in [("AB_vs_XY", F(1, 8)), ("effect_A_on_B", F(3, 16)),
                             ("hint_policy_vs_XY", F(3, 8))]:
            record = r["cases"][name]
            self.assertEqual(record["first_nonpositive"], cutoff)
            self.assertEqual(record["lower"][str(cutoff)]["result"]["value"], 0)
        self.assertEqual(r["coin_interaction"], [F(1, 2), F(-1, 2), 0])
        self.assertEqual(r["posterior_hint"]["interval"], (F(-10, 29), F(-2, 169)))
        self.assertEqual(r["posterior_other"]["interval"], (F(22, 35), F(74, 93)))
        self.assertEqual(r["fixed_coverage_example"]["first_nonpositive"], F(1, 6))
        self.assertEqual(len(r["policies"]), 36)
        self.assertEqual(max(r["policies"].values()), F(7, 32))
        self.assertEqual(len(r["interactions"]), 24)

    def test_all_boolean_transitions(self):
        # A monotone Boolean response has diminishing returns iff it is an OR
        # of singleton witnesses, apart from the two constant functions.
        n = 0
        for bits in product((0, 1), repeat=8):
            if any(bits[s] > bits[s | a] for s in range(8) for a in (1, 2, 4)):
                continue
            n += 1
            sub = all(bits[s] + bits[t] >= bits[s | t] + bits[s & t]
                      for s in range(8) for t in range(8))
            simple = all(bits[s] == max([bits[0]] + [bits[a] for a in (1, 2, 4) if a & s])
                         for s in range(8))
            self.assertEqual(sub, simple)
        self.assertEqual(n, 20)

    def test_revealed_counterexample(self):
        edge = seq.run()["adaptive_counterexample"]
        g, h, ell = edge["before"], edge["after"], edge["likelihood"]
        self.assertTrue(all(x < y for x, y in zip(h, g)))
        w = edge["proof"]
        self.assertEqual(w["belief"], (F(7, 16), F(9, 16)))
        self.assertEqual(w["max_numerator"], F(33, 1024))
        self.assertEqual(w["increase"], F(11, 160))
        # Check a third belief too. The maximizing numerator must be on a
        # segment, even when the ambiguity polytope has dimension two.
        v = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
        gg, hh, lik = (*g, F(1, 2)), (*h, F(1, 4)), (*ell, F(1, 2))
        best = seq.edge_test(v, gg, hh, lik)
        for q in tiny_simplex(32):
            self.assertLessEqual(dot(q, [x*y for x, y in zip(hh, lik)]) - dot(q, gg)*dot(q, lik),
                                 best["max_numerator"])
        with self.assertRaises(ValueError):
            seq.edge_test(v, gg, hh, [0, 1, 1])

    def test_coverage_vs_composition(self):
        def cover(s):
            return sum(F(ord(x)-96, 10) for x in seq.skills(s))
        for size in range(3):
            for s in combinations(seq.BATCHES, size):
                for a, b in combinations(sorted(set(seq.BATCHES)-set(s)), 2):
                    self.assertLessEqual(cover((*s, a, b)) + cover(s), cover((*s, a)) + cover((*s, b)))
        self.assertEqual(seq.interaction("", "A", "B"), (1, -1, 0))
        # A minimum over two modular functions may be complementary.
        robust = lambda s: min(int("A" in s), int("B" in s))
        self.assertGreater(robust("AB") + robust(""), robust("A") + robust("B"))


class Transfer(unittest.TestCase):
    def test_full_receipt_and_independent_thresholds(self):
        src = panel.prior()
        report = panel.audit(src, panel.replay())
        self.assertEqual(report["primitive_refinement_margin"], F(13, 512))
        self.assertEqual(report["all"]["strict_refinements"], 20)
        self.assertEqual(len(report["packs"]), 24)
        for group in ("all", "replication", "fresh"):
            for result in report[group]["comparisons"].values():
                d = result["advantage"]
                rows = clipped_dual(src, d)
                reverse = clipped_dual(src, [-v for v in d])
                for r in panel.RADII:
                    def value(lines):
                        return min(max(b-r*m for m, b in row) for row in lines)
                    self.assertEqual(result["bounds"][str(r)]["lower"], value(rows))
                    self.assertEqual(result["bounds"][str(r)]["upper"], -value(reverse))
                critical = min(max([F(0)] + [b/m for m, b in row if m]) for row in rows)
                self.assertEqual(result["first_nonpositive"], critical)
        for name, text in panel.split_report(report).items():
            self.assertEqual(text, (panel.DIR/name).read_text(encoding="utf-8"))

    def test_distinct_uniform_and_mean(self):
        packs = [json.loads(line) for line in (panel.DIR/"packs.jsonl").read_text().splitlines()]
        self.assertTrue(any(p["scores"]["uniform_mean"] != p["scores"]["uniform"] for p in packs))
        for row in packs:
            self.assertEqual(len(row["schedules"]), 7)
            for ids in row["schedules"].values():
                self.assertEqual(fixture.budget(ids), (96, 32))
            self.assertEqual(row["shared_optima"], row["tie_counts"]["prefix"])

    def test_frozen_omega01_tamper(self):
        fake = panel.replay()
        fake["7100"]["prefix"]["rco"] = [0, 1, 4, 5, 6, 7]
        with self.assertRaisesRegex(ValueError, "replication"):
            panel.audit(panel.prior(), fake)


if __name__ == "__main__":
    unittest.main()
