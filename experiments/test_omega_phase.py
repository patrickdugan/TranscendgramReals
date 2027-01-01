"""Independent finite checks for TGR-OMEGA-03. No sampling or training."""

from dataclasses import replace
from fractions import Fraction as F
from itertools import product
from math import lcm
import unittest

from omega_bounds import dot, tv
import omega_grammar as g
import omega_phase as phase


class Programs(unittest.TestCase):
    def test_prefix_semantics_and_rejection(self):
        programs = list(g.grammar("scratch", 64))
        self.assertEqual(len(programs), 330)
        self.assertEqual(len(set(p.swaps for p in programs)), 330)
        self.assertEqual(sum(g.verify(programs)), F(5, 8))
        for bad_code in ["", "0", "1112", programs[0].code]:
            with self.assertRaises(ValueError):
                g.verify([*programs[:-1], replace(programs[-1], code=bad_code)])
        with self.assertRaisesRegex(ValueError, "incorrect program"):
            g.verify([*programs[:-1], replace(programs[-1], swaps=((1, 2),))])
        with self.assertRaisesRegex(ValueError, "duplicate implementation"):
            g.verify([*programs[:-1], replace(programs[-1], swaps=programs[-2].swaps)])
        for k in (0, 65, 2.5):
            with self.assertRaises(ValueError):
                list(g.grammar("scratch", k))

    def test_disjoint_functions_and_costs(self):
        all_words = g.WORDS + g.TESTS
        self.assertEqual(len(set(map(g.reference, all_words))), 115)
        for w in all_words:
            self.assertEqual(g.reference(w), g.execute([(0, x) for x in w]))
        for layout, tokens in [("individual", 44), ("ring", 66)]:
            rows, _ = g.records(layout)
            for x in g.choices(layout):
                self.assertEqual(sum(len(rows[i])*len(g.TILES) for i in x.ids), tokens)
                self.assertEqual(g.structural_counts(x.classes), g.panel_counts(x.solved))
        # Having both constituents permits composition but does not directly
        # witness a macro. A single macro cannot be split into its leaves.
        m = g.MACROS[0]
        self.assertEqual(g.predict({(u,): g.reference((u,)) for u in m}, m), g.reference(m))
        self.assertIsNone(g.predict({m: g.reference(m)}, m[:1]))


class Phases(unittest.TestCase):
    def test_ties_and_complete_optimal_families(self):
        self.assertEqual(phase.phase_scan("individual")["knots"], [1])
        self.assertEqual(phase.phase_scan("ring")["knots"], [F(1, 2), 2])
        for layout, samples in [
            ("individual", [(F(31, 32), 210, 210), (1, 1365, 210), (F(33, 32), 5, 0)]),
            ("ring", [(F(15, 32), 10, 10), (F(1, 2), 85, 10), (F(17, 32), 25, 0),
                      (2, 30, 0), (F(65, 32), 5, 0)])]:
            options = g.choices(layout)
            primitive = set(phase.optimum(options, 0))
            for ratio, count, overlap in samples:
                omega = set(phase.optimum(options, ratio))
                self.assertEqual((len(omega), len(omega & primitive)), (count, overlap))
                if (layout == "individual" and ratio > 1) or ratio > 2:
                    self.assertTrue(all(set(a.ids).isdisjoint(b.ids)
                                        for a, b in product(omega, primitive)))

    def test_all_source_ratios_and_continuations(self):
        # Direct probability-weighted execution for independent selection and
        # source ratios, including an off-prior center and degenerate tails.
        for layout, ratio in [("individual", F(3, 2)), ("ring", F(3, 4)),
                              ("ring", 2), ("ring", 4)]:
            pool = g.choices(layout)
            omega, prim = phase.optimum(pool, ratio), phase.optimum(pool, 0)
            for tau, s in product((F(1, 4), 2, 4, 8), (0, F(1, 8), F(3, 11), F(3, 4), 1)):
                p = phase.deployment((1,)*10 + (tau,)*5, s)
                def score(x):
                    return sum(v for j, v in enumerate(p) if x.solved >> j & 1)
                actual = min(map(score, omega)) - max(map(score, prim))
                self.assertEqual(actual, phase.formula(layout, ratio, tau, s))
        with self.assertRaises(ValueError):
            phase.formula("ring", F(1, 2), 4, 1)

    def test_direction_reversal(self):
        best = phase.experiment("individual", "scratch", 64, F(3, 4))
        worst = phase.experiment("individual", "scratch", 64, F(1, 8))
        self.assertEqual(best["min_gap"], F(3, 40))
        self.assertEqual(best["first_nonpositive"], F(3, 80))
        self.assertEqual(best["at_radius"]["shifted"], F(7, 160))
        self.assertEqual(worst["max_gap"], F(-1, 80))
        self.assertEqual(worst["first_nonpositive"], 0)
        self.assertEqual(phase.formula("ring", F(3, 4), F(3, 4), F(3, 5)), 0)
        self.assertEqual(phase.formula("individual", 2, 2, F(1, 2)), 0)

    def test_unresolved_all_subsets(self):
        pending = phase.pending_audit()
        self.assertEqual(pending["pending"], F(5, 1024))
        self.assertEqual(len({r["accepted"] for r in pending["completions"]}), 32)
        self.assertEqual(pending["worst"]["radius"], F(53, 6976))
        self.assertEqual(pending["completions"][-1]["radius"], F(9, 880))


class Certificates(unittest.TestCase):
    def test_distribution_and_reported_transport(self):
        for case in phase.CASES:
            layout, family, param, s = case
            r = phase.experiment(*case)
            p = phase.deployment(g.verify(g.grammar(family, param)), s)
            options = {x.ids: x for x in g.choices(layout)}
            for witness in (r["first_witness"], r["at_radius"]):
                q = list(p)
                for i, j, delta in witness["changes"]:
                    q[i] -= delta
                    q[j] += delta
                self.assertEqual(sum(q), 1)
                self.assertGreaterEqual(min(q), 0)
                self.assertEqual(tv(q, p), witness["cost"])
                a, b = (options[witness[k]] for k in ("omega", "primitive"))
                self.assertEqual(dot(q, phase.signs(a, b)), witness["shifted"])

    def test_independent_transport_every_pair(self):
        # Integer mass flow directly over all 100 tasks, without using the
        # three-sign dual or the phase formula. Sweep all tied choices.
        n = 0
        for case in phase.CASES:
            layout, family, param, s = case
            r = phase.experiment(*case)
            p = phase.deployment(g.verify(g.grammar(family, param)), s)
            scale = lcm(phase.RADIUS.denominator, *(v.denominator for v in p))
            units = [int(v*scale) for v in p]
            opts = g.choices(layout)
            minimum = scale
            for a, b in product(phase.optimum(opts, r["ratio"]), phase.optimum(opts, 0)):
                n += 1
                d = phase.signs(a, b)
                value = sum(m*x for m, x in zip(units, d))
                remaining = int(phase.RADIUS*scale)
                for i in sorted(range(len(d)), key=d.__getitem__, reverse=True):
                    if remaining == 0:
                        break
                    amount = min(remaining, units[i])
                    value -= amount*(d[i]-min(d))
                    remaining -= amount
                minimum = min(minimum, value)
            self.assertEqual(F(minimum, scale), r["at_radius"]["shifted"])
        self.assertEqual(n, 6100)

    def test_receipt(self):
        self.assertEqual(phase.encode(phase.run()),
                         (phase.DIR/"receipt.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
