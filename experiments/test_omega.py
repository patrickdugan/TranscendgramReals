"""Run from the TGR root with python -B -m unittest discover -s experiments -p test_omega.py."""

import json
import unittest
from fractions import Fraction as F
from itertools import combinations

import omega
import omega_fixture as f
import omega_selectors as sol


class Certificates(unittest.TestCase):
    def test_code_validation(self):
        # A Kraft sum <= 1 is insufficient without the prefix test.
        for codes in [("0", "01"), ("1", "1"), ("",), ("12",)]:
            with self.assertRaises(ValueError):
                f.ledger([f.Program(code, (0,)) for code in codes], 1)
        with self.assertRaises(ValueError):
            f.ledger(f.grammar(), -1)

    def test_ledger_and_aliases(self):
        history = [f.ledger(f.grammar(), t) for t in range(8)]
        self.assertEqual(history[0][1], F(307, 512))
        self.assertEqual(history[4][1:], (F(5, 1024), F(1, 16)))
        self.assertEqual(history[7][1], 0)
        for t, (mass, eps, rejected) in enumerate(history):
            self.assertEqual(sum(mass) + eps + rejected, history[0][1])
            if t:
                self.assertLessEqual(eps, history[t-1][1])
                self.assertTrue(all(x <= y for x, y in zip(history[t-1][0], mass)))
            for ids in [(0,), (3, 5, 8), f.CLASSES]:
                self.assertLessEqual(f.score(history[-1][0], ids), f.score(mass, ids) + eps)
        self.assertEqual(history[7][0][0], F(1, 16) + F(1, 4096))
        self.assertEqual(history[4][0][-1], F(1, 4096))

    def test_strict_ranking_boundary(self):
        # A leads by exactly epsilon at tick 2, then B ties at tick 3.
        programs = [f.Program("0", (0,)), f.Program("1", (1,), wait=1)]
        mass, eps, _ = f.ledger(programs, 2)
        self.assertEqual(omega.compare(mass[0], mass[1], eps), 0)
        self.assertEqual(f.ledger(programs, 3)[0][:2], (F(1, 2), F(1, 2)))
        self.assertEqual(omega.compare(F(3, 8), F(1, 4), F(1, 16)), 1)
        self.assertEqual(omega.compare(F(1, 4), F(3, 8), F(1, 16)), -1)

    def test_diminishing_returns_and_duplicate(self):
        rows = f.pack(7100)[:6]
        weights = f.ledger(f.grammar(), f.T)[0]
        sets = [set(c) for n in range(7) for c in combinations(range(6), n)]
        def value(ids):
            return f.score(weights, f.covered(rows, ids))
        for a in sets:
            for b in sets:
                self.assertGreaterEqual(value(a) + value(b), value(a | b) + value(a & b))
        self.assertEqual(value([0, 0]), value([0]))

    def test_utility_and_execution(self):
        probes = tuple(f.calibration())
        bounds = f.utility_bounds(probes[:f.OBSERVED], f.TOTAL)
        for lo, k, hi in zip(bounds[0], f.gains(probes), bounds[1]):
            self.assertLessEqual(lo, F(k, f.TOTAL))
            self.assertLessEqual(F(k, f.TOTAL), hi)
            self.assertEqual(hi - lo, F(1, 64))
        for w, library in probes[:32]:
            actual = [f.evaluate(library | {c}, [(w, f.oracle(w))])
                      - f.evaluate(library - {c}, [(w, f.oracle(w))]) for c in f.CLASSES]
            self.assertEqual(tuple(actual), f.gains([(w, library)]))

    def test_semantic_holdout(self):
        probes = tuple(f.calibration())
        dev = {f.oracle(w) for w, _ in probes}
        tests = list(f.holdout(probes))
        denotations = {target for _, target in tests}
        self.assertEqual(len(dev), f.TOTAL)
        self.assertTrue(dev.isdisjoint(f.TABLES))
        self.assertEqual(len(tests), len(denotations))
        self.assertTrue(denotations.isdisjoint(dev | set(f.TABLES)))
        self.assertEqual(f.evaluate(range(8), tests), len(tests))
        self.assertEqual(f.evaluate([], tests), 0)
        supports = [set(), set(range(8)), {0, 1, 3, 5, 8, 9, 11}]
        masks = list(omega.solution_masks(supports, [f.segmentations(w) for w, _ in tests]))
        self.assertEqual(omega.mean_solves(masks, range(3)),
                         F(sum(f.evaluate(h, tests) for h in supports), 3))


class Selectors(unittest.TestCase):
    def test_constraints_and_quadratic(self):
        self.assertEqual(len(omega.STATES), 2970)
        self.assertEqual({f.budget(ids) for ids in omega.STATES}, {f.BUDGET})
        with self.assertRaises(ValueError):
            f.budget([1, 1])
        rows = f.pack(7101)
        for weights in f.priors(f.ledger(f.grammar(), f.T)[0]).values():
            q = sol.compile_qubo(rows, weights)
            for ids in omega.STATES:
                self.assertEqual(F(q.value(ids), q.scale), f.score(weights, f.covered(rows, ids)))
        with self.assertRaises(ValueError):
            sol.compile_qubo([(0,), (0,), (0,)], [F(1)])

    def test_geometry_and_proposals(self):
        logits = [i / 3 for i in range(16)]
        p = sol.retract(logits)
        n = [x * (1 - x) for x in p]
        g = list(range(16))
        sol.project(g, n)
        for group, k in f.BLOCKS:
            self.assertAlmostEqual(sum(p[i] for i in group), k)
            self.assertAlmostEqual(sum(n[i] * g[i] for i in group), 0)
        q = sol.compile_qubo(f.pack(7100), f.ledger(f.grammar(), f.T)[0])
        for method in sol.anneal, sol.rco:
            proposals = list(method(q, 123))
            self.assertEqual(len(proposals), sol.RESTARTS * sol.STEPS)
            self.assertEqual({f.budget(p) for p in proposals}, {f.BUDGET})

    def test_replay_and_tamper(self):
        receipt = omega.RECEIPT.read_text(encoding="utf-8")
        decisions = json.loads(receipt)["decisions"]
        probes = tuple(f.calibration())
        self.assertEqual(omega.encode(omega.audit(decisions, probes)), receipt)
        decisions["7100"]["prefix"]["exact"] = [0, 1, 2, 3, 4, 5]
        with self.assertRaisesRegex(ValueError, "incorrect optimum"):
            omega.audit(decisions, probes)


if __name__ == "__main__":
    unittest.main()
