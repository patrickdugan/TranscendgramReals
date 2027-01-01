"""Independent lower and upper checks for the OMEGA-07 minimax certificates."""

from fractions import Fraction as F
from itertools import product
import json
import unittest

from omega_ambiguity import UNIT, at, decision_groups, hull, pair_curve
from omega_bounds import dot, tv
from omega_decision import maximal, private_draw, targeted
from omega_grammar import TESTS, choices
from omega_minimax import DIR, evaluate
from omega_phase import deployment, mass_optimum, optimum, signs
from omega_quotient import TABLES, pool, prefix, subset
from omega_reference import (FAMILIES, Family, center, compile_prior, coverage_error,
                             lengths, normalize, omega)
from omega_transfer import FOLLOW, RADIUS


def receipt():
    return json.loads((DIR/"receipt.json").read_text(encoding="utf-8"))


class ReferenceTests(unittest.TestCase):
    def test_center_and_dual(self):
        for family, report in zip(FAMILIES, receipt()["families"], strict=True):
            c = report["center"]
            prior, radius = tuple(map(F, c["prior"])), F(c["error"])
            self.assertEqual(sum(prior), 1)
            self.assertEqual(coverage_error(family, prior), radius)
            # Direct evaluation of all event types at their adverse codes.
            for i, j in product(range(11), range(6)):
                event = tuple(range(i))+tuple(range(10, 10+j))
                shifts = [-family.shorten if k in event else family.extend for k in range(15)]
                for h in family.headers:
                    law = family.realize(h, shifts)
                    self.assertLessEqual(tv(law, prior), radius)
            # Symmetrized events give the same lower bound for every prior.
            slope, lower = 0, 0
            self.assertEqual(sum(F(e["weight"]) for e in c["dual"]), 1)
            for e in c["dual"]:
                p = family.realize(e["header"], e["shifts"])
                i, j, w = e["primitives"], e["macros"], F(e["weight"])
                self.assertGreaterEqual(w, 0)
                slope += w*(F(i, 10)-F(j, 5))
                lower += w*(sum(p[:i])+sum(p[10:10+j])-F(i, 10))
            self.assertEqual((slope, lower), (0, radius))
        # Duplicating and reordering references must not change the answer.
        self.assertEqual(center(Family("duplicates", (3, 1, 1, 2), 0, 0)), center(FAMILIES[2]))
        self.assertRaises(ValueError, Family, "overfull", (0,), 2, 0)

    def test_prefix_and_live_invariance(self):
        singleton = subset(pool(), (4,), (4,))
        for f, r in zip(FAMILIES, receipt()["families"], strict=True):
            for name in ("center", "joint"):
                data = r[name]
                q = tuple(map(F, data["prior"]))
                short = compile_prior(q, singleton)
                full = compile_prior(q)
                self.assertEqual(full["prefixes"], data["prefixes"])
                self.assertEqual(short["prefixes"], full["prefixes"])
                prefix(code for row in data["prefixes"] for code in row)
                self.assertEqual(omega(TABLES, short), F(data["kraft"]))
                self.assertEqual(coverage_error(f, q), F(data["error"]))
                for i, words in enumerate(data["prefixes"]):
                    raw = sum(F(1, 2**len(code)) for code in words)
                    self.assertEqual(raw, q[i]*F(data["kraft"]))
                    self.assertEqual(omega([TABLES[i]]*3, full), raw)
                    self.assertEqual(omega([TABLES[i]], short), raw)
        self.assertRaises(ValueError, normalize, (0,)+(1,)*14)

    def test_shifted_coverage(self):
        for f in FAMILIES:
            ref = center(f)
            for r in (RADIUS, F(1, 4), F(1, 2), F(1)):
                result = center(f, r)
                self.assertEqual(coverage_error(f, result["prior"], r), result["error"])
                self.assertLessEqual(result["error"], ref["error"]+r)
                if r == RADIUS:
                    self.assertEqual(result["prior"], ref["prior"])
                    self.assertEqual(result["error"], ref["error"]+r)
            self.assertEqual(result["prior"], (F(1, 15),)*15)
            self.assertEqual(result["error"], F(14, 15))
        self.assertRaises(ValueError, center, FAMILIES[0], F(-1, 3))

    def test_exposed_sets(self):
        for layout, expected in (("individual", 1365), ("ring", 86)):
            self.assertEqual(len(maximal(layout)), expected)
            for a in choices(layout):
                if a.classes in maximal(layout):
                    q = targeted(layout, a)
                    self.assertEqual(sum(q), 1)
                    self.assertGreater(min(q), 0)
                else:
                    self.assertRaises(ValueError, targeted, layout, a)


class TransferTests(unittest.TestCase):
    def test_all_support_lines(self):
        # Verify every supporting inequality independently. A negative
        # coefficient gets the maximal weight in the interval minimum.
        keys = {key for layout in ("individual", "ring")
                for group, _ in decision_groups(layout) for key in group}
        for f in FAMILIES:
            for key in keys:
                poly = hull(f, key)
                slopes = [(F(1), poly[0]), (F(0), poly[-1])]
                for x, y in zip(poly, poly[1:]):
                    self.assertLess(x.win, y.win)
                    slopes.append(((y.loss-x.loss)/(y.win-x.win), x))
                for slope, x in slopes:
                    v = slope*x.win-x.loss
                    a, b = slope.numerator, slope.denominator
                    coeff = [(a*u-b*l)*v.denominator-b*UNIT*v.numerator for u, l in key]
                    for h in f.headers:
                        ns = lengths(h)
                        weights = [1 << (max(ns)-n) for n in ns]
                        minimum = sum(w*c*(f.factor if c < 0 else 1) for c, w in zip(coeff, weights))
                        self.assertGreaterEqual(minimum, 0)
                    ns = lengths(x.header)
                    realized = [1 << (max(ns)+f.extend-n-d) for n, d in zip(ns, x.shifts)]
                    self.assertEqual(sum(c*w for c, w in zip(coeff, realized)), 0)

    def test_deterministic_envelope(self):
        data = receipt()
        for f, report in zip(FAMILIES, data["families"], strict=True):
            for layout, game in report["games"].items():
                policies = game["policies"]
                groups = decision_groups(layout)
                # Test the entire decision space at each query by directly
                # evaluating feasible edge mixtures instead of merging curves.
                unique = {k for keys, _ in groups for k in keys}
                for rho in (F(0), RADIUS, F(1, 4), F(7, 9), F(1)):
                    scores = {}
                    for k in unique:
                        points = hull(f, k)
                        if not any(l for _, l in k):
                            value = max(0, points[0].win-rho)
                        else:
                            value = min(max(F(-1), x.win-x.loss-2*rho, -x.loss-rho) for x in points)
                            for x, y in zip(points, points[1:]):
                                if x.win <= rho <= y.win:
                                    t = (rho-x.win)/(y.win-x.win)
                                    value = min(value, -rho-((1-t)*x.loss+t*y.loss))
                        self.assertEqual(at(pair_curve(f, k), rho), value)
                        scores[k] = value
                    action_values = {a: min(scores[k] for k in keys)
                                     for keys, opts in groups for a in opts}
                    best = max(action_values.values())
                    self.assertEqual(evaluate(policies["minimax"], rho), best)
                    for name in ("center", "joint"):
                        winners = mass_optimum(choices(layout), tuple(map(F, report[name]["prior"])))
                        worst = min(action_values[a] for a in winners)
                        self.assertEqual(worst, evaluate(policies[name], rho))
                        if name == "joint":
                            self.assertEqual(worst, best)
                knots = {F(0)}
                for c in policies.values():
                    last = F(0)
                    for line in c["curve"]:
                        end = F(line["end"])
                        self.assertGreater(end, last)
                        self.assertEqual(F(line["intercept"])+last*F(line["slope"]), evaluate(c, last))
                        self.assertTrue(-2 <= F(line["slope"]) <= 0)
                        knots.add(end)
                        last = end
                    self.assertEqual(last, 1)
                for t in knots:
                    self.assertEqual(evaluate(policies["minimax"], t), evaluate(policies["joint"], t))

    def replay(self, family, layout, w):
        ids = {x.ids: x for x in choices(layout)}
        a, b = ids[tuple(w["omega"])], ids[tuple(w["primitive"])]
        self.assertIn(b, optimum(choices(layout), 0))
        self.assertIn(len(w["sources"]), (1, 2))
        p = [F(0)]*len(TESTS)
        for src in w["sources"]:
            u = F(src["weight"])
            self.assertGreater(u, 0)
            law = deployment(family.realize(src["header"], src["shifts"]), FOLLOW)
            p = [x+u*v for x, v in zip(p, law)]
        self.assertEqual(sum(p), 1)
        q = p.copy()
        for i, j, delta in w["moves"]:
            q[i] -= F(delta)
            q[j] += F(delta)
        self.assertTrue(min(q) >= 0 and sum(q) == 1 and tv(p, q) <= F(w["radius"]))
        d = signs(a, b)
        self.assertEqual(dot(p, d), F(w["nominal"]))
        self.assertEqual(dot(q, d), F(w["shifted"]))

    def test_replay_every_adversary(self):
        data = receipt()
        for f, report in zip(FAMILIES, data["families"], strict=True):
            for layout, game in report["games"].items():
                responses = game["responses"]
                self.assertEqual(len(responses), game["groups"])
                self.assertEqual(sum(r["members"] for r in responses),
                                 sum(a.classes in maximal(layout) for a in choices(layout)))
                for r in responses:
                    self.replay(f, layout, r["response"])
                best = max(F(r["response"]["shifted"]) for r in responses)
                self.assertEqual(best, evaluate(game["policies"]["minimax"], RADIUS))
                for c in game["policies"].values():
                    for key in ("sample", "boundary"):
                        v = c[key]
                        self.replay(f, layout, v)
                        self.assertEqual(F(v["shifted"]), evaluate(c, F(v["radius"])))
                    self.assertEqual(F(c["boundary"]["shifted"]), min(F(c["nominal"]), 0))
        pooled = data["pooling"]["pooled"]
        self.replay(FAMILIES[1], "individual", pooled)
        self.assertEqual(F(pooled["shifted"]), F(-137, 324))
        self.assertLess(F(pooled["shifted"]), min(F(x[1]) for x in data["pooling"]["unpooled"]))

    def test_private_game(self):
        r = private_draw(FAMILIES[1])
        self.assertEqual(r["samples"][1]["value"], F(1, 20))
        self.assertEqual(r["first_nonpositive"], F(3, 64))
        self.assertEqual(r["samples"][-1]["value"], 0)
        self.assertEqual(len(r["omega"]), 5)
        self.assertEqual(len(r["primitive"]), 10)


if __name__ == "__main__":
    unittest.main()
