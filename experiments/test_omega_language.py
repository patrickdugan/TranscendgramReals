"""Cross-check OMEGA-04 against full table payoffs and explicit prefix languages."""

from fractions import Fraction as F
from itertools import product
import json
import unittest

from omega_bounds import dot, tv
from omega_grammar import TESTS, WORDS, choices, verify
from omega_language import DIR, FOLLOW, RADIUS, controls, length_count
from omega_phase import deployment, formula, mass_optimum, optimum, signs, values
from omega_recode import Recoding, canonical, reachable, selected, supports
from omega_transfer import box_minimum, joint_minimum, rates, ring_boxes, transport


def receipt():
    return json.loads((DIR / "receipt.json").read_text(encoding="utf-8"))


def rebuild(lang, shifts):
    units = tuple(x << (lang.extend-s) for x, s in zip(lang.lo, shifts, strict=True))
    recoded, reproduced = lang.materialize(units)
    if tuple(shifts) != reproduced:
        raise ValueError("different length witness")
    return verify(recoded)


class LanguageTests(unittest.TestCase):
    def test_kraft_and_controls(self):
        self.assertEqual(canonical([2, 1, 2]), ("10", "0", "11"))
        for bad in ([], [0], [True], [1, 2, 2, 3]):
            self.assertRaises(ValueError, canonical, bad)
        self.assertRaises(ValueError, Recoding, "direct", 1, 4, 0)
        self.assertRaises(ValueError, Recoding, "direct", 1, -1, 0)
        self.assertEqual(length_count(Recoding("direct", 1, 1, 1)), 3**15)
        lang = Recoding("scratch", 64, 1, 1)
        self.assertLess(length_count(lang), 3**330)
        self.assertRaises(ValueError, lang.materialize, lang.hi)
        self.assertRaises(ValueError, lang.materialize, (lang.lo[0]+1,)+lang.lo[1:])
        self.assertEqual(controls()["individual_winners"], [210, 5])

    def test_ratio_and_transport(self):
        boxes = (((1, 2, 4, 1), (4, 8, 16, 4)), ((4, 1, 2, 3), (8, 1, 5, 3)))
        for payoffs in product((-2, 0, 1), repeat=4):
            n, z, _ = box_minimum(payoffs, boxes)
            brute = min(F(sum(a*b for a, b in zip(payoffs, x)), sum(x))
                        for box in boxes for x in product(*zip(*box)))
            self.assertEqual(F(n, z), brute)
        p = (F(1, 8), F(1, 2), F(3, 8))
        for r, value in [(0, F(-1, 4)), (F(1, 4), F(-5, 8)), (1, -1)]:
            self.assertEqual(transport(p, (1, 0, -1), r)["shifted"], value)
        self.assertEqual(transport(p, (1, 0, 1), 1)["shifted"], 0)
        self.assertRaises(ValueError, transport, p, (1, 0, 1), -1)

    def test_nonuniform_ring(self):
        lang = Recoding("direct", 1, 1, 1)
        options = choices("ring")
        # Relate an explicit nonuniform grid to every optimizer region.
        boxes = {a: list(ring_boxes(lang, js)) for a, js in supports("ring").items()
                 if a in reachable("ring", lang)}
        for macro in product(lang.levels(10), repeat=5):
            for left, hub in [((1, 1, 1, 2, 1), 1), ((4, 1, 4, 2, 2), 4)]:
                x = left + (hub, 1, 2, 4, 2) + macro
                winners = {a for a, region in boxes.items() if any(
                    all(l <= v <= h for l, v, h in zip(lo, x, hi))
                    for lo, hi in region)}
                # Intermediate missing weights can occur between the endpoints.
                # At these two settings the interval is empty or [4,8] on {4,8,16}.
                self.assertEqual(set(mass_optimum(options, tuple(map(F, x)))), winners)
        self.assertRaises(ValueError, list, ring_boxes(Recoding("direct", 1, 2, 2), ()))

    def test_independent_direct_enumeration(self):
        # At 8:1 even the smallest macro beats the heaviest primitive. All
        # primitive-start differences are <= 0. For a positive lower target
        # it suffices to put every primitive at maximum and enumerate 3^5
        # macro assignments. Use the original table evaluation path.
        lang = Recoding("direct", 2, 1, 1)
        options = choices("individual")
        baselines = optimum(options, 0)
        possible = optimum(options, 8)
        low = 1
        for macro in product(lang.levels(10), repeat=5):
            x = (lang.hi[0],)*10 + macro
            p = deployment(x, FOLLOW)
            a = mass_optimum(possible, tuple(map(F, x)))
            scores = values(a+baselines, p)
            low = min(low, min(scores[z] for z in a)-max(scores[z] for z in baselines))
        self.assertEqual(low, F(3, 40))
        self.assertEqual(low, joint_minimum("individual", lang)[0])

    def test_unique_reversal(self):
        lang = Recoding("scratch", 64, 1, 1)
        ids = (0, 1, 5, 10)
        raw = tuple(h if i in ids else l for i, (l, h) in enumerate(zip(lang.lo, lang.hi)))
        self.assertEqual([x.ids for x in selected("individual", raw)], [ids])
        self.assertEqual(F(sum(raw), lang.cap), F(35, 64))
        self.assertEqual(len(reachable("individual", lang)), 1365)
        a = selected("individual", raw)[0]
        b = choices("individual")[0]
        self.assertEqual(dot(deployment(lang.lo, FOLLOW), signs(a, b)), F(-39, 320))

    def test_all_witnesses(self):
        data = receipt()
        self.assertEqual(data["tasks"], list(map(list, TESTS)))
        self.assertEqual(data["vocabulary"], list(map(list, WORDS)))
        self.assertEqual(F(data["radius"]), RADIUS)
        total = 0
        for row in data["cases"]:
            layout = row["layout"]
            lang = Recoding(row["family"], row["parameter"], row["shorten"], row["extend"])
            original = verify(lang.original)
            options = choices(layout)
            ids = {x.ids: x for x in options}
            for mode, c in row["comparisons"].items():
                total += 1
                for check, code in [(c["first_nonpositive"], c), (c["at_radius"], c["at_radius"])]:
                    weights = rebuild(lang, code["shifts"])
                    a, b = ids[tuple(code["omega"])], ids[tuple(code["primitive"])]
                    self.assertIn(b, optimum(options, 0))
                    self.assertIn(a, mass_optimum(options, original if mode == "frozen" else weights))
                    p = deployment(original if mode == "fixed" else weights, FOLLOW)
                    d = signs(a, b)
                    if code is c:
                        self.assertEqual(sum(weights), F(c["kraft"]))
                        self.assertEqual(dot(p, d), F(c["gap"]))
                        self.assertEqual(F(check["shifted"]), min(0, F(c["gap"])))
                        self.assertEqual(F(check["radius"]), max(0, F(c["gap"])/2))
                    else:
                        self.assertEqual(F(check["radius"]), RADIUS)
                    q = list(p)
                    for i, j, delta in check["moves"]:
                        q[i] -= F(delta)
                        q[j] += F(delta)
                    self.assertTrue(min(q) >= 0 and sum(q) == 1)
                    self.assertLessEqual(tv(p, q), F(check["radius"]))
                    self.assertEqual(dot(q, d), F(check["shifted"]))
        self.assertEqual(total, 67)

    def test_worst_pair_changes_after_shift(self):
        row = next(r for r in receipt()["cases"] if r["layout"] == "individual"
                   and r["ratio"] == "2" and r["shorten"] == 1)
        c = row["comparisons"]["coupled"]
        ids = {x.ids: x for x in choices("individual")}
        d = signs(ids[tuple(c["omega"])], ids[tuple(c["primitive"])])
        p = deployment(rebuild(Recoding("scratch", 64, 1, 1), c["shifts"]), FOLLOW)
        self.assertEqual(sum(v for v, y in zip(p, d) if y == 1), F(1, 296))
        value = transport(p, d, RADIUS)["shifted"]
        self.assertEqual(value, F(-677, 2368))
        worst = F(c["at_radius"]["shifted"])
        self.assertEqual(worst, F(-367, 1248))
        self.assertLess(F(c["gap"])-2*RADIUS, worst)
        self.assertLess(worst, value)
        self.assertNotEqual(c["omega"], c["at_radius"]["omega"])

    def test_frontiers_and_closed_forms(self):
        report = receipt()
        for r in report["frontiers"]:
            layout = r["layout"]
            for name in ("extension", "symmetric"):
                c = r[name]
                h = c["first_failure"]
                lang = Recoding(r["family"], r["parameter"], h if name == "symmetric" else 0, h)
                weights = rebuild(lang, c["shifts"])
                winners = mass_optimum(choices(layout), weights)
                common = set(winners).intersection(optimum(choices(layout), 0))
                self.assertIn(tuple(c["witness"]), {x.ids for x in common})
                self.assertEqual(len(common), c["shared"])
                self.assertEqual(len(winners), c["optima"])
                low = F(lang.lo[-1], lang.lo[0] << ((h-1)*(2 if name == "symmetric" else 1)))
                self.assertGreater(formula(layout, low, low, FOLLOW), 2*RADIUS)
        for row in report["cases"]:
            if row["shared"]:
                continue
            low = F(row["least_ratio"])
            expected = formula(row["layout"], low, low, FOLLOW)
            self.assertEqual(expected, F(row["comparisons"]["coupled"]["gap"]))

    def test_conditional_rates(self):
        for layout in ("individual", "ring"):
            options = choices(layout)
            x = tuple(range(1, 16))
            for s in (F(0), FOLLOW, F(1)):
                scores = values(options, deployment(x, s))
                for a in options:
                    self.assertEqual(scores[a], dot(x, rates(a, s))/(8*s.denominator*sum(x)))


if __name__ == "__main__":
    unittest.main()
