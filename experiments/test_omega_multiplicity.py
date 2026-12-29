"""OMEGA-05. Independent count, prefix feasibility and transfer checks."""

from collections import Counter
from fractions import Fraction as F
from itertools import combinations_with_replacement, product
import json
import unittest

from omega_aliases import Aliases, exact_tv, spellings, trace, vector_count
from omega_bounds import dot, tv
from omega_edit_budget import constrained
from omega_grammar import TESTS, WORDS, choices, execute, reference, verify
from omega_multiplicity import DIR, FOLLOW, RADIUS, controls, original_grammar
from omega_phase import deployment, mass_optimum, optimum, signs, values


def receipt():
    return json.loads((DIR/"receipt.json").read_text(encoding="utf-8"))


def all_counts(budget):
    """At most two global additions or deletions in any of 15 classes."""
    yield (2,)*15
    for moves in range(1, budget+1):
        for indices in combinations_with_replacement(range(15), moves):
            for directions in product((-1, 1), repeat=moves):
                counts = [2]*15
                for i, d in zip(indices, directions):
                    counts[i] += d
                if min(counts) and sum(abs(x-2) for x in counts) == moves:
                    yield tuple(counts)


def independent_safe(budget, unique):
    """Enumerate count changes and the omitted macro mass, without the global DP.

    At these safe budgets only four macros can win. The centered coefficients
    of selected starts are positive for any lower target below 5/16. All
    primitive coefficients are negative. Use the corresponding extremes,
    drop Kraft for a lower bound, then compare against every primitive optimum.
    """
    weights = {k: sorted(set(map(sum, product((1, 2, 4), repeat=k)))) for k in range(1, 5)}
    profiles = set()
    for sizes in set(all_counts(budget)):
        p, m = sizes[:10], sizes[10:]
        # A winning primitive would have to beat or tie two macros.
        upper = max(weights[k][-1] for k in p)
        second = sorted(8*k for k in m)[1]
        if not (upper <= second if unique else upper < second):
            raise ValueError("possible winning primitive")
        for j, count in enumerate(m):
            for t in weights[count]:
                # A primitive may outweigh the omitted macro. Dropping the
                # primitive cutoff gives a valid lower bound at this target.
                pp = [max(weights[k]) for k in p]
                mm = [8*t if z == j else
                      8*min((x for x in weights[k] if x >= t+unique), default=0)
                      for z, k in enumerate(m)]
                if min(pp+mm) > 0:
                    # Simultaneous column permutations preserve all tasks.
                    profiles.add(tuple(sorted((i == j, pp[i], pp[5+i], mm[i]) for i in range(5))))
    a = next(x for x in choices("individual") if x.ids == (10, 11, 12, 13))
    primary = optimum(choices("individual"), 0)
    worst = F(1)
    for case in profiles:
        raw = [col[k] for k in (1, 2, 3) for col in case]
        score = values([a]+primary, deployment(raw, FOLLOW))
        worst = min(worst, score[a]-max(score[b] for b in primary))
    return worst


class MultiplicityTests(unittest.TestCase):
    def test_verified_plans(self):
        seen = set()
        for w in WORDS:
            for i in range(10):
                steps = trace(w, i)
                self.assertEqual(execute(steps), reference(w))
                seen.add(steps)
        self.assertEqual(len(seen), 150)
        for k in range(1, 6):
            self.assertEqual(set(spellings(k, 1, 1)), set(map(sum, product((1, 2, 4), repeat=k))))
        lang = Aliases(8, 1, 4, 1, 1)
        self.assertNotIn(15, lang.levels(0))
        self.assertRaises(ValueError, lang.materialize, (15,)+lang.lo[1:])
        self.assertRaises(ValueError, lang.materialize, lang.hi)
        self.assertRaises(ValueError, lang.build, ((2,),)*15)
        self.assertRaises(ValueError, lang.build, ((),)*15)
        self.assertRaises(ValueError, Aliases, 3, 1, 4)
        self.assertRaises(ValueError, Aliases, 8, 0, 4)

    def test_mass_vectors_and_tv(self):
        # Independent meet-in-the-middle count when the Kraft cap binds.
        lang = Aliases(2, 2, 2, 1, 0)
        left = Counter(map(sum, product((2, 3, 4), repeat=10)))
        right = Counter(map(sum, product((4, 6, 8), repeat=5)))
        n = sum(a*b for i, a in left.items() for j, b in right.items() if i+j <= 64)
        self.assertLess(n, 3**15)
        self.assertEqual(vector_count(lang)["feasible"], n)
        # Exhaust the 32,768 vectors in a binary count grid.
        binary = Aliases(2, 1, 2)
        total, peak = 0, F(0)
        for counts in product((1, 2), repeat=15):
            x = [u*k for u, k in zip(binary.base, counts)]
            if sum(x) <= binary.cap:
                total += 1
                # TV with a binary multiplier is attained on the doubled event.
                high = sum(u for u, k in zip(binary.base, counts) if k == 2)
                peak = max(peak, F(2*high, sum(x))-F(high, sum(binary.base)))
        self.assertEqual(total, vector_count(binary)["feasible"])
        self.assertEqual(peak, exact_tv(binary)["maximum"])
        joint = Aliases(8, 1, 4, 1, 1)
        self.assertLess(vector_count(joint)["feasible"], 15**15)
        self.assertEqual(exact_tv(joint)["maximum"], F(3, 5))

    def test_global_edit_thresholds(self):
        lang = Aliases(8, 1, 4, 1, 1)
        self.assertEqual(len(set(all_counts(2))), 466)
        for unique, budget, safe, bad in [(False, 1, F(9, 164), F(-1, 12)),
                                          (True, 2, F(3, 52), F(-1, 14))]:
            self.assertEqual(independent_safe(budget, unique), safe)
            self.assertEqual(constrained(lang, budget, unique)["gap"], safe)
            self.assertEqual(constrained(lang, budget+1, unique)["gap"], bad)

    def test_scratch_and_controls(self):
        rows = original_grammar()
        self.assertEqual(rows["delete_up_to_63"]["coupled"]["gap"], F(159, 4616))
        self.assertEqual(rows["delete_64"]["coupled"]["gap"], F(-5, 144))
        self.assertEqual(rows["add_one"]["coupled"]["gap"], F(-11, 168))
        self.assertEqual(controls()["heterogeneous_ratio"], F(8, 17))
        # Independently enumerate all sorted deletion profiles up to 63.
        worst = F(1)
        for a in range(13):
            for b in range(a, (63-a)//4+1):
                for c in range(b, (63-a-b)//3+1):
                    for d in range(c, (63-a-b-c)//2+1):
                        # For fixed top four, deleting more from the smallest
                        # only increases their positive normalized advantage.
                        top = 256-a-b-c-d
                        worst = min(worst, F(9*top-1536, 16*(320+top+64-d)))
        self.assertEqual(worst, F(159, 4616))

    def replay(self, p, d, check):
        q = list(p)
        for i, j, moved in check["moves"]:
            q[i] -= F(moved)
            q[j] += F(moved)
        self.assertTrue(min(q) >= 0 and sum(q) == 1)
        self.assertLessEqual(tv(p, q), F(check["radius"]))
        self.assertEqual(dot(q, d), F(check["shifted"]))

    def test_all_case_witnesses(self):
        data = receipt()
        self.assertEqual(data["tasks"], list(map(list, TESTS)))
        self.assertEqual(len(data["cases"]), 24)
        for row in data["cases"]:
            lang = Aliases(*(row[k] for k in ("ratio", "low", "high", "shorten", "extend")))
            options = choices(row["layout"])
            ids = {x.ids: x for x in options}
            orig = tuple(F(x, lang.cap) for x in lang.original)
            source = deployment(orig, FOLLOW)
            tv_case = row["tv"]
            law = deployment(verify(lang.build(tv_case["edits"])[0]), FOLLOW)
            self.assertEqual(tv(source, law), F(tv_case["maximum"]))
            for mode, c in row["comparisons"].items():
                for code, check in [(c, c["first_nonpositive"]), (c["at_radius"], c["at_radius"])]:
                    mass = verify(lang.build(code["edits"])[0])
                    a, b = ids[tuple(code["omega"])], ids[tuple(code["primitive"])]
                    self.assertIn(a, mass_optimum(options, orig if mode == "frozen" else mass))
                    self.assertIn(b, optimum(options, 0))
                    p = source if mode == "fixed" else deployment(mass, FOLLOW)
                    d = signs(a, b)
                    if code is c:
                        self.assertEqual(sum(mass), F(c["kraft"]))
                        self.assertEqual(dot(p, d), F(c["gap"]))
                        self.assertEqual(F(check["radius"]), max(0, F(c["gap"])/2))
                        self.assertEqual(F(check["shifted"]), min(0, F(c["gap"])))
                    else:
                        self.assertEqual(F(check["radius"]), RADIUS)
                    self.replay(p, d, check)

    def test_budget_and_mean_witnesses(self):
        data = receipt()
        options = choices("individual")
        for row in data["edit_budget"]["frontiers"]:
            lang = Aliases(8, row["low"], row["high"], 1, 1)
            for c in row["cases"]:
                edits = c["edits"]
                self.assertLessEqual(sum(abs(len(ds)-2) for ds in edits), c["budget"])
                weights = verify(lang.build(edits)[0])
                winners = mass_optimum(options, weights)
                self.assertEqual(len(winners), 1 if row["unique"] else c["winners"])
                a = next(x for x in winners if x.ids == tuple(c["omega"]))
                b = next(x for x in optimum(options, 0) if x.ids == tuple(c["primitive"]))
                p, d = deployment(weights, FOLLOW), signs(a, b)
                self.assertEqual(dot(p, d), F(c["gap"]))
                self.replay(p, d, c["first_nonpositive"])
                self.replay(p, d, c["at_radius"])
        for row in data["mean"]:
            lang = Aliases(row["ratio"], 1, 4, row["bits"], row["bits"])
            w = verify(lang.build(row["edits"])[0])
            mean = tuple(x/len(ds) for x, ds in zip(w, row["edits"]))
            options = choices(row["layout"])
            p = deployment(mean, FOLLOW)
            scores = values(options, p)
            a = min(mass_optimum(options, mean), key=scores.get)
            b = max(optimum(options, 0), key=scores.get)
            self.assertEqual(scores[a]-scores[b], F(row["gap"]))
            self.replay(p, signs(a, b), row["at_radius"])


if __name__ == "__main__":
    unittest.main()
