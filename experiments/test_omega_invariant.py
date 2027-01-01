"""Independent checks for the semantic prior and full transfer curves."""

from dataclasses import replace
from fractions import Fraction as F
from itertools import product
import json
import unittest

from omega_bounds import dot, tv
from omega_grammar import TESTS, WORDS, choices
from omega_invariant import DIR, FOLLOW, MODES, RADIUS, audit_subsets, pool
from omega_phase import deployment, mass_optimum, optimum, signs
from omega_quotient import (INDEX, TABLES, compile_quotient, groups, live_weights, omega,
                            quotient, semantic_code, semantic_weights, subset)
from omega_recode import Recoding, programs
from omega_shift_curve import at, curve, shift_witness


def read():
    return json.loads((DIR/"receipt.json").read_text(encoding="utf-8"))


def binary_frontier(layout):
    """Exhaust 2^15 codes for 4:1, one-bit extension. No region solver.

    Sum probabilities directly on the three test panels. Cache the two disjoint
    blocks of task masses and scores for each code, then take their product.
    """
    options = choices(layout)
    primary = optimum(options, 0)
    # Macro masses are 4 or 8, primitives 1 or 2. All individual winners
    # must be four macros. In the ring score all 120 choices from scratch.
    eligible = [a for a in options if layout == "ring" or a.macros == 4]
    classes = [tuple(WORDS.index(w) for w in a.classes) for a in eligible]
    pp = list(product((1, 2), repeat=10))
    mm = list(product((4, 8), repeat=5))
    total = [sum(p) for p in pp]
    pscores = [[sum(p[j] for j in ids if j < 10) for ids in classes] for p in pp]
    primary_loss = []
    # The first 40 tasks are the same-row pairs. A separated winner
    # solves none, so all primitive wins there are losses for the selector.
    for p in pp:
        tasks = [8*p[w[0]-1] for w in TESTS[:40]]
        primary_loss.append([sum(tasks[j] for j in range(40) if b.solved >> j & 1)
                             for b in primary])
    triples = set()
    for m in mm:
        scores = [sum(m[j-10] for j in ids if j >= 10) for ids in classes]
        # The other 60 tasks have weights 6 or 1 per unit starting mass
        # in units of 1/(32 * total). Decode the starting column directly.
        task = [(6 if len(w) == 4 else 1)*m[w[0]-1] for w in TESTS[40:]]
        by_winner = {}
        for i, base in enumerate(pscores):
            values = [u+v for u, v in zip(base, scores)]
            best = max(values)
            for index, value in enumerate(values):
                if value != best:
                    continue
                if index not in by_winner:
                    a = eligible[index]
                    if a.solved & ((1 << 40)-1):
                        raise ValueError("unexpected winning primitive task")
                    mm_payoffs = []
                    for b in primary:
                        d = signs(a, b)[40:]
                        w = sum(x for x, y in zip(task, d) if y > 0)
                        l = sum(x for x, y in zip(task, d) if y < 0)
                        mm_payoffs.append((w, l))
                    by_winner[index] = mm_payoffs
                z = 32*(total[i]+sum(m))
                for (w, l), p_loss in zip(by_winner[index], primary_loss[i]):
                    triples.add((z, w, l+p_loss))
    best = []
    for g, neg in sorted((F(w-l, z), -F(l, z)) for z, w, l in triples):
        if not best or -neg > best[-1][1]:
            best.append((g, -neg))
    return best


class SemanticTests(unittest.TestCase):
    def test_covered_mass(self):
        book = semantic_code(programs("direct", 2))
        live = tuple(pool().values())
        self.assertEqual(omega([], live, book), 0)
        self.assertEqual(omega([TABLES[0], TABLES[0], TABLES[10]], live, book), F(9, 128))
        self.assertEqual(omega(TABLES, live, book), F(25, 64))
        self.assertRaises(ValueError, omega, [(0,)], live, book)

    def test_complete_code_and_inventory(self):
        live = pool()
        code = semantic_code(programs("direct", 2))
        expected = (F(1, 128),)*10+(F(1, 16),)*5
        self.assertEqual(semantic_weights(code), expected)
        report = audit_subsets(live, code)
        self.assertEqual(report["local_subsets"], 385)
        self.assertEqual(report["inventories"], 31**10 * 15**5)
        few = subset(live, (-4,), (4,))
        self.assertEqual(quotient(few, code), expected)
        all_words = tuple(live.values())
        compiled = compile_quotient(all_words, code)
        self.assertEqual(compiled, compile_quotient(reversed(all_words), code))
        self.assertEqual(len(compiled), len(all_words))
        for c, row in zip(code, groups(compiled)):
            self.assertTrue(all(p.code.startswith(c) for p in row))
            self.assertEqual(sum(F(1, 2**(len(p.code)-len(c))) for p in row), 1)
        self.assertEqual(set(INDEX), set(TABLES))

    def test_same_trace_and_rejections(self):
        active = list(programs("direct", 2))
        code = semantic_code(active)
        old = active.pop(0)
        copies = [replace(old, code=old.code+s) for s in ("0", "10", "110", "111")]
        self.assertEqual(quotient(active+copies, code), semantic_weights(code))
        self.assertRaises(ValueError, quotient, active, code)
        self.assertRaises(ValueError, quotient, active+[old, copies[0]], code)
        self.assertRaises(ValueError, quotient, active+[replace(old, word=WORDS[1])], code)
        self.assertRaises(ValueError, quotient, active+[replace(old, swaps=((1, 1),))], code)
        self.assertRaises(ValueError, semantic_weights, code[:1]+code[:-1])

    def test_unequal_length_deletions(self):
        language = pool()
        before = subset(language, (0, 4), (0, 4))
        after = subset(language, (0, 4), (4,))
        book = semantic_code(programs("direct", 2))
        self.assertTrue(set(after) < set(before))
        self.assertEqual(quotient(after, book), quotient(before, book))
        weights = live_weights(groups(after))
        self.assertEqual({k: xs[-1]/xs[0] for k, xs in weights.items()},
                         {"sum": F(8, 17), "mean": F(16, 17), "shortest": F(1, 2)})
        row = read()["inventories"]["drop_short_macros"]
        self.assertEqual(F(row["quotient_on_raw"]["gap"]), F(-11, 70))
        self.assertEqual(F(row["policies"]["quotient"]["coupled"]["gap"]), F(13, 50))

    def test_exhaust_binary_edits(self):
        lang = Recoding("direct", 1, 0, 1)
        for layout in ("individual", "ring"):
            rows = curve(layout, lang, "coupled")
            self.assertEqual([(x["gap"], x["loss"]) for x in rows], binary_frontier(layout))

    def test_all_curve_intervals_and_codes(self):
        data = read()
        self.assertEqual(len(data["cases"]), 18)
        self.assertEqual(data["tables"], list(map(list, TABLES)))
        self.assertEqual(data["tasks"], list(map(list, TESTS)))
        count = 0
        for case in data["cases"]:
            layout = case["layout"]
            lang = Recoding("direct", case["header"], case["shorten"], case["extend"])
            original = semantic_weights(semantic_code(lang.original))
            options = choices(layout)
            ids = {x.ids: x for x in options}
            for mode in MODES:
                c = case["comparisons"][mode]
                rows = [dict(r, **{k: F(r[k]) for k in ("gap", "loss", "win", "start", "end")})
                        for r in c["frontier"]]
                count += len(rows)
                self.assertEqual(rows[0]["start"], 0)
                self.assertEqual(rows[-1]["end"], 1)
                for left, right in zip(rows, rows[1:]):
                    self.assertEqual(left["end"], right["start"])
                    self.assertLess(left["gap"], right["gap"])
                    self.assertLess(left["loss"], right["loss"])
                points = {F(0), F(1)}
                for r in rows:
                    self.assertTrue(r["start"] <= r["win"] <= r["end"])
                    points.update((r["start"], r["win"], r["end"], 1-r["loss"]))
                    weights = tuple(x/F(2)**j for x, j in zip(original, r["shifts"], strict=True))
                    self.assertTrue(sum(weights) <= 1)
                    self.assertTrue(all(-lang.shorten <= j <= lang.extend for j in r["shifts"]))
                    a = ids[tuple(r["omega"])]
                    b = ids[tuple(r["primitive"])]
                    self.assertIn(a, mass_optimum(options, original if mode == "frozen" else weights))
                    self.assertIn(b, optimum(options, 0))
                    p = deployment(original if mode == "fixed" else weights, FOLLOW)
                    d = signs(a, b)
                    self.assertEqual(dot(p, d), r["gap"])
                    self.assertEqual(sum(x for x, y in zip(p, d) if y == -1), r["loss"])
                    self.assertEqual(sum(x for x, y in zip(p, d) if y == 1), r["win"])
                # Check every linear interval against a direct minimum of all lines.
                ordered = sorted(points)
                points.update((x+y)/2 for x, y in zip(ordered, ordered[1:]))
                for rho in points:
                    direct = min(max(-1, r["gap"]-2*rho, -r["loss"]-rho) for r in rows)
                    self.assertEqual(at(rows, rho), direct)
                self.assertEqual(at(rows, 1), -1)
                for key in ("at_radius", "first_nonpositive"):
                    check = c[key]
                    rho = F(check["radius"])
                    self.assertEqual(rho, RADIUS if key == "at_radius" else max(0, F(c["gap"])/2))
                    self.assertEqual(at(rows, rho), F(check["shifted"]))
                    i = check["segment"]
                    r = rows[i]
                    raw = tuple(x << (lang.extend-j) for x, j in zip(lang.lo, r["shifts"]))
                    p = deployment(lang.lo if mode == "fixed" else raw, FOLLOW)
                    q = list(p)
                    for src, dest, amount in check["moves"]:
                        q[src] -= F(amount)
                        q[dest] += F(amount)
                    d = signs(ids[tuple(r["omega"])], ids[tuple(r["primitive"])])
                    self.assertTrue(min(q) >= 0 and sum(q) == 1 and tv(p, q) <= rho)
                    self.assertEqual(dot(q, d), F(check["shifted"]))
        self.assertEqual(count, 411)

    def test_curve_switch_and_edge(self):
        language = Recoding("direct", 2, 1, 1)
        rows = curve("individual", language, "coupled")
        self.assertEqual(len(rows), 18)
        self.assertEqual(rows[0]["end"], F(59, 260))
        self.assertEqual(at(rows, F(3, 80)), 0)
        self.assertEqual(at(rows, F(1, 4)), F(-5, 12))
        move = shift_witness("individual", language, "coupled", rows, F(1, 4))
        self.assertGreater(move["segment"], 0)
        self.assertRaises(ValueError, at, rows, 0.125)
        self.assertRaises(ValueError, at, rows, F(3, 2))
        edge = next(x for x in read()["cases"] if x["layout"] == "individual"
                    and x["ratio"] == "4" and x["shorten"] == 1)
        self.assertEqual(F(edge["comparisons"]["coupled"]["gap"]), F(-41, 180))
        self.assertEqual(read()["boundary"]["tied"], 1365)

    def test_reproduce_omega04(self):
        samples = json.loads((DIR.parent/"TGR-OMEGA-04/receipt.json").read_text(encoding="utf-8"))
        old = {(x["layout"], x["parameter"], x["shorten"], x["extend"]): x
               for x in samples["cases"] if x["family"] == "direct"}
        matches = 0
        for x in read()["cases"]:
            key = x["layout"], x["header"], x["shorten"], x["extend"]
            if key in old:
                for mode in MODES:
                    now = x["comparisons"][mode]
                    then = old[key]["comparisons"][mode]
                    self.assertEqual(now["gap"], then["gap"])
                    self.assertEqual(now["at_radius"]["shifted"], then["at_radius"]["shifted"])
                    matches += 1
        self.assertEqual(matches, 45)


if __name__ == "__main__":
    unittest.main()
