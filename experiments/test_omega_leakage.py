"""Independent checks of leakage, optimality, and certificate rejection."""

from decimal import Decimal, localcontext
from fractions import Fraction as F
import json
import random
import unittest

from omega_bounds import dot, tv
from omega_channel import (canonical_response, images, leak, respond_to_signal,
                           test_permutation as permute_tests)
from omega_leakage import (BITS, DIR, GAMES, LIMIT, RADIUS, SPECIAL, cutoff, draw, game,
                           phase, spectra, verify_report)
from omega_leakage_proof import PAIRS, actions, language, primary, scores
from omega_posterior import respond
from omega_rate import certify, decimal, distribution, log2_bounds
from omega_signal_game import symmetries


class InformationTests(unittest.TestCase):
    def test_logs(self):
        with localcontext() as ctx:
            ctx.prec = 80
            for x in (F(1), F(1, 8), F(5), F(5, 3), F(7, 200),
                      F(2**80-1, 2**80), F(1, 10**50), F(4, 3)):
                low, high = log2_bounds(x)
                if low == high:
                    self.assertEqual(low.denominator, 1)
                    self.assertEqual(F(2)**low.numerator, x)
                    continue
                val = decimal(x).ln()/Decimal(2).ln()
                self.assertLessEqual(decimal(low), val)
                self.assertLessEqual(val, decimal(high))
                self.assertLess(high-low, F(1, 10**24))
        self.assertRaises(ValueError, log2_bounds, F(0))
        self.assertRaises(ValueError, log2_bounds, 0.5)

    def test_posterior_formula(self):
        # Independent 08 optimizer over every primitive comparator and pooled law.
        for name in GAMES:
            for rho, w in ((F(1, 64), (28, 9, 7, 4, 2)),
                           (F(7, 200), (434, 33, 33, 0, 0)),
                           (LIMIT, (96, 2, 1, 1, 0))):
                n = sum(w)
                hits = tuple([0]*40+[n-w[i]-w[j] for i, j in PAIRS]+[0]*40)
                result = respond(GAMES[name], "individual", rho, hits, n)[-1]
                prices = [dot(w, v)/n for v in spectra(name, rho)]
                self.assertEqual(result["value"], min(prices))
                if name == "direct_extend" and rho == F(7, 200):
                    self.assertEqual(prices[2], F(99, 20000))
                    self.assertLess(prices[2], min(prices[:2]))
                    self.assertEqual(len(result["sources"]), 2)

    def test_equal_information_reversal(self):
        lo, hi = log2_bounds(F(5, 3))
        rho = F(7, 200)
        self.assertEqual(F(3, 40)-2*rho, F(1, 200))
        self.assertLess(game(SPECIAL, rho, lo)["upper"], -F(3, 10000))
        self.assertGreater(game(SPECIAL, rho, hi)["lower"], -F(4, 10000))
        # At the same information cost, direct unedited already saturates.
        self.assertEqual(game("direct", RADIUS, hi)["upper"], F(27, 160))

    def test_endpoints_and_kink(self):
        self.assertEqual(game(SPECIAL, RADIUS, 0)["lower"], F(1, 20))
        self.assertEqual(game(SPECIAL, RADIUS, 3)["upper"], F(3, 416))
        p = phase()["information"]
        for k in (F(1, 8), F(1), F(2)):
            self.assertLess(p[0][1], k)
            self.assertGreater(p[1][0], k)
            modes = game(SPECIAL, RADIUS, k)["proof"]["channel"]
            self.assertEqual({row["mode"] for row in modes}, {0, 1})
        for b in (F(1, 10**30), F(2321928094887362, 10**15)):
            v = game(SPECIAL, RADIUS, b)
            self.assertLess(v["upper"]-v["lower"], F(1, 10**12))

    def test_threshold_and_invalid_inputs(self):
        left, right = cutoff(SPECIAL, 1)
        self.assertLess(left["radius"], right["radius"])
        self.assertGreater(left["lower"], 0)
        self.assertLess(right["upper"], 0)
        self.assertEqual(cutoff(SPECIAL, 0)[0]["radius"], LIMIT)
        self.assertRaises(ValueError, spectra, SPECIAL, F(1, 2))
        self.assertRaises(ValueError, spectra, "broad", 0)
        self.assertRaises(ValueError, game, SPECIAL, RADIUS, -1)
        self.assertRaises(ValueError, game, SPECIAL, RADIUS, 0.25)

    def test_receipt_and_corruption(self):
        r = json.loads((DIR/"receipt.json").read_text(encoding="utf-8"))
        verify_report(r)
        self.assertEqual(sum(len(c["samples"]) for c in r["cases"]), 330)
        for c in r["cases"]:
            for j in range(0, len(c["samples"]), len(BITS)):
                v = [F(s["lower"]) for s in c["samples"][j:j+len(BITS)]]
                self.assertEqual(v, sorted(v, reverse=True))
        r["cases"][0]["samples"][0]["upper"] = "1"
        self.assertRaises(ValueError, verify_report, r)
        p = game(SPECIAL, RADIUS, 1)["proof"]
        p["channel"] = [dict(weight=1, tickets=[1, 0, 0, 0, 0], mode=1)]
        self.assertRaises(ValueError, certify, spectra(SPECIAL, RADIUS), 1, p)
        p = game(SPECIAL, RADIUS, 1)["proof"]
        p["reference"][0] = (1, 1, 1, 1, 1)
        self.assertRaises(ValueError, certify, spectra(SPECIAL, RADIUS), 1, p)


class ChannelTests(unittest.TestCase):
    def test_sampler(self):
        rng = random.Random(9)
        self.assertEqual(draw("ring", rng)[0], (0, 6, 8))
        a, code = draw("individual", rng)
        self.assertTrue(min(a) >= 10 and len(a) == 4)
        self.assertEqual(code["kraft"], F(27, 32))
        for ids in (a, (0, 1, 2, 3), (0, 1, 5, 6)):
            sig = leak(SPECIAL, game(SPECIAL, RADIUS, 1), ids, rng)
            b, q = respond_to_signal(SPECIAL, RADIUS, sig)
            self.assertIn(b, primary("individual"))
            self.assertEqual(sum(q), 1)
            self.assertGreaterEqual(min(q), 0)
            g = symmetries("individual")[sig[1]]
            src = language(SPECIAL, sig[0])[2]
            self.assertEqual(tv(q, [src[i] for i in permute_tests(g)]), RADIUS)

    def test_actual_information_and_gap(self):
        block = actions("individual")[-1]
        answer = game(SPECIAL, RADIUS, 1)
        gap = used = F(0)
        # Expand the 240 signal labels on the five draws. Recover actual
        # output marginals, information and payoffs in original task order.
        for item in answer["proof"]["channel"]:
            m, weight = item["mode"], item["weight"]
            p = distribution(item["tickets"])
            order = canonical_response(SPECIAL, RADIUS, m)[2][-1]
            for j in range(240):
                b, q = respond_to_signal(SPECIAL, RADIUS, (m, j))
                b = primary("individual")[b]
                probs = [p[order.index(images(a.ids)[j])]/48 for a in block]
                self.assertEqual(sum(probs)/5, F(1, 240))
                for a, prob in zip(block, probs):
                    cost = sum(x*(((a.solved >> h) & 1)-((b.solved >> h) & 1))
                               for h, x in enumerate(q))
                    gap += weight*prob*cost/5
                    used += weight*prob*log2_bounds(240*prob)[1]/5
        self.assertEqual(gap, answer["upper"])
        self.assertLessEqual(used, 1)
        self.assertGreater(used, F(999, 1000))

    def test_pooled_signal(self):
        rho, name = F(7, 200), "direct_extend"
        q, b, _ = canonical_response(name, rho, 2)
        p0, p1 = [language(name, i)[2] for i in (0, 1)]
        nominal = [(4*x+11*y)/15 for x, y in zip(p0, p1)]
        self.assertEqual(tv(q, nominal), rho)
        vals = scores("individual", q, primary("individual")[b])
        self.assertEqual(tuple(sorted(vals[-1])), spectra(name, rho)[2])


if __name__ == "__main__":
    unittest.main()
