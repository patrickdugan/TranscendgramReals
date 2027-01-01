"""Self-contained replay checks. No private payloads or external models needed."""
from fractions import Fraction as F
from itertools import product
import json
import math
import unittest

from omega_phase import encode
from tgr13 import DIR, FILE, ARMS, PLAN, evaluate, inputs, manifest, study
from tgr13_controller import FLOOR, CAP, measurements, masses, plan, exact_tail
from tgr13_horizons import blind_price, short_ratio
from tgr13_ingest import key
from tgr13_priors import box, fixtures, prior, minimax


class MathTests(unittest.TestCase):
    def test_code_mean(self):
        support = [("01", "a"), ("11", "b")]
        alpha = prior(support)
        self.assertEqual(alpha, prior(support+[("00", "a")]))
        self.assertNotEqual(alpha, prior(support+[("000", "a")]))
        self.assertNotEqual(prior(support, True), prior(support+[("00", "a")], True))
        self.assertRaises(ValueError, prior, support+[("010", "c")])
        self.assertRaises(ValueError, prior, support+[("11", "c")])

    def test_extrema(self):
        for n in range(1, 10):
            p = F(n, 10)
            vals = [p*a/(p*a+(1-p)*b) for a, b in product((1, 2, 4), repeat=2)]
            self.assertEqual((min(vals), max(vals)), box(p, 4, 0))
        pair = prior([("000", 0), ("111", 1)], True)
        self.assertEqual(pair[0], F(15, 23))

    def test_fixture(self):
        f = fixtures()
        self.assertEqual(f["games"]["1/4"]["value"], F(59, 80))
        self.assertEqual(f["games"]["1/2"]["value"], F(1, 2))
        self.assertEqual(f["anchor_case"]["chance_compound"][0], [0])
        self.assertEqual(f["compound_case"]["chance_compound"][0], [1])

    def test_all_sensor_paths(self):
        # Directly sum conditional probabilities of every bit string.
        for e in (F(1, 4), F(1, 10)):
            n = 5
            g = minimax(n, F(1, 5), F(3, 5), e)
            for state, p in enumerate((e, 1-e)):
                actual = F(0)
                for seq in product((0, 1), repeat=n-1):
                    w = p**sum(seq)*(1-p)**(n-1-sum(seq))
                    for i in range(n):
                        prob = g["chance_compound"][i][sum(seq[:i])]
                        actual += w*(prob if state else 1-prob)/n
                self.assertEqual(actual, g["value"])

    def test_blind_interpolation(self):
        t = .73
        def price(j):
            return -math.log2(.6+.4*2**(-j*t))
        for n in range(2, 13):
            for k in range(1, n+1):
                q, r = divmod(n, k)
                fixed = (k-r)*price(q)+r*price(q+1)
                optimum = blind_price(n, k, t)
                self.assertLessEqual(optimum, k*price(n/k)+1e-12)
                if r:
                    self.assertGreater(optimum, fixed+1e-8)
                else:
                    self.assertAlmostEqual(optimum, fixed)

    def test_short_block_limit(self):
        x, d = F(3, 5), 2
        last = 2
        y = float(2*x*x/(3+2*x*x))
        for j in (1, 2, 3, 12, 32):
            lo, hi = short_ratio(x, d, j)
            self.assertLess(hi-lo, F(1, 10**16))
            self.assertTrue(2**(-math.log2(x)*y) < float(lo) < last)
            last = float(lo)


class LedgerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.src = inputs()
        cls.doc = json.loads((DIR/FILE).read_text())
        cls.event = dict(after_wave=1, prefix_sha256=cls.doc["prefix_sha256"][0],
                         parent_sha256=cls.src["evidence"]["adapter"], adapter_sha256="a"*64,
                         root_key=key("synthetic-01"), split="dev", verified=True,
                         panel="lmcb_dev_16", passed=False)

    def test_prior_enclosures(self):
        ms = masses()
        self.assertEqual(len(ms), 543)
        self.assertEqual(sum(v[0] for v in ms.values()), 1)
        self.assertLessEqual(sum(v[1] for v in ms.values()), 1)
        self.assertGreaterEqual(sum(v[2] for v in ms.values()), 1)
        self.assertTrue(all(v[2] >= v[1] > 0 for v in ms.values()))

    def test_splits(self):
        meta = self.src["evidence"]
        self.assertEqual(measurements(meta)["terminal_bash"], [5, 14])
        for bad in (dict(root_key=self.rows[7].root), dict(split="test"), dict(verified=False),
                    dict(root_key=meta["exclusions"][0]), dict(passed=1)):
            self.assertRaises(ValueError, measurements, meta, [dict(self.event, **bad)])
        self.assertRaises(ValueError, measurements, meta, [self.event, self.event])

    def test_feedback_causality(self):
        # Controlled counterfactual for policy wiring only. No neural outcome is asserted.
        updates = [dict(self.event, root_key=key("synthetic-%d" % k)) for k in range(20)]
        refreshed = manifest(updates)
        self.assertEqual(refreshed["waves"][0], self.doc["waves"][0])
        self.assertNotEqual(refreshed["waves"][1:], self.doc["waves"][1:])
        self.assertRaises(ValueError, plan, PLAN, [dict(self.event, prefix_sha256="0"*64)])
        self.assertRaises(ValueError, plan, PLAN, [dict(self.event, parent_sha256="0"*64)])

    def test_budget_and_tampering(self):
        row = self.doc["waves"]
        for slate in row:
            self.assertEqual(sum(self.rows[i].cost for i in slate), sum(CAP))
            self.assertEqual(sum(self.rows[i].cost for i in slate if self.rows[i].replay), CAP[1])
            for s in FLOOR:
                self.assertGreaterEqual(sum(self.rows[i].cost for i in slate if self.rows[i].skill == s),
                                        FLOOR[s])
        self.assertRaises(ValueError, evaluate, [row[0], row[0], *row[2:]])
        self.assertRaises(ValueError, evaluate, [row[0][1:], *row[1:]])
        self.assertRaises(ValueError, exact_tail, self.rows, [], 1)

    def test_saved_receipts(self):
        saved = json.loads((DIR/"receipt.json").read_text())
        proposal, result = study(saved)
        self.assertEqual(encode(result), encode(saved))
        self.assertEqual(encode(proposal), encode(self.doc))
        self.assertIsNone(proposal["future_counterfactual_outcome"])
        self.assertIsNone(result["historical_only"]["omega_norm_500k"]["logging_propensity"])
        self.assertEqual(result["native"][ARMS[2]]["classes"], 543)
        self.assertEqual({v["total"]["roots"] for v in result["comparisons"].values()}, {12885})


if __name__ == "__main__":
    unittest.main()
