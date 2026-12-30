"""Pure-integer soundness tests and full Distillfall certificate checks for TGR-OMEGA-22."""
from fractions import Fraction
import gzip
from itertools import product
import json
from random import Random
import unittest

from tgr13_ingest import canonical, digest
from tgr14 import schedule_summary
from tgr18_bounds import durations
from tgr20 import CAP, references
from tgr21_bounds import certify, joined, profile
from tgr22 import DIR, load, validate
from tgr22_cut import SCALE, mir, upper, verify_tree
from tgr22_lp import instance, model, strengthen
from tgr22_opt import (
    DL_EX,
    DM_EX,
    FLAT_SLOPE,
    L_EX,
    M_EX,
    TARGET,
    collect_boxes,
    decompose,
    dual_upper_gen,
    lag_obj,
    no_w2_obj,
    verify as verify_opt,
    verify_skill_proof,
    w12_dict,
)


class Small(unittest.TestCase):
    def test_mir_valid_on_bounded_integers(self):
        rng = Random(22)
        for _ in range(40):
            bounds = [(0, rng.randint(1, 3)) for _ in range(4)]
            rows = []
            for _ in range(3):
                a = {i: rng.randint(-3, 4) for i in range(4)}
                a = {i: c for i, c in a.items() if c}
                rhs = rng.randint(-2, 8)
                rows.append((a, rhs))
            feas = [x for x in product(*(range(lo, hi + 1) for lo, hi in bounds))
                    if all(sum(c * x[i] for i, c in a.items()) <= rhs for a, rhs in rows)]
            if not feas:
                continue
            weights = {r: rng.randint(0, 4) for r in range(len(rows))}
            D = rng.randint(2, 6)
            flip = {i for i in range(4) if rng.random() < 0.5}
            cut = mir(rows, bounds, weights, D, flip)
            if cut is None:
                continue
            a, rhs = cut
            for x in feas:
                self.assertLessEqual(sum(c * x[i] for i, c in a.items()), rhs)

    def test_dual_upper_gen_and_rejection(self):
        rows = [({0: 2, 1: 1}, 4), ({0: 1, 1: 2}, 4)]
        bounds = [(0, 3), (0, 3)]
        obj = [3, 3]
        ub = dual_upper_gen(rows, bounds, obj, [(0, 100), (1, 100)], 100)
        self.assertEqual(ub, 800)
        for x0, x1 in product(range(4), range(4)):
            if 2 * x0 + x1 <= 4 and x0 + 2 * x1 <= 4:
                self.assertLessEqual((obj[0] * x0 + obj[1] * x1) * 100, ub)
        self.assertRaises(ValueError, dual_upper_gen, rows, bounds, obj, [(0, -1)], 100)
        self.assertRaises(ValueError, dual_upper_gen, rows, bounds, obj, [(5, 1)], 100)

    def test_verify_skill_proof_nodes_and_tamper(self):
        # 2 binary variables: x0 + x1 <= 1; w1 = 2*x0, w2 = 3*x1 -> w12 = 2*x0 + 3*x1; sc[0] = x0 + x1.
        blk = dict(
            vlist=[10, 11],
            vmap={10: 0, 11: 1},
            bounds=[(0, 1), (0, 1)],
            cons=[({0: 1, 1: 1}, 1)],
            svec=[[1, 1], [0, 0], [0, 0], [0, 0]],
            wvec=[[2, 0], [0, 3], [0, 0]],
            names=[("item", "s", 1), ("item", "s", 1)],
        )
        # Infeasibility Farkas check: w12 >= 4 is infeasible since x0+x1<=1 implies w12<=3.
        # Rows: 0: x0+x1<=1, 1: -2*x0-3*x1<=-4. 3*row0 + 1*row1 => x0 <= -1, min lhs = 0 > -1 => gap = -1 < 0.
        pr_inf = dict(scale=10, cuts=[], tree=["INF", [(0, 3), (1, 1)]])
        self.assertIsNone(verify_skill_proof(blk, {}, [({0: -2, 1: -3}, -4)], [1, 1], pr_inf))
        # Tamper Farkas (weak multiplier fails gap < 0).
        bad_inf = dict(scale=10, cuts=[], tree=["INF", [(0, 1), (1, 1)]])
        self.assertRaises(ValueError, verify_skill_proof, blk, {}, [({0: -2, 1: -3}, -4)], [1, 1], bad_inf)

        # W12 dichotomy: w12 <= 2 (max obj=1) vs w12 >= 3 (x0=0,x1=1 => max obj=1).
        # Row 0: x0+x1<=1; row 1 (left): 2x0+3x1<=2; row 1 (right): -2x0-3x1<=-3.
        pr_w12 = dict(
            scale=10,
            cuts=[],
            tree=["W12", 2, [[(0, 10)]], [[(0, 10)]]],
        )
        self.assertEqual(verify_skill_proof(blk, {}, (), [1, 1], pr_w12), 1)

        # SC dichotomy: sc[0] <= 0 (obj=0) vs sc[0] >= 1 (obj=1).
        pr_sc = dict(
            scale=10,
            cuts=[],
            tree=["SC", 0, 0, [[(1, 10)]], [[(0, 10)]]],
        )
        self.assertEqual(verify_skill_proof(blk, {}, (), [1, 1], pr_sc), 1)

        # Recursive sub-proof split on x0 (local index 0).
        pr_sub = dict(sub=[0, 0, dict(scale=10, cuts=[], tree=[[(0, 10)]]), dict(scale=10, cuts=[], tree=[[(0, 10)]])])
        self.assertEqual(verify_skill_proof(blk, {}, (), [1, 1], pr_sub), 1)

        # w1split + lemmas: on w1 <= 1 prove sc[0] <= 1 then obj <= 1; on w1 >= 2 prove obj <= 1.
        pr_wl = dict(
            w1split=[
                1,
                dict(
                    lemmas=[[0, 1, dict(scale=10, cuts=[], tree=[[(0, 10)]])]],
                    main=dict(scale=10, cuts=[], tree=[[(0, 10)]]),
                ),
                dict(scale=10, cuts=[], tree=[[(0, 10)]]),
            ]
        )
        self.assertEqual(verify_skill_proof(blk, {}, (), [1, 1], pr_wl), 1)

    def test_exact_obj_identities(self):
        # Verify lag_obj == no_w2_obj - FLAT_SLOPE * w12 on every skill block.
        data = instance()
        m = model(data)
        nb = len(m.constraints)
        strengthen(m, data)
        skills, _, _, blocks = decompose(m, nb)
        self.assertEqual(len(skills), 13)
        self.assertEqual(DM_EX * DL_EX, 5_998_252)
        self.assertEqual(FLAT_SLOPE, DM_EX * 61)
        for s in skills:
            blk = blocks[s]
            oi = lag_obj(blk, M_EX, L_EX, DM_EX, DL_EX)
            onw = no_w2_obj(blk)
            w12 = w12_dict(blk)
            for j in range(len(blk["bounds"])):
                self.assertEqual(oi[j], onw[j] - FLAT_SLOPE * w12.get(j, 0))


class Distillfall(unittest.TestCase):
    def test_schedule_and_receipt(self):
        rows, replay, games = references()
        receipt = json.loads((DIR / "receipt.json").read_text(encoding="utf-8"))
        self.assertEqual(receipt["schema"], "TGR22.v2")
        self.assertEqual(receipt["lower"], TARGET)
        self.assertEqual(receipt["upper"], TARGET)
        self.assertTrue(receipt["opt_certified"])
        self.assertEqual(receipt["lower"], 3663)
        self.assertEqual(receipt["upper"], 3663)
        # Randomized lottery bound must stay strictly separate from deterministic rounding.
        lot = Fraction(receipt["lottery_bound"])
        self.assertEqual(lot, Fraction(1839205184314017, 500000000000))
        self.assertGreater(lot, 3678)

        plan = load("schedule")["waves"]
        limit = min(cost for _, _, _, prompts, _ in games for cost in prompts.values())
        self.assertEqual(receipt["prompt_limit"], limit)
        d, summary, cases = validate(plan, rows, replay, games, limit)
        self.assertEqual(summary, receipt["summary"])
        self.assertLessEqual(summary["prompt"], limit)
        self.assertEqual([[i for i in w if rows[i].replay] for w in plan], replay)
        self.assertEqual(min(c["value"] for c in cases.values()), 3663)
        for k, v in receipt["cases"].items():
            self.assertEqual(v["value"], cases[k]["value"])
            self.assertGreaterEqual(v["paired"]["known"], v["value"])
        for name in ("schedule", "proof", "proof_3663", "lottery"):
            self.assertEqual(digest(canonical(load(name))), receipt["certificates"][name])

    def test_certificates_pure_integer_and_tamper(self):
        data = instance()
        # Lottery upper bound (separate from deterministic optimum).
        ml = model(data, "lottery")
        cap = Fraction(upper(ml.constraints, ml.bounds, load("lottery"), SCALE), SCALE)
        self.assertEqual(cap, Fraction(1839205184314017, 500000000000))

        # Earlier tree certificate (<= 3664.999836405673).
        m = model(data)
        nb = len(m.constraints)
        strengthen(m, data)
        integral = Fraction(verify_tree(m, load("proof")), SCALE)
        self.assertEqual(integral, Fraction(3664999836405673, 1000000000000))

        # Exact optimality certificate (<= 3663, pure integer, zero HiGHS).
        cert = load("proof_3663")
        self.assertTrue(verify_opt(cert, m, nb))
        self.assertEqual(len(cert["lag_boxes"]), 10)
        self.assertEqual(len(cert["knap_boxes"]), 2)
        self.assertEqual(len(cert["skill_proofs"]), 99)

        # Tamper check: dropping a knapsack box or mutating a target must fail.
        bad = json.loads(json.dumps(cert))
        bad["target"] = 3662
        self.assertRaises(ValueError, verify_opt, bad, m, nb)
        bad2 = json.loads(json.dumps(cert))
        del bad2["knap_boxes"]["0110"]
        self.assertRaises(ValueError, verify_opt, bad2, m, nb)


if __name__ == "__main__":
    unittest.main()
