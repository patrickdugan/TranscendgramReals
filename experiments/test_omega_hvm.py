"""Unit tests for TGR-HVM-OMEGA-01 (Midpoint Trees, Bitstring DSL, Stagecraft, & HVM4 receipt)."""

from __future__ import annotations

import json
import pathlib
import random
import unittest
from fractions import Fraction as F

import omega_fixture as of
import omega_hvm_bench as bench
import omega_midpoint as om
import stagecraft_panel as sp
from hvm_runtime import find_hvm4


class TestMidpointTrees(unittest.TestCase):
    def test_dyadic_roundtrip_and_arithmetic(self) -> None:
        vals = [F(k, 16) for k in range(-16, 17)]
        for a in vals:
            ta = om.from_dyadic(a)
            self.assertTrue(om.is_canonical(ta))
            self.assertEqual(om.to_fraction(ta), a)
            self.assertEqual(om.to_fraction(om.cneg(ta)), -a)
            self.assertTrue(om.is_canonical(om.cneg(ta)))
            self.assertEqual(om.to_fraction(om.half(ta)), a / 2)
            self.assertEqual(om.to_fraction(om.dbl(ta)), max(F(-1), min(F(1), 2 * a)))

        for a in vals[::4]:
            for b in vals[::4]:
                ta, tb = om.from_dyadic(a), om.from_dyadic(b)
                m = om.avg(ta, tb)
                self.assertTrue(om.is_canonical(m))
                self.assertEqual(om.to_fraction(m), (a + b) / 2)
                s = om.add(ta, tb)
                self.assertTrue(om.is_canonical(s))
                self.assertEqual(om.to_fraction(s), max(F(-1), min(F(1), a + b)))
                cmp_val = om.cmp_canonical(ta, tb)
                exp_cmp = -1 if a < b else (1 if a > b else 0)
                self.assertEqual(cmp_val, exp_cmp)

    def test_prefix_code_isomorphism_and_collision_rejection(self) -> None:
        codes = ["0", "10", "110", "1110", "1111"]
        tr = om.prefix_codes_to_midpoint(codes)
        self.assertEqual(om.to_unit_fraction(om.norm(tr)), F(1))
        sub = ["0", "110", "1111"]
        tr_sub = om.prefix_codes_to_midpoint(sub)
        self.assertEqual(om.to_unit_fraction(om.norm(tr_sub)), F(1, 2) + F(1, 8) + F(1, 16))
        with self.assertRaises(ValueError):
            om.prefix_codes_to_midpoint(["0", "01"])

    def test_omega01_exact_ledger_and_tv(self) -> None:
        progs = tuple(of.grammar())
        for t in range(8):
            v, u, _ = of.ledger(progs, t)
            vc = [p.bits for p in progs if p.run(t)[0] == "verified"]
            uc = [p.bits for p in progs if p.run(t)[0] == "pending"]
            self.assertEqual(om.to_unit_fraction(om.norm(om.prefix_codes_to_midpoint(vc))), sum(v))
            self.assertEqual(
                om.to_unit_fraction(om.norm(om.prefix_codes_to_midpoint(vc + uc))),
                sum(v) + u,
            )

        rng = random.Random(20261231)
        for _ in range(5):
            # Random dyadic probability vectors of length 8 summing to 1
            raw_p = [rng.randint(0, 8) for _ in range(8)]
            raw_q = [rng.randint(0, 8) for _ in range(8)]
            p = [F(x, 64) for x in raw_p]
            q = [F(x, 64) for x in raw_q]
            tv_ref = sum(abs(a - b) for a, b in zip(p, q)) / 2
            tv_mt, sim_tr = om.tv_via_midpoint(p, q)
            self.assertTrue(om.is_canonical(sim_tr))
            self.assertEqual(tv_mt, tv_ref)


class TestBitstringDSL(unittest.TestCase):
    def test_prefix_free_and_kraft(self) -> None:
        for d in (1, 2):
            progs = list(bench.dsl_gen_all(d, False))
            self.assertEqual(len(progs), bench.dsl_grammar_size(d, False))
            codes = sorted(bench.dsl_encode(p) for p in progs)
            for a, b in zip(codes, codes[1:]):
                self.assertFalse(b.startswith(a))
            for p in progs:
                self.assertEqual(len(bench.dsl_encode(p)), bench.dsl_bitlen(p))
            kraft = sum((F(1, 1 << bench.dsl_bitlen(p)) for p in progs), F(0))
            self.assertLess(kraft, 1)

    def test_d4_size(self) -> None:
        self.assertEqual(bench.dsl_grammar_size(2, False), 115)
        self.assertEqual(bench.dsl_grammar_size(3, False), 15115)
        self.assertEqual(bench.dsl_grammar_size(4, False), 228947131)


class TestStagecraftPanel(unittest.TestCase):
    def test_frozen_panel_non_sealed_and_exact_solvers(self) -> None:
        panel = json.loads(sp.DEFAULT_PANEL_PATH.read_text(encoding="utf-8"))
        self.assertFalse(panel["sealed_confirm_accessed"])
        self.assertEqual(panel["split"], "train_only")
        self.assertEqual(panel["count"], 30)
        for p in panel["puzzles"]:
            ref = [tuple(s) for s in p["oracle_solutions"]]
            gac = sp.solve_gac_mrv(p)
            bt = sp.solve_backtrack_staged(p)
            self.assertEqual(gac["solutions"], ref, p["puzzle_id"])
            self.assertEqual(bt["solutions"], ref, p["puzzle_id"])

    def test_compiled_c_and_rust_stagecraft_parity(self) -> None:
        panel = json.loads(sp.DEFAULT_PANEL_PATH.read_text(encoding="utf-8"))
        sample = panel["puzzles"][:4] + panel["puzzles"][-2:]
        res = sp.run_compiled_stagecraft_baselines(sample, reps=5)
        for i, p in enumerate(sample):
            ref = [tuple(s) for s in p["oracle_solutions"]]
            gac = sp.solve_gac_mrv(p)
            bt = sp.solve_backtrack_staged(p)
            if res["c_compiled"]:
                cr = res["c_rows"][i]
                self.assertEqual(cr["c_bt_solutions"], ref)
                self.assertEqual(cr["c_gac_solutions"], ref)
                self.assertEqual(cr["c_bt_nodes"], bt["nodes"])
                self.assertEqual(cr["c_bt_checks"], bt["constraint_checks"])
                self.assertEqual(cr["c_gac_nodes"], gac["nodes"])
                self.assertEqual(cr["c_gac_steps"], gac["gac_steps"])
            if res["rust_compiled"]:
                rr = res["rust_rows"][i]
                self.assertEqual(rr["rust_bt_solutions"], ref)
                self.assertEqual(rr["rust_bt_nodes"], bt["nodes"])
                self.assertEqual(rr["rust_bt_checks"], bt["constraint_checks"])


class TestReceiptAndHygiene(unittest.TestCase):
    def test_saved_receipt_and_live_hvm4_if_present(self) -> None:
        if not bench.RECEIPT_PATH.is_file():
            self.skipTest("receipt.json not yet written")
        bench.check_saved_receipt(find_hvm4())

    def test_no_local_path_leaks_in_artifacts(self) -> None:
        if not bench.OUT_DIR.is_dir():
            return
        for p in bench.OUT_DIR.rglob("*"):
            if p.is_file() and p.suffix in (".md", ".json", ".txt"):
                txt = p.read_text(encoding="utf-8")
                self.assertNotIn("C:\\Users\\", txt, f"Windows local path leak in {p.name}")
                self.assertNotIn("/Users/", txt, f"macOS local path leak in {p.name}")
                self.assertNotIn("hf_", txt, f"HF token prefix leak in {p.name}")


if __name__ == "__main__":
    unittest.main()
