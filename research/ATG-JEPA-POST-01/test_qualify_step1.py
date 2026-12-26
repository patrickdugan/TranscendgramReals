"""Unit tests for ATG-JEPA-POST-01 Step-1 qualification gate, paired stats, and pinned EvalMath blob."""
from __future__ import annotations

import hashlib
import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

MOD_PATH = Path(__file__).resolve().parent / "qualify_step1.py"
SPEC = importlib.util.spec_from_file_location("qualify_step1", MOD_PATH)
assert SPEC is not None and SPEC.loader is not None
Q = importlib.util.module_from_spec(SPEC)
sys.modules["qualify_step1"] = Q
SPEC.loader.exec_module(Q)


class AtgJepaPost01Tests(unittest.TestCase):
    def test_exact_sign_test_and_bootstrap_ci(self):
        st = Q.exact_sign_test([0.1, 0.2, 0.0, -0.05, 0.0])
        self.assertEqual((st["pos"], st["neg"], st["tie"]), (2, 1, 2))
        self.assertAlmostEqual(st["p_one_sided_gt"], 0.5)
        self.assertAlmostEqual(st["p_two_sided"], 1.0)
        st_all_pos = Q.exact_sign_test([0.1] * 8)
        self.assertAlmostEqual(st_all_pos["p_one_sided_gt"], 1 / 256)
        self.assertAlmostEqual(st_all_pos["p_two_sided"], 2 / 256)
        ci = Q.bootstrap_ci([0.2] * 12)
        self.assertAlmostEqual(ci[0], 0.2, places=12)
        self.assertAlmostEqual(ci[1], 0.2, places=12)

    def test_paired_contrast_from_hits(self):
        # 2 roots, 4 prefixes, 20 words
        ha = [np.ones((4, 20), dtype=bool), np.zeros((4, 20), dtype=bool)]
        hb = [np.zeros((4, 20), dtype=bool), np.zeros((4, 20), dtype=bool)]
        # Make root 0 prefix 0 fail one reversible word in A -> 3/4 vs 0/4
        ha[0][0, Q.REV[0]] = False
        res = Q.paired_contrast_from_hits(ha, hb)
        self.assertEqual(res["a_rev_all"], 3)
        self.assertEqual(res["b_rev_all"], 0)
        self.assertEqual(res["paired_prefix_gain"], 3)
        self.assertEqual(res["paired_prefix_loss"], 0)
        self.assertEqual(res["per_root_diff"], [0.75, 0.0])

    def test_step1_gate_blocks_on_wrong_clock_and_excess_clean_corruption(self):
        # Synthetic passing real arm vs failing rot arm
        good_k1 = {"a_rate": 0.40, "b_rate": 0.05, "mean_diff": 0.35, "ci95": [0.20, 0.50]}
        good_k3 = {"a_rate": 0.30, "b_rate": 0.05, "mean_diff": 0.25, "ci95": [0.10, 0.40]}
        weak_k1 = {"a_rate": 0.01, "b_rate": 0.005, "mean_diff": 0.005, "ci95": [-0.01, 0.02]}
        bad_k3 = {"a_rate": 0.01, "b_rate": 0.05, "mean_diff": -0.04, "ci95": [-0.08, 0.0]}
        rot_vs_real_neg = {"mean_diff": -0.39, "ci95": [-0.50, -0.25]}

        # Case 1: real passes, rot fails -> Step 2 authorized (real only, NO rotation arm)
        g_pass = Q.evaluate_step1_gate(
            real_vs_wc_k1=good_k1,
            rot_vs_wc_k1=weak_k1,
            rot_vs_real_k1=rot_vs_real_neg,
            real_vs_wc_k3=good_k3,
            rot_vs_wc_k3=bad_k3,
            max_sham_rate_k1=0.02,
            reset_drop_real_k1=0.01,
            reset_gross_corrupt_real_k1=0.01,
            samebit_clean_rev_drop_k1=0.04,
        )
        self.assertTrue(g_pass["step2_authorized_by_step1"])
        self.assertFalse(g_pass["step2_rotation_arm_authorized"])

        # Case 2: excess clean corruption blocks Step 2 even with strong rev_all!
        g_clean_fail = Q.evaluate_step1_gate(
            real_vs_wc_k1=good_k1,
            rot_vs_wc_k1=weak_k1,
            rot_vs_real_k1=rot_vs_real_neg,
            real_vs_wc_k3=good_k3,
            rot_vs_wc_k3=bad_k3,
            max_sham_rate_k1=0.02,
            reset_drop_real_k1=0.01,
            reset_gross_corrupt_real_k1=0.01,
            samebit_clean_rev_drop_k1=0.27,
        )
        self.assertFalse(g_clean_fail["step2_authorized_by_step1"])
        self.assertIn("excess_clean_or_reset_corruption", g_clean_fail["real_arm_gate"]["failed_reasons"])

        # Case 3: unseen-gap wrong-clock regression blocks Step 2!
        g_unseen_fail = Q.evaluate_step1_gate(
            real_vs_wc_k1=good_k1,
            rot_vs_wc_k1=weak_k1,
            rot_vs_real_k1=rot_vs_real_neg,
            real_vs_wc_k3=bad_k3,
            rot_vs_wc_k3=bad_k3,
            max_sham_rate_k1=0.02,
            reset_drop_real_k1=0.01,
            reset_gross_corrupt_real_k1=0.01,
            samebit_clean_rev_drop_k1=0.02,
        )
        self.assertFalse(g_unseen_fail["step2_authorized_by_step1"])
        self.assertIn("wrong_clock_beats_aligned_at_unseen_gap_k3", g_unseen_fail["real_arm_gate"]["failed_reasons"])

    def test_vendored_evalmath_exact_blob(self):
        p = Path(__file__).resolve().parent / "vendor" / "evalmath_preflight.py"
        raw = p.read_bytes()
        blob = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
        self.assertEqual(blob, Q.EXPECTED_EVALMATH_BLOB)


if __name__ == "__main__":
    unittest.main()
