#!/usr/bin/env python3
"""
Deterministic CPU-only pytest suite for TGR-RAMANUJAN-REAL-02:
  1. Lean 4.35.0 formalization hygiene, compilation, and `#print axioms` audit
  2. Benchmark 1 analytic gradients, SchurPowerBound numerical cross-check,
     and 4-arm tied-core early-exit soundness
  3. Benchmark 2 synthetic Galois/wall-broken calibration controls & determinism
  4. Committed receipt.json integrity, real-model dev audit invariants, and
     strict path/secret scrubbing across all deliverables.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
RESEARCH_DIR = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.tgr_schur_tempered_train import (
    complex_schur_metrics,
    henrici_schur_power_upper_bound,
    run_benchmark1,
    verify_analytic_gradients,
)
from experiments.tgr_real_cover_sieve import run_benchmark2


def test_lean_source_hygiene_and_optional_compile() -> None:
    lean_path = RESEARCH_DIR / "SchurKreissEarlyExit.lean"
    assert lean_path.is_file()
    src = lean_path.read_text(encoding="utf-8")

    assert "set_option autoImplicit false" in src
    code_no_block = re.sub(r"/-.*?-/", "", src, flags=re.S)
    code_only = re.sub(r"--[^\n]*", "", code_no_block)
    assert not re.search(r"\b(sorry|admit)\b", code_only)
    assert not re.search(r"^\s*axiom\b", code_only, flags=re.M)

    required_symbols = [
        "NormalZeroOvershoot",
        "SchurPowerBound",
        "KreissEarlyExitGate",
        "normal_monotone_early_exit_sound",
        "jordan_breaks_naive_early_exit",
        "schur_corrected_early_exit_sound",
        "approx_cover_defect_growth",
        "approx_cover_defect_isometric",
        "approx_cover_defect_schur_amplified",
        "approx_cover_telescoping_wall_bound",
        "approx_tower_composite_defect",
    ]
    for sym in required_symbols:
        assert sym in code_only, f"Missing required Lean symbol: {sym}"

    pub_thms = re.findall(r"^theorem\s+([A-Za-z0-9_.]+)", src, flags=re.M)
    assert len(pub_thms) >= 50

    # If elan with leanprover/lean4:v4.35.0 is available, compile & audit #print axioms!
    env = os.environ.copy()
    elan_bin = Path.home() / ".elan" / "bin"
    if elan_bin.is_dir():
        env["PATH"] = str(elan_bin) + os.pathsep + env.get("PATH", "")
    elan_exe = shutil.which("elan", path=env.get("PATH"))
    if elan_exe:
        tc_list = subprocess.run(
            [elan_exe, "toolchain", "list"], capture_output=True, text=True, env=env, check=False
        ).stdout
        if "v4.35.0" in tc_list:
            proc = subprocess.run(
                [elan_exe, "run", "leanprover/lean4:v4.35.0", "lean", str(lean_path)],
                capture_output=True, text=True, env=env, check=False,
            )
            assert proc.returncode == 0, f"Lean compile failed: {proc.stdout}\n{proc.stderr}"
            assert proc.stdout.strip() == "" and proc.stderr.strip() == ""

            # Full #print axioms check on every public theorem
            audit_src = "\n".join(
                [src, "", "namespace TGR.SchurKreissEarlyExit"]
                + [f"#print axioms {t}" for t in pub_thms]
                + ["end TGR.SchurKreissEarlyExit"]
            )
            with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False, encoding="utf-8") as f:
                f.write(audit_src)
                tmp_path = f.name
            try:
                ax_proc = subprocess.run(
                    [elan_exe, "run", "leanprover/lean4:v4.35.0", "lean", tmp_path],
                    capture_output=True, text=True, env=env, check=True,
                )
            finally:
                os.unlink(tmp_path)

            allowed = {"propext", "Classical.choice", "Quot.sound"}
            entries = re.findall(
                r"'([^']+)'\s+(does not depend on any axioms|depends on axioms:\s*\[[^\]]+\])",
                ax_proc.stdout,
            )
            assert len(entries) == len(pub_thms)
            for name, desc in entries:
                if "depends on axioms:" in desc:
                    inner = desc.split("[", 1)[1].rsplit("]", 1)[0]
                    ax_set = {a.strip() for a in inner.split(",") if a.strip()}
                    assert ax_set.issubset(allowed), f"Non-standard axiom on {name}: {ax_set}"


def test_benchmark1_analytic_gradients_and_cayley_orthogonality() -> None:
    audit = verify_analytic_gradients()
    assert audit["commutator_grad_max_err"] < 1e-8
    assert audit["cayley_orth_max_err"] < 1e-13
    assert audit["cayley_A_grad_max_err"] < 1e-8
    assert audit["cayley_beta_grad_max_err"] < 1e-8
    assert audit["tanh_bptt_grad_max_err"] < 1e-8


def test_benchmark1_schur_power_bound_and_jordan_witness() -> None:
    rng = np.random.default_rng(12345)
    for d in (2, 4, 8):
        for _ in range(25):
            W = rng.standard_normal((d, d)) * 0.4
            sm = complex_schur_metrics(W)
            rho = sm["rho"]
            u2 = sm["schur_upper_norm2"]
            for k in range(1, 13):
                actual = sm["pow_norms_first16"][k - 1]
                bound = henrici_schur_power_upper_bound(rho, u2, d, k)
                assert actual <= bound + 1e-9

    # Verify concrete Lean 4 witness: J = (1/4) * [[3, 12], [0, 3]] (rho = 0.75, eta = 3.0)
    rho = 0.75
    eta = 3.0
    J = np.array([[rho, eta], [0.0, rho]], dtype=np.float64)
    e2 = np.array([0.0, 1.0], dtype=np.float64)
    naive_bound = rho / (1.0 - rho)  # 3.0
    schur_bound = rho / (1.0 - rho) + eta / ((1.0 - rho) ** 2)  # 51.0
    err_h2 = float(np.linalg.norm(J @ e2))  # sqrt(9.5625) = 3.0923...
    err_star = float(np.linalg.norm(np.linalg.solve(np.eye(2) - J, J @ e2)))  # sqrt(9 + 2304)
    assert err_h2 > naive_bound
    assert err_star > naive_bound
    assert err_h2 <= schur_bound
    assert err_star <= schur_bound


def test_benchmark1_4arm_single_seed_soundness() -> None:
    res = run_benchmark1(seeds=[101])
    assert res["gpu_vram_mib"] == 0
    for task in ("linear_cascade_oscillator", "nonlinear_tanh_pointer_osc"):
        arms = res["tasks"][task]["arm_summaries"]
        for arm_name, s in arms.items():
            # Shear-corrected gate MUST have zero mismatches and zero bound violations
            assert s["schur_corrected_early_exit"]["total_mismatches"] == 0
            assert s["schur_corrected_early_exit"]["total_bound_violations_all_steps"] == 0
        orth = arms["arm_ramanujan_cayley_orth"]
        assert orth["mean_henrici_delta_f"] < 1e-10
        assert abs(orth["mean_peak_overshoot_ratio_24"] - 1.0) < 1e-5
        assert orth["naive_early_exit"]["total_mismatches"] == 0
        assert orth["naive_early_exit"]["total_bound_violations_all_steps"] == 0
        reg = arms["arm_schur_normal_reg"]
        spec = arms["arm_spectral_norm_only"]
        assert reg["mean_henrici_delta_f"] < spec["mean_henrici_delta_f"]


def test_benchmark2_synthetic_calibration_controls_and_determinism() -> None:
    r1 = run_benchmark2(synthetic_only=True)
    r2 = run_benchmark2(synthetic_only=True)
    assert r1["gpu_vram_mib"] == 0
    assert r1["sealed_reserve_reads"] == 0
    assert r1["datasets"] == r2["datasets"]

    # Exact Galois cover recovers perfect equivariance & zero fiber TV defect
    ex = r1["datasets"]["synthetic_exact_galois_m16"]["charts"]["global_unit_sphere"]
    assert ex["tied_core_pooled"]["map_equivariance_20"] == 1.0
    assert ex["tied_core_pooled"]["fiber_tv_defect_20"] == 0.0
    assert ex["tied_core_pooled"]["fiber_info_leak_bits_20"] == 0.0
    for t in range(5):
        st = ex["per_step_transitions"][f"v{t}_to_v{t+1}"]
        assert st["map_equivariance_20"] == 1.0
        assert st["deck_audit_21"]["leaf_flip_commute_rate"] == 1.0

    # Wall-broken cover localizes equivariance collapse strictly to v2->v3
    wl = r1["datasets"]["synthetic_wall_broken_m16"]["charts"]["per_visit_tree_vq"]
    assert wl["boundary_comparison"]["within_pass_all4"]["mean_map_equivariance_20"] == 1.0
    assert wl["boundary_comparison"]["within_pass_all4"]["mean_fiber_tv_20"] == 0.0
    assert wl["boundary_comparison"]["cross_pass_v2_to_v3"]["map_equivariance_20"] < 0.35
    assert wl["boundary_comparison"]["cross_pass_v2_to_v3"]["fiber_tv_20"] > 0.99
    assert wl["boundary_comparison"]["cross_pass_v2_to_v3"]["leaf_flip_deck_rate"] == 0.0


def test_receipt_integrity_real_model_invariants_and_path_scrubbing() -> None:
    receipt_path = RESEARCH_DIR / "receipt.json"
    assert receipt_path.is_file()
    raw_text = receipt_path.read_text(encoding="utf-8")
    receipt = json.loads(raw_text)

    assert receipt["experiment"] == "TGR-RAMANUJAN-REAL-02"
    assert receipt["governance"]["gpu_vram_mib"] == 0
    assert receipt["governance"]["paid_compute_usd"] == 0
    assert receipt["governance"]["sealed_reserve_reads"] == 0

    # Verify Lean SHA-256 matches file on disk
    lean_bytes = (RESEARCH_DIR / "SchurKreissEarlyExit.lean").read_bytes()
    assert receipt["lean_formalization"]["file_sha256"] == hashlib.sha256(lean_bytes).hexdigest()
    assert receipt["lean_formalization"]["sorry_count"] == 0
    assert receipt["lean_formalization"]["admit_count"] == 0
    assert receipt["lean_formalization"]["custom_axiom_count"] == 0
    assert receipt["lean_formalization"]["standard_axioms_only"] is True

    # Verify Benchmark 1 3-seed soundness across all 24 trained models
    b1 = receipt["benchmark1_schur_tempered_training"]
    assert len(b1["seeds"]) == 3
    for task_name, td in b1["tasks"].items():
        for arm_name, s in td["arm_summaries"].items():
            assert s["schur_corrected_early_exit"]["total_mismatches"] == 0, f"{task_name}/{arm_name}"
            assert s["schur_corrected_early_exit"]["total_bound_violations_all_steps"] == 0

    # Verify Benchmark 2 real model dev results & Nanbeige v2->v3 wall localization
    b2 = receipt["benchmark2_real_covering_tower_sieve"]
    assert "nanbeige43_3b_dev" in b2["datasets"]
    assert "basil_1b_dev_prefill_last" in b2["datasets"]
    nb_pv = b2["datasets"]["nanbeige43_3b_dev"]["charts"]["per_visit_tree_vq"]["boundary_comparison"]
    assert nb_pv["cross_pass_v2_to_v3"]["map_equivariance_20"] < nb_pv["within_pass_all4"]["mean_map_equivariance_20"]
    assert nb_pv["cross_pass_v2_to_v3"]["eps_metric_s0"] > nb_pv["within_pass_all4"]["mean_eps_metric_s0"]
    assert nb_pv["cross_pass_v2_to_v3"]["leaf_flip_deck_rate"] == 0.0

    basil_pv = b2["datasets"]["basil_1b_dev_prefill_last"]["charts"]["per_visit_tree_vq"]["boundary_comparison"]
    assert basil_pv["loop_interior_v1_to_v4"]["mean_map_equivariance_20"] > basil_pv["prelude_coda_v0v1_v4v5"]["mean_map_equivariance_20"]

    # Scrub audit: zero local Windows drive paths or usernames in any committed deliverable
    path_pat = re.compile(r"[A-Za-z]:\\|Users\\|OneDrive|\\patri\b|/patri\b")
    for p in list(RESEARCH_DIR.glob("*")) + [
        REPO_ROOT / "experiments" / "tgr_schur_tempered_train.py",
        REPO_ROOT / "experiments" / "tgr_real_cover_sieve.py",
    ]:
        if p.is_file() and p.name != Path(__file__).name:
            txt = p.read_text(encoding="utf-8")
            assert not path_pat.search(txt), f"Leaked local path in {p.name}"
