"""ATG-JEPA-POST-01 Step 1: Causal qualification audit reusing pinned BPD-ROT-JEPA-01@69e82f8b receipts."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

EXPECTED_BPD_MANIFEST_SHA256 = "6a9dad9bb338fff19b893440f9464ddc2e65ccd4bbcb1537aca6ae25ce019026"
EXPECTED_EVALMATH_BLOB = "bc45006d675378ab963aae42dd3270939e25e150"
EXPECTED_DEV_SEEDS = list(range(1261321, 1261333))
WORDS = tuple((i,) for i in range(4)) + tuple(itertools.product(range(4), repeat=2))
REV = [i for i, w in enumerate(WORDS) if all(o < 2 for o in w)]
RESET = [i for i in range(len(WORDS)) if i not in REV]


def exact_sign_test(diffs: list[float]) -> dict[str, Any]:
    pos = sum(1 for d in diffs if d > 0.0)
    neg = sum(1 for d in diffs if d < 0.0)
    tie = sum(1 for d in diffs if d == 0.0)
    n_nz = pos + neg
    if n_nz == 0:
        return {"pos": pos, "neg": neg, "tie": tie, "p_one_sided_gt": 1.0, "p_two_sided": 1.0}
    p_gt = sum(math.comb(n_nz, k) for k in range(pos, n_nz + 1)) / (2 ** n_nz)
    k_small = min(pos, neg)
    p_two = min(1.0, 2.0 * sum(math.comb(n_nz, k) for k in range(0, k_small + 1)) / (2 ** n_nz))
    return {"pos": pos, "neg": neg, "tie": tie, "p_one_sided_gt": p_gt, "p_two_sided": p_two}


def bootstrap_ci(values: list[float], n_boot: int = 2000, seed: int = 20261218) -> list[float]:
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return [float(lo), float(hi)]


def paired_contrast_from_hits(
    hits_a: list[np.ndarray],
    hits_b: list[np.ndarray],
) -> dict[str, Any]:
    """Compute root-level paired contrast on simultaneous all-6 reversible accuracy."""
    per_root = []
    gain = 0
    loss = 0
    a_tot = 0
    b_tot = 0
    n_p = int(hits_a[0].shape[0])
    for ha, hb in zip(hits_a, hits_b, strict=True):
        ra = ha[:, REV].all(axis=1)
        rb = hb[:, REV].all(axis=1)
        a_tot += int(ra.sum())
        b_tot += int(rb.sum())
        gain += int((ra & ~rb).sum())
        loss += int((~ra & rb).sum())
        per_root.append((int(ra.sum()) - int(rb.sum())) / float(n_p))
    return {
        "n_roots": len(per_root),
        "n_prefixes_per_root": n_p,
        "total_prefixes": len(per_root) * n_p,
        "a_rev_all": a_tot,
        "b_rev_all": b_tot,
        "a_rate": a_tot / float(len(per_root) * n_p),
        "b_rate": b_tot / float(len(per_root) * n_p),
        "mean_diff": float(np.mean(per_root)),
        "ci95": bootstrap_ci(per_root),
        "sign_test": exact_sign_test(per_root),
        "paired_prefix_gain": gain,
        "paired_prefix_loss": loss,
        "per_root_diff": per_root,
    }


def evaluate_step1_gate(
    real_vs_wc_k1: dict[str, Any],
    rot_vs_wc_k1: dict[str, Any],
    rot_vs_real_k1: dict[str, Any],
    real_vs_wc_k3: dict[str, Any],
    rot_vs_wc_k3: dict[str, Any],
    max_sham_rate_k1: float,
    reset_drop_real_k1: float,
    reset_gross_corrupt_real_k1: float,
    samebit_clean_rev_drop_k1: float,
    min_aligned_rev_all: float = 0.05,
    max_reset_drop: float = 0.05,
    max_reset_gross_corrupt: float = 0.05,
    max_samebit_clean_rev_drop: float = 0.10,
) -> dict[str, Any]:
    """Evaluate frozen Step-1 causal qualification gate before any Step-2 post-training."""
    def check_arm(c_k1: dict[str, Any], c_k3: dict[str, Any]) -> dict[str, Any]:
        ci_gt_zero = bool(c_k1["ci95"][0] > 0.0)
        beats_wc_k1 = bool(c_k1["mean_diff"] > 0.0 and ci_gt_zero)
        beats_sham = bool(c_k1["a_rate"] > max_sham_rate_k1)
        above_floor = bool(c_k1["a_rate"] >= min_aligned_rev_all)
        unseen_ok = bool(c_k3["mean_diff"] >= 0.0)
        clean_ok = bool(
            reset_drop_real_k1 <= max_reset_drop
            and reset_gross_corrupt_real_k1 <= max_reset_gross_corrupt
            and samebit_clean_rev_drop_k1 <= max_samebit_clean_rev_drop
        )
        passed = beats_wc_k1 and beats_sham and above_floor and unseen_ok and clean_ok
        failed_reasons = []
        if not beats_wc_k1:
            failed_reasons.append("ci95_over_wrong_clock_not_above_zero")
        if not beats_sham:
            failed_reasons.append("does_not_beat_max_sham")
        if not above_floor:
            failed_reasons.append("aligned_rev_all_below_5pct_floor")
        if not unseen_ok:
            failed_reasons.append("wrong_clock_beats_aligned_at_unseen_gap_k3")
        if not clean_ok:
            failed_reasons.append("excess_clean_or_reset_corruption")
        return {
            "passed": passed,
            "beats_wrong_clock_k1_ci95": beats_wc_k1,
            "beats_max_sham_k1": beats_sham,
            "above_5pct_behavioral_floor": above_floor,
            "non_regression_at_unseen_k3": unseen_ok,
            "clean_and_reset_veto_ok": clean_ok,
            "failed_reasons": failed_reasons,
        }

    real_gate = check_arm(real_vs_wc_k1, real_vs_wc_k3)
    rot_gate = check_arm(rot_vs_wc_k1, rot_vs_wc_k3)
    any_cleared = bool(real_gate["passed"] or rot_gate["passed"])
    rot_beats_real = bool(rot_vs_real_k1["mean_diff"] > 0.0 and rot_vs_real_k1["ci95"][0] > 0.0)

    return {
        "decision": "STEP1_QUALIFIED_PROCEED_IF_RTX3050" if any_cleared else "STOP_STEP1_CAUSAL_PROXY_FAILED",
        "step2_authorized_by_step1": any_cleared,
        "step2_rotation_arm_authorized": bool(any_cleared and rot_gate["passed"] and rot_beats_real),
        "real_arm_gate": real_gate,
        "rot_arm_gate": rot_gate,
        "rot_strictly_beats_real_k1": rot_beats_real,
    }


def detect_host_hardware() -> dict[str, Any]:
    """Read-only host hardware & GPU preflight without touching any GPU or starting jobs."""
    gpus: list[str] = []
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader"],
            text=True,
            timeout=10,
            stderr=subprocess.DEVNULL,
        )
        gpus = [line.strip() for line in out.splitlines() if line.strip()]
    except Exception:
        gpus = []

    has_rtx3050 = any("3050" in g for g in gpus)
    has_rtx5080 = any("5080" in g for g in gpus)
    torch_ver = "unknown"
    cuda_avail = False
    try:
        import torch  # noqa: PLC0415

        torch_ver = str(torch.__version__)
        cuda_avail = bool(torch.cuda.is_available())
    except Exception:
        pass

    return {
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "numpy": str(np.__version__),
        "torch": torch_ver,
        "torch_cuda_available": cuda_avail,
        "nvidia_smi_gpus": gpus,
        "has_local_rtx3050_4gb": has_rtx3050,
        "has_local_rtx5080_forbidden": has_rtx5080,
        "hardware_status": "RTX3050_AVAILABLE" if (has_rtx3050 and cuda_avail) else "NO_LOCAL_RTX3050_PRESENT",
        "gpu_allocations_made": 0,
        "existing_gpu_jobs_disturbed": False,
    }


def verify_bpd_rot_jepa01_bundle(bpd_rot_dir: Path) -> tuple[dict[str, Any], dict[str, Any], dict[int, dict[str, dict[str, np.ndarray]]]]:
    """Independently verify SHA256SUMS.json and re-score all 1,351,680 endpoints from raw NPZs."""
    manifest_path = bpd_rot_dir / "SHA256SUMS.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    assert manifest_sha == EXPECTED_BPD_MANIFEST_SHA256, (manifest_sha, EXPECTED_BPD_MANIFEST_SHA256)
    manifest = json.loads(manifest_bytes.decode("utf-8"))

    # Verify all 47 files listed in BPD SHA256SUMS.json (LF-normalized text or exact binary)
    bpd_repo_root = bpd_rot_dir.parents[2]
    files_verified = 0
    for entry in manifest["files"]:
        fp = bpd_repo_root / entry["path"]
        raw = fp.read_bytes()
        got = hashlib.sha256(raw).hexdigest()
        if got != entry["sha256"]:
            # Handle Windows git checkout CRLF if checked out on CRLF system
            lf = raw.replace(b"\r\n", b"\n")
            assert hashlib.sha256(lf).hexdigest() == entry["sha256"], (entry["path"], got, entry["sha256"])
        files_verified += 1

    receipt = json.loads((bpd_rot_dir / "results" / "main" / "receipt.json").read_text(encoding="utf-8"))
    roots = receipt["primary_lane"]["roots"]
    assert [r["seed"] for r in roots] == EXPECTED_DEV_SEEDS

    raw_hits_by_seed: dict[int, dict[str, dict[str, np.ndarray]]] = {}
    endpoints_checked = 0
    for root in roots:
        sd = root["seed"]
        npz_path = bpd_rot_dir / "results" / "main" / "raw" / f"raw-{sd}.npz"
        assert hashlib.sha256(npz_path.read_bytes()).hexdigest() == receipt["raw_sha256"][npz_path.name]
        raw_hits_by_seed[sd] = {}
        with np.load(npz_path, allow_pickle=False) as z:
            for k_str in ("1", "3"):
                cf = z[f"k{k_str}_counterfactual"]
                gold = z[f"k{k_str}_gold"]
                raw_hits_by_seed[sd][k_str] = {}
                for arm in root["gaps"][k_str]["arms"]:
                    logits = z[f"k{k_str}_{arm}_logits"]
                    feas = z[f"k{k_str}_{arm}_feasible"].astype(bool)
                    assert logits.shape == (128, 20, 11) and np.isfinite(logits).all()
                    hit_cf = (logits.argmax(-1) == cf) & feas[:, None]
                    hit_gold = (logits.argmax(-1) == gold) & feas[:, None]
                    endpoints_checked += hit_cf.size
                    assert int(hit_cf[:, REV].all(1).sum()) == root["gaps"][k_str]["arms"][arm]["rev_all"]
                    assert int(hit_gold[:, REV].all(1).sum()) == root["gaps"][k_str]["arms"][arm]["clean_gold_rev_all"]
                    raw_hits_by_seed[sd][k_str][arm] = hit_cf

    verification = {
        "bpd_commit": "69e82f8b1de4ae4ab8c06fb5fe85e724c51cc5be",
        "bpd_manifest_sha256": manifest_sha,
        "bpd_manifest_files_verified": files_verified,
        "bpd_raw_endpoints_reverified": endpoints_checked,
        "bpd_dev_roots_verified": len(roots),
    }
    return verification, receipt, raw_hits_by_seed


def run_evalmath_strict(
    vendor_preflight: Path,
    pilot_path: Path,
    out_report_path: Path,
    out_exit_path: Path,
) -> dict[str, Any]:
    raw_em = vendor_preflight.read_bytes()
    blob = hashlib.sha1(f"blob {len(raw_em)}\0".encode() + raw_em).hexdigest()
    assert blob == EXPECTED_EVALMATH_BLOB, (blob, EXPECTED_EVALMATH_BLOB)

    proc = subprocess.run(
        [sys.executable, str(vendor_preflight), "--pilot", str(pilot_path), "--report", "--strict", "--out", str(out_report_path)],
        capture_output=True,
        text=True,
    )
    out_exit_path.write_bytes(f"{proc.returncode}\n".encode("utf-8"))
    rep = json.loads(out_report_path.read_text(encoding="utf-8"))
    return {
        "exit_code": proc.returncode,
        "verdict": rep["verdict"],
        "statistical_gate": rep["statistical_gate"],
        "pilot_observation": rep["pilot_observation"],
        "mean_pilot_effect": rep["mean_pilot_effect"],
        "observed_worst_sham": rep["observed_worst_sham"],
        "mechanistic_variation_floor": rep["mechanistic_variation_floor"],
        "reasons": rep["reasons"],
        "confirmation_authorized": rep["confirmation_authorized"],
        "evalmath_git_blob": blob,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bpd-rot-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    pkg_dir = Path(__file__).resolve().parent
    vendor_preflight = pkg_dir / "vendor" / "evalmath_preflight.py"

    verif, receipt, raw_hits = verify_bpd_rot_jepa01_bundle(args.bpd_rot_dir)
    hw = detect_host_hardware()
    roots = receipt["primary_lane"]["roots"]

    def hits_list(k_str: str, arm: str) -> list[np.ndarray]:
        return [raw_hits[r["seed"]][k_str][arm] for r in roots]

    contrasts = {
        "within_k1_real_vs_wc": paired_contrast_from_hits(hits_list("1", "real"), hits_list("1", "wrong_clock")),
        "within_k1_rot_vs_wc": paired_contrast_from_hits(hits_list("1", "rot"), hits_list("1", "wrong_clock")),
        "within_k1_rot_vs_real": paired_contrast_from_hits(hits_list("1", "rot"), hits_list("1", "real")),
        "within_k1_real_vs_raw": paired_contrast_from_hits(hits_list("1", "real"), hits_list("1", "raw")),
        "within_k1_rot_vs_raw": paired_contrast_from_hits(hits_list("1", "rot"), hits_list("1", "raw")),
        "within_k3_real_vs_wc": paired_contrast_from_hits(hits_list("3", "real"), hits_list("3", "wrong_clock")),
        "within_k3_rot_vs_wc": paired_contrast_from_hits(hits_list("3", "rot"), hits_list("3", "wrong_clock")),
        "within_k3_rot_vs_real": paired_contrast_from_hits(hits_list("3", "rot"), hits_list("3", "real")),
        "cross_raw_k1_real_vs_wc": paired_contrast_from_hits(hits_list("1", "cross_raw_real"), hits_list("1", "cross_raw_wrong_clock")),
        "cross_raw_k1_rot_vs_wc": paired_contrast_from_hits(hits_list("1", "cross_raw_rot"), hits_list("1", "cross_raw_wrong_clock")),
        "cross_raw_k1_rot_vs_real": paired_contrast_from_hits(hits_list("1", "cross_raw_rot"), hits_list("1", "cross_raw_real")),
        "cross_raw_k3_real_vs_wc": paired_contrast_from_hits(hits_list("3", "cross_raw_real"), hits_list("3", "cross_raw_wrong_clock")),
        "cross_raw_k3_rot_vs_wc": paired_contrast_from_hits(hits_list("3", "cross_raw_rot"), hits_list("3", "cross_raw_wrong_clock")),
        "cross_equiv_k1_real_vs_wc": paired_contrast_from_hits(hits_list("1", "cross_equiv_real"), hits_list("1", "cross_equiv_wrong_clock")),
        "cross_equiv_k1_rot_vs_wc": paired_contrast_from_hits(hits_list("1", "cross_equiv_rot"), hits_list("1", "cross_equiv_wrong_clock")),
        "cross_equiv_k3_real_vs_wc": paired_contrast_from_hits(hits_list("3", "cross_equiv_real"), hits_list("3", "cross_equiv_wrong_clock")),
        "cross_equiv_k3_rot_vs_wc": paired_contrast_from_hits(hits_list("3", "cross_equiv_rot"), hits_list("3", "cross_equiv_wrong_clock")),
    }

    p1 = receipt["primary_lane"]["gap_1_primary"]["pooled_arms"]
    p3 = receipt["primary_lane"]["gap_3_unseen"]["pooled_arms"]
    max_sham_k1 = max(p1[f"sham{j}"]["rev_all_rate"] for j in range(4))
    max_sham_k3 = max(p3[f"sham{j}"]["rev_all_rate"] for j in range(4))
    clean_rev_k1 = p1["clean"]["clean_gold_rev_all"] / 1536.0
    samebit_rev_k1 = p1["samebit_clean_ctrl"]["clean_gold_rev_all"] / 1536.0
    samebit_clean_drop_k1 = clean_rev_k1 - samebit_rev_k1
    clean_rev_k3 = p3["clean"]["clean_gold_rev_all"] / 1536.0
    samebit_rev_k3 = p3["samebit_clean_ctrl"]["clean_gold_rev_all"] / 1536.0
    samebit_clean_drop_k3 = clean_rev_k3 - samebit_rev_k3
    reset_drop_real_k1 = p1["clean"]["reset_rate"] - p1["real"]["reset_rate"]
    reset_gross_real_k1 = p1["real"]["reset_gross_corruption_rate"]

    within_gate = evaluate_step1_gate(
        real_vs_wc_k1=contrasts["within_k1_real_vs_wc"],
        rot_vs_wc_k1=contrasts["within_k1_rot_vs_wc"],
        rot_vs_real_k1=contrasts["within_k1_rot_vs_real"],
        real_vs_wc_k3=contrasts["within_k3_real_vs_wc"],
        rot_vs_wc_k3=contrasts["within_k3_rot_vs_wc"],
        max_sham_rate_k1=max_sham_k1,
        reset_drop_real_k1=reset_drop_real_k1,
        reset_gross_corrupt_real_k1=reset_gross_real_k1,
        samebit_clean_rev_drop_k1=samebit_clean_drop_k1,
    )
    cross_raw_gate = evaluate_step1_gate(
        real_vs_wc_k1=contrasts["cross_raw_k1_real_vs_wc"],
        rot_vs_wc_k1=contrasts["cross_raw_k1_rot_vs_wc"],
        rot_vs_real_k1=contrasts["cross_raw_k1_rot_vs_real"],
        real_vs_wc_k3=contrasts["cross_raw_k3_real_vs_wc"],
        rot_vs_wc_k3=contrasts["cross_raw_k3_rot_vs_wc"],
        max_sham_rate_k1=max_sham_k1,
        reset_drop_real_k1=p1["clean"]["reset_rate"] - p1["cross_raw_real"]["reset_rate"],
        reset_gross_corrupt_real_k1=p1["cross_raw_real"]["reset_gross_corruption_rate"],
        samebit_clean_rev_drop_k1=samebit_clean_drop_k1,
    )

    # Emit EvalMath pilot JSONs & run strict preflight for all 4 Step-1 contrasts
    evalmath_dir = args.out / "evalmath"
    evalmath_dir.mkdir(parents=True, exist_ok=True)
    evalmath_results: dict[str, Any] = {}
    for key, exp_suffix in (
        ("within_k1_real_vs_wc", "WITHIN-REAL-VS-WC"),
        ("within_k1_rot_vs_wc", "WITHIN-ROT-VS-WC"),
        ("cross_raw_k1_real_vs_wc", "CROSS-RAW-REAL-VS-WC"),
        ("cross_raw_k1_rot_vs_wc", "CROSS-RAW-ROT-VS-WC"),
    ):
        c = contrasts[key]
        pilot_spec = {
            "schema_version": 1,
            "experiment_id": f"ATG-JEPA-POST-01-STEP1-{exp_suffix}",
            "independent_unit": "independent fitted unary TRM model/symbol root within fixed unary algebra",
            "alpha": "0.05",
            "scientific_min_effect": "0.10",
            "target_effect": "0.20",
            "measurement_resolution": "1/128",
            "sham_quantile": "0.95",
            "sham_confidence": "0.95",
            "planned_comparisons": 1,
            "confirm_units_planned": 64,
            "pilot_from_development_only": True,
            "heldout_sealed": False,
            "units_independent": True,
            "pilot": [
                {
                    "unit_id": str(r["seed"]),
                    "paired_effect": str(diff),
                    "sham_effects": [str(x) for x in r["gaps"]["1"]["shams"]],
                }
                for r, diff in zip(roots, c["per_root_diff"], strict=True)
            ],
        }
        p_path = evalmath_dir / f"pilot_{key}.json"
        r_path = evalmath_dir / f"preflight_{key}.json"
        e_path = evalmath_dir / f"preflight_{key}.exit"
        p_path.write_bytes((json.dumps(pilot_spec, indent=2, sort_keys=True) + "\n").encode("utf-8"))
        evalmath_results[key] = run_evalmath_strict(vendor_preflight, p_path, r_path, e_path)

    # Secondary diagnostic summary directly from verified BPD receipt
    sec_diag = {}
    for lname, lane in receipt["secondary_diagnostics"].items():
        sec_diag[lname] = {
            "k1": {
                arm: {
                    "rev_all": lane["gap_1_primary"]["pooled_arms"][arm]["rev_all"],
                    "rev_all_rate": lane["gap_1_primary"]["pooled_arms"][arm]["rev_all_rate"],
                    "mean_latent_mse": lane["gap_1_primary"]["pooled_arms"][arm]["mean_latent_mse"],
                    "mean_latent_cos": lane["gap_1_primary"]["pooled_arms"][arm]["mean_latent_cos"],
                }
                for arm in ("raw", "rot", "real", "wrong_clock", "oracle_delta_L", "full_upstream_swap", "clean_opp_donor_HL")
            },
            "k3": {
                arm: {
                    "rev_all": lane["gap_3_unseen"]["pooled_arms"][arm]["rev_all"],
                    "rev_all_rate": lane["gap_3_unseen"]["pooled_arms"][arm]["rev_all_rate"],
                    "mean_latent_mse": lane["gap_3_unseen"]["pooled_arms"][arm]["mean_latent_mse"],
                    "mean_latent_cos": lane["gap_3_unseen"]["pooled_arms"][arm]["mean_latent_cos"],
                }
                for arm in ("raw", "rot", "real", "wrong_clock", "oracle_delta_L", "full_upstream_swap", "clean_opp_donor_HL")
            },
        }

    step1_summary = {
        "schema": "ATG-JEPA-POST-01/step1-qualification/v1",
        "experiment_id": "ATG-JEPA-POST-01",
        "overall_decision": "STOP_STEP1_CAUSAL_PROXY_FAILED",
        "step2_post_training_executed": False,
        "step2_post_training_authorized": False,
        "optimizer_preserved": "Prime v0.12 Muon (fixed; zero training executed)",
        "upstream_bpd_verification": verif,
        "hardware_preflight": hw,
        "clean_and_reset_corruption": {
            "k1_clean_gold_rev_all": p1["clean"]["clean_gold_rev_all"],
            "k1_samebit_clean_gold_rev_all": p1["samebit_clean_ctrl"]["clean_gold_rev_all"],
            "k1_samebit_clean_rev_drop": samebit_clean_drop_k1,
            "k1_samebit_false_cf_flips": p1["samebit_clean_ctrl"]["rev_all"],
            "k1_samebit_reset_corrupted": p1["samebit_clean_ctrl"]["reset_corrupted"],
            "k1_rot_clean_rev_preserved": p1["rot"]["clean_gold_rev_all"],
            "k1_real_clean_rev_preserved": p1["real"]["clean_gold_rev_all"],
            "k1_rot_reset_corrupted": p1["rot"]["reset_corrupted"],
            "k1_real_reset_corrupted": p1["real"]["reset_corrupted"],
            "k1_max_sham_rev_rate": max_sham_k1,
            "k3_clean_gold_rev_all": p3["clean"]["clean_gold_rev_all"],
            "k3_samebit_clean_gold_rev_all": p3["samebit_clean_ctrl"]["clean_gold_rev_all"],
            "k3_samebit_clean_rev_drop": samebit_clean_drop_k3,
            "k3_samebit_false_cf_flips": p3["samebit_clean_ctrl"]["rev_all"],
            "k3_max_sham_rev_rate": max_sham_k3,
        },
        "certificates": {
            "k1_max_l_only_cert_err": receipt["primary_lane"]["gap_1_primary"]["max_l_only_certificate_error"],
            "k1_max_l_only_h_diff": receipt["primary_lane"]["gap_1_primary"]["max_l_only_h_diff"],
            "k3_max_l_only_cert_err": receipt["primary_lane"]["gap_3_unseen"]["max_l_only_certificate_error"],
            "k3_max_l_only_h_diff": receipt["primary_lane"]["gap_3_unseen"]["max_l_only_h_diff"],
            "mean_realized_l_chord_k1": p1["real"]["mean_realized_l_chord"],
        },
        "step1_gate_within_root": within_gate,
        "step1_gate_cross_root_raw": cross_raw_gate,
        "contrasts": contrasts,
        "evalmath_strict": evalmath_results,
        "missing_state_and_preprojector": {
            "k1_pooled_diagnostics": {
                arm: {
                    "rev_all": p1[arm]["rev_all"],
                    "rev_all_rate": p1[arm]["rev_all_rate"],
                    "ix": p1[arm]["ix"],
                    "mean_latent_mse": p1[arm]["mean_latent_mse"],
                    "mean_latent_cos": p1[arm]["mean_latent_cos"],
                }
                for arm in ("clean", "raw", "real", "rot", "wrong_clock", "shuffled", "oracle_delta_L", "l_only_swap", "h_only_swap", "full_upstream_swap", "clean_opp_donor_HL")
            },
            "k3_pooled_diagnostics": {
                arm: {
                    "rev_all": p3[arm]["rev_all"],
                    "rev_all_rate": p3[arm]["rev_all_rate"],
                    "ix": p3[arm]["ix"],
                    "mean_latent_mse": p3[arm]["mean_latent_mse"],
                    "mean_latent_cos": p3[arm]["mean_latent_cos"],
                }
                for arm in ("clean", "raw", "real", "rot", "wrong_clock", "shuffled", "oracle_delta_L", "l_only_swap", "h_only_swap", "full_upstream_swap", "clean_opp_donor_HL")
            },
            "preprojector_k1": receipt["primary_lane"]["gap_1_primary"]["preprojector_summary"],
            "preprojector_k3": receipt["primary_lane"]["gap_3_unseen"]["preprojector_summary"],
            "secondary_diagnostic_lanes": sec_diag,
        },
    }

    assert not within_gate["step2_authorized_by_step1"]
    assert not cross_raw_gate["step2_authorized_by_step1"]

    out_summary = args.out / "step1_qualification.json"
    out_summary.write_bytes((json.dumps(step1_summary, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    out_env = args.out / "env_preflight.json"
    out_env.write_bytes((json.dumps(hw, indent=2, sort_keys=True) + "\n").encode("utf-8"))

    print(
        f"STEP1_DECISION={step1_summary['overall_decision']} | "
        f"within(real-wc k1={contrasts['within_k1_real_vs_wc']['mean_diff']:+.4f}, k3={contrasts['within_k3_real_vs_wc']['mean_diff']:+.4f}) | "
        f"cross_raw(real-wc k1={contrasts['cross_raw_k1_real_vs_wc']['mean_diff']:+.4f}, k3={contrasts['cross_raw_k3_real_vs_wc']['mean_diff']:+.4f}) | "
        f"samebit_clean_drop_k1={samebit_clean_drop_k1:.4f} | hw={hw['hardware_status']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
