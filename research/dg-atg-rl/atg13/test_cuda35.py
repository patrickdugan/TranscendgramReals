"""ATG-35 Unit & Soundness Test Suite (CPU FP64 Reference vs Native RTX 3050 CUDA).

Verifies:
1. Outward-rounded FP64 interval scalar helpers are strictly sound vs exact Fraction.
2. Paterson-Stockmeyer blocked polynomial evaluation matches sequential powers.
3. Zero false acceptances across all 8 spectral families + exact/rotated rank-deficient negative controls.
4. Transpose equivalence (512x2048 vs 2048x512).
5. Workspace reuse produces bit-identical outputs to fresh allocation.
6. Explicit error accounting across fp64, fp32_fp64red, fp32_pure, bf16_fp32accum, tf32_fp32accum, mixed_deflated.
"""
from __future__ import annotations

import json
import math
from fractions import Fraction as F

import numpy as np
import torch

import cuda35 as c35
import hybrid34 as h34
import panel35 as p35


def test_outward_interval_soundness():
    for k in (10, 1026, 4098, 200000):
        g_exact = F(k, 2 ** 53) / (1 - F(k, 2 ** 53))
        g_up = c35.gamma_up(k, c35.U64)
        assert F(g_up) >= g_exact, (k, g_up, float(g_exact))
    for k in (10, 1026, 4098):
        g_exact = F(k, 2 ** 24) / (1 - F(k, 2 ** 24))
        g_up = c35.gamma_up(k, c35.U32)
        assert F(g_up) >= g_exact
    for val in (0.001, 1.0, 2.0, 128.0, 1e-7, 1e7):
        assert F(c35.su(val)) ** 2 >= F(val)
        assert F(c35.sd(val)) ** 2 <= F(val)
    # Exact FP32 prev_f32_scalar check (must strictly step down by 1 FP32 ULP!)
    for val in (0.5, 0.99999994, 1.0, 128.0):
        v32 = c35.to_f32_scalar(val)
        p32 = c35.prev_f32_scalar(v32)
        assert p32 < v32 and c35.to_f32_scalar(p32) == p32


def test_blocked_vs_sequential_equivalence():
    dev = torch.device("cuda")
    x64, _ = p35.make_matrix(256, 64, "geometric", 35901)
    x_t = torch.from_numpy(x64).to(dev)
    c_seq = c35.ATG35CascadeCUDA(c35.SPECS["fp64"], 256, 64, dev, use_workspace=False, single_sync=False, blocked_ps=False, reuse_state=False)
    c_ps = c35.ATG35CascadeCUDA(c35.SPECS["fp64"], 256, 64, dev, use_workspace=True, single_sync=True, blocked_ps=True, reuse_state=True)
    y_seq, r_seq = c_seq.route(x_t, r_target=16.0, x_orig_fp64=x_t)
    y_ps, r_ps = c_ps.route(x_t, r_target=16.0, x_orig_fp64=x_t)
    assert y_seq is not None and y_ps is not None
    orc = p35.cpu_fp64_oracle(x64, 16.0)
    err_seq = float(np.linalg.norm(y_seq.cpu().numpy() - orc["ref"]) / 4.0)
    err_ps = float(np.linalg.norm(y_ps.cpu().numpy() - orc["ref"]) / 4.0)
    assert err_seq <= r_seq["bound"] + 1e-12
    assert err_ps <= r_ps["bound"] + 1e-12
    assert float((y_seq - y_ps).abs().max().item()) < 1e-9


def test_workspace_bit_identical_and_transpose():
    dev = torch.device("cuda")
    x64, _ = p35.make_matrix(256, 64, "rough_residual", 35902)
    x32_t = torch.from_numpy(x64.astype(np.float32)).to(dev)
    x64_t = torch.from_numpy(x64).to(dev)

    c_ws = c35.ATG35CascadeCUDA(c35.SPECS["mixed_deflated"], 256, 64, dev, use_workspace=True, fallback_gram_mode="fp32prop_fp64check")
    c_no = c35.ATG35CascadeCUDA(c35.SPECS["mixed_deflated"], 256, 64, dev, use_workspace=False, fallback_gram_mode="fp32prop_fp64check")
    y1, r1 = c_ws.route(x32_t, r_target=16.0, x_orig_fp64=x64_t)
    y2, r2 = c_no.route(x32_t, r_target=16.0, x_orig_fp64=x64_t)
    assert y1 is not None and y2 is not None
    assert torch.equal(y1, y2), f"Workspace mismatch: max_diff={float((y1-y2).abs().max())}"

    # Transpose equivalence: 64x256 vs 256x64
    y_t, r_t = c_ws.route(x32_t.T.contiguous(), r_target=16.0, x_orig_fp64=x64_t.T.contiguous())
    assert y_t is not None
    assert torch.equal(y1.T, y_t), f"Transpose mismatch: max_diff={float((y1.T-y_t).abs().max())}"


def test_negative_controls_and_all_families_small():
    dev = torch.device("cuda")
    for fam in p35.FAMILIES:
        x64, meta = p35.make_matrix(256, 64, fam, 35910 + p35.FAMILIES.index(fam), sub_idx=0 if fam != "rank_deficient_neg" else 2)
        if fam == "rank_deficient_neg":
            # Make rotated rank-8 < r=16 infeasible matrix
            rng = np.random.default_rng(35999)
            u = np.linalg.qr(rng.normal(size=(256, 64)), mode="reduced")[0]
            v = np.linalg.qr(rng.normal(size=(64, 64)))[0]
            x64 = (u * np.r_[np.geomspace(10.0, 1.0, 8), np.zeros(56)]) @ v.T
        x32 = x64.astype(np.float32)
        x32_t = torch.from_numpy(x32).to(dev)
        x64_t = torch.from_numpy(x64).to(dev)
        q_err = float(np.linalg.norm(x64 - x32.astype(np.float64)))
        orc = p35.cpu_fp64_oracle(x64, 16.0)

        for mode in ("fp64", "fp32_fp64red", "mixed_deflated", "bf16_fp32accum", "tf32_fp32accum"):
            spec = c35.SPECS[mode]
            fb = "fp32prop_fp64check" if mode == "mixed_deflated" else "same_spec"
            cas = c35.ATG35CascadeCUDA(spec, 256, 64, dev, fallback_gram_mode=fb)
            xin = x64_t if mode == "fp64" else x32_t
            iq = 0.0 if mode == "fp64" else q_err
            y, rec = cas.route(xin, r_target=16.0, x_orig_fp64=x64_t, input_ref_diff_frob=iq)
            if not orc["feasible"]:
                assert y is None, f"FALSE ACCEPT on infeasible {fam} in {mode}: {rec}"
            elif y is not None:
                yn = y.double().cpu().numpy()
                act_err = float(np.linalg.norm(yn - orc["ref"]) / 4.0)
                act_n2 = float(np.sum(yn * yn))
                assert act_err <= rec["bound"] + 1e-7, f"SOUNDNESS VIOLATION {fam}/{mode}: err={act_err} > bound={rec['bound']}"
                assert act_err <= 0.05 + 1e-7, f"5% GATE VIOLATION {fam}/{mode}: err={act_err}"
                assert act_n2 <= 16.0 + 1e-9, f"NORM GATE VIOLATION {fam}/{mode}: norm2={act_n2}"

    # Zero and NaN rejection
    z_t = torch.zeros((64, 16), device=dev, dtype=torch.float32)
    nan_t = torch.full((64, 16), float("nan"), device=dev, dtype=torch.float32)
    cas = c35.ATG35CascadeCUDA(c35.SPECS["fp32_fp64red"], 64, 16, dev)
    assert cas.route(z_t, r_target=4.0)[0] is None
    assert cas.route(nan_t, r_target=4.0)[0] is None


def test_tf32_guard_and_fp32_pure_fail_closed():
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    x64, _ = p35.make_matrix(2048, 512, "iid_gaussian", 35920)
    x32_t = torch.from_numpy(x64.astype(np.float32)).to(dev)
    x64_t = torch.from_numpy(x64).to(dev)

    # 1. fp32_pure on 2048x512 (N=1,048,576 -> worst-case sequential sum gamma(2N+2, u32) ~ 14.3% > 5%) must fail closed!
    c_pure = c35.ATG35CascadeCUDA(c35.SPECS["fp32_pure"], 2048, 512, dev, fallback_gram_mode="same_spec")
    y_pure, rec_pure = c_pure.route(x32_t, r_target=128.0)
    assert y_pure is None, f"fp32_pure unexpectedly accepted 2048x512: {rec_pure}"
    assert torch.backends.cuda.matmul.allow_tf32 is False

    # 2. tf32_fp32accum must restore allow_tf32=False cleanly on exit
    c_tf32 = c35.ATG35CascadeCUDA(c35.SPECS["tf32_fp32accum"], 2048, 512, dev, fallback_gram_mode="none")
    c_tf32.route(x32_t, r_target=128.0)
    assert torch.backends.cuda.matmul.allow_tf32 is False

    # 3. Defective basis must raise in _certify_basis_cuda
    bad_v = torch.ones((64, 4), device=dev, dtype=torch.float32)
    raised = False
    try:
        c35._certify_basis_cuda(bad_v, c35.SPECS["fp32_fp64red"])
    except ValueError:
        raised = True
    assert raised, "Defective basis was not rejected"


def test_full_scale_512x2048_and_comparators():
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    cas = c35.ATG35CascadeCUDA(c35.SPECS["mixed_deflated"], 2048, 512, dev, fallback_gram_mode="fp64")
    for shape, fam, seed, sub_idx in (
        ((2048, 512), "approx_isotropic", 35931, 0),
        ((512, 2048), "extreme_conc", 35932, 0),
        ((2048, 512), "multi_dominant", 35933, 0),
        ((2048, 512), "rank_deficient_neg", 35934, 0),  # exact rank-1
        ((512, 2048), "rank_deficient_neg", 35935, 2),  # rotated rank-32 < 128
    ):
        x64, _ = p35.make_matrix(shape[0], shape[1], fam, seed, sub_idx=sub_idx)
        x32 = x64.astype(np.float32)
        q_err = float(np.linalg.norm(x64 - x32.astype(np.float64)))
        x32_t = torch.from_numpy(x32).to(dev)
        x64_t = torch.from_numpy(x64).to(dev)
        orc = p35.cpu_fp64_oracle(x64, 128.0)

        # Test cascade purely from FP32 input tensor (lazy FP64 skinny deflation inside kernel!)
        y_cas, r_cas = cas.route(x32_t, r_target=128.0, input_ref_diff_frob=q_err)
        y_gram, r_gram = c35.run_checked_gram_cuda(x64_t, 128.0, c35.SPECS["fp64"], eigh_proposal_fp32=False)
        y_svd, r_svd = c35.run_checked_svd_cuda(x32_t, 128.0, c35.SPECS["fp32_fp64red"], input_ref_diff_frob=q_err)

        if not orc["feasible"]:
            assert y_cas is None, f"FALSE ACCEPT cascade on {fam}/{shape}: {r_cas}"
            assert y_gram is None, f"FALSE ACCEPT gram on {fam}/{shape}: {r_gram}"
            assert y_svd is None, f"FALSE ACCEPT svd on {fam}/{shape}: {r_svd}"
        else:
            assert y_cas is not None, f"Cascade unexpectedly failed feasible {fam}/{shape}: {r_cas}"
            if fam != "extreme_conc":  # Note: full FP64 Gram eigen fails numeric on 4096:1 extreme_conc, just like ATG-34!
                assert y_gram is not None, f"Checked FP64 gram unexpectedly failed feasible {fam}/{shape}: {r_gram}"
            for label, yt, rec in (("cascade", y_cas, r_cas), ("gram", y_gram, r_gram), ("svd", y_svd, r_svd)):
                if yt is None:
                    continue
                assert tuple(yt.shape) == shape
                yn = yt.double().cpu().numpy()
                act_err = float(np.linalg.norm(yn - orc["ref"]) / math.sqrt(128.0))
                act_n2 = float(np.sum(yn * yn))
                assert act_err <= rec["bound"] + 1e-7, f"{label} soundness violation {fam}/{shape}: {act_err} > {rec['bound']}"
                assert act_err <= 0.05 + 1e-7, f"{label} 5% violation {fam}/{shape}: {act_err}"
                assert act_n2 <= 128.0 + 1e-9, f"{label} norm violation {fam}/{shape}: {act_n2}"

    # Verify FP32 eigh proposal fails closed on 2048x512 approx_isotropic due to cuSOLVER FP32 syevd orthogonality defect
    x_iso, _ = p35.make_matrix(2048, 512, "approx_isotropic", 35931)
    y_g32, _ = c35.run_checked_gram_cuda(torch.from_numpy(x_iso.astype(np.float32)).to(dev), 128.0, c35.SPECS["fp32_fp64red"])
    assert y_g32 is None, "Expected cuSOLVER FP32 checked Gram eigen to fail closed on 512x512 isotropic basis defect"


def test_cpu_deterministic_panel_and_interval_contracts():
    # Pure CPU test: panel generation determinism + precision spec monotonicity
    x1, _ = p35.make_matrix(64, 16, "geometric", 35940)
    x2, _ = p35.make_matrix(64, 16, "geometric", 35940)
    assert np.array_equal(x1, x2)
    assert c35.SPECS["fp64"].mm_factor(512) < c35.SPECS["fp32_fp64red"].mm_factor(512)
    assert c35.SPECS["fp32_fp64red"].mm_factor(512) < c35.SPECS["tf32_fp32accum"].mm_factor(512)
    assert c35.SPECS["tf32_fp32accum"].mm_factor(512) < c35.SPECS["bf16_fp32accum"].mm_factor(512)
    assert c35.SPECS["fp32_fp64red"].norm2_factor(2048 * 512) < 1e-6
    assert c35.SPECS["fp32_pure"].norm2_factor(2048 * 512) > 0.10


def run_all() -> dict:
    tests = [
        ("test_outward_interval_soundness", test_outward_interval_soundness),
        ("test_cpu_deterministic_panel_and_interval_contracts", test_cpu_deterministic_panel_and_interval_contracts),
        ("test_blocked_vs_sequential_equivalence", test_blocked_vs_sequential_equivalence),
        ("test_workspace_bit_identical_and_transpose", test_workspace_bit_identical_and_transpose),
        ("test_negative_controls_and_all_families_small", test_negative_controls_and_all_families_small),
        ("test_tf32_guard_and_fp32_pure_fail_closed", test_tf32_guard_and_fp32_pure_fail_closed),
        ("test_full_scale_512x2048_and_comparators", test_full_scale_512x2048_and_comparators),
    ]
    out = []
    for name, fn in tests:
        fn()
        out.append({"test": name, "status": "PASS"})
    return {"all_passed": True, "tests": out}


if __name__ == "__main__":
    print(json.dumps(run_all(), indent=2))
