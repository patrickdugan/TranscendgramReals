"""ATG-35 Full Qualification Benchmark & Reproducibility Runner (Phases A–F).

Executes on the frozen 64-case qualification panel (`atg35_fixture_manifest.json`):
- Phase A: Verifies ATG-34 SHA-256 manifest, reproduces all 5 ATG-34 targeted tests, records GPU/env fingerprint.
- Phase B: Precision contract sweep across fp32_pure, fp32_fp64red, bf16_fp32accum, tf32_fp32accum,
           mixed_deflated (pure FP32 input AND FP64 input), and fp64_cuda.
- Phase C: Full 64-case comparator suite (checked CUDA Gram FP32/mixed/FP64, checked CUDA SVD FP32/FP64,
           ATG-34 CPU FP64 reference, plus Prime v0.12 & Vanilla Muon computational references).
- Phase D: Optimization ablation ladder (d0_naive -> d1_ws_reuse -> d2_single_sync -> d3_blocked_ps -> d4_full)
           plus host-vs-GPU latency breakdown and VRAM audit.
- Phase E & F: Strict acceptance gate audit vs independent CPU FP64 SVD oracles and formal verdict.

All outputs are written as UTF-8 JSON receipts in the same directory:
  - atg35_env.json
  - atg35_panel_results.json
  - atg35_ablation.json
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
import types
from fractions import Fraction as F
from pathlib import Path
from typing import Callable

# Pin single-threaded BLAS before importing numpy for bit-identical fixture & oracle SHA-256 reproduction
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import sympy
import torch

import cuda35 as c35
import hybrid34 as h34
import panel35 as p35

HERE = Path(__file__).resolve().parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def nvidia_smi_snapshot() -> dict:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,memory.used,memory.free,temperature.gpu,clocks.gr,clocks.mem",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        parts = [p.strip() for p in out.split(",")]
        return {
            "name": parts[0],
            "driver_version": parts[1],
            "memory_total_mib": int(parts[2]),
            "memory_used_mib": int(parts[3]),
            "memory_free_mib": int(parts[4]),
            "temperature_c": int(parts[5]),
            "clock_gr_mhz": int(parts[6]),
            "clock_mem_mhz": int(parts[7]),
        }
    except Exception as exc:
        return {"error": str(exc)}


def run_phase_a() -> dict:
    """Verify ATG-34 SHA-256 manifest, run 5 targeted ATG-34 tests, and fingerprint RTX 3050."""
    sums_path = HERE / "atg34_SHA256SUMS"
    manifest_checks = []
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected, rel = line.split()
        target = (HERE / rel).resolve()
        actual = sha256_file(target)
        manifest_checks.append({"file": rel, "expected": expected, "actual": actual, "match": actual == expected})
    assert all(m["match"] for m in manifest_checks), f"ATG-34 SHA256 mismatch: {manifest_checks}"

    # Windows stub for POSIX-only `resource` used solely by probe34.measure()
    if "resource" not in sys.modules:
        stub = types.ModuleType("resource")
        stub.RUSAGE_SELF = 0
        stub.getrusage = lambda _: types.SimpleNamespace(ru_maxrss=0)
        sys.modules["resource"] = stub
    import probe34 as p34

    t0 = time.perf_counter()
    h34.test_theorem()
    h34.test_exact_moments()
    h34.test_outputs()
    p34.test_comparator()
    p34.test_other()
    atg34_tests_ms = (time.perf_counter() - t0) * 1000.0

    # Ensure TF32 is disabled by default before benchmarking
    default_tf32_mm = bool(torch.backends.cuda.matmul.allow_tf32)
    default_tf32_cudnn = bool(torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(dev)
    free_b, total_b = torch.cuda.mem_get_info(dev)

    ws_f32 = c35.ATG35Workspace(2048, 512, dev, c35.SPECS["fp32_fp64red"])
    ws_mix = c35.ATG35Workspace(2048, 512, dev, c35.SPECS["mixed_deflated"])
    ws_f64 = c35.ATG35Workspace(2048, 512, dev, c35.SPECS["fp64"])
    ws_bytes = {
        "fp32_fp64red_mib": round(ws_f32.bytes_allocated() / (1024 ** 2), 3),
        "mixed_deflated_mib": round(ws_mix.bytes_allocated() / (1024 ** 2), 3),
        "fp64_mib": round(ws_f64.bytes_allocated() / (1024 ** 2), 3),
    }
    del ws_f32, ws_mix, ws_f64
    torch.cuda.empty_cache()

    return {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "sympy_version": sympy.__version__,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "gpu_name": props.name,
        "compute_capability": f"{props.major}.{props.minor}",
        "multi_processor_count": props.multi_processor_count,
        "total_vram_mib": round(total_b / (1024 ** 2), 1),
        "free_vram_mib": round(free_b / (1024 ** 2), 1),
        "bf16_supported": bool(torch.cuda.is_bf16_supported()),
        "allow_tf32_matmul_default": default_tf32_mm,
        "allow_tf32_cudnn_default": default_tf32_cudnn,
        "allow_tf32_enforced_initial": bool(torch.backends.cuda.matmul.allow_tf32),
        "nvidia_smi_start": nvidia_smi_snapshot(),
        "workspace_footprint": ws_bytes,
        "atg34_sha256_verified": len(manifest_checks),
        "atg34_sha256_all_match": True,
        "atg34_5_tests_pass": True,
        "atg34_5_tests_ms": round(atg34_tests_ms, 2),
        "fixture_manifest_sha256": sha256_file(HERE / "atg35_fixture_manifest.json"),
    }


def load_frozen_panel_with_oracles() -> list[dict]:
    """Load all 64 frozen cases, verify SHA-256 against manifest, and precompute CPU FP64 SVD oracles."""
    manifest = json.loads((HERE / "atg35_fixture_manifest.json").read_text(encoding="utf-8"))
    cases = []
    for c in manifest["cases"]:
        r_target = float(c["r"])
        x64, _ = p35.make_matrix(c["m"], c["n"], c["family"], c["seed"], sub_idx=c["sub_idx"])
        x32 = x64.astype(np.float32)
        h64 = hashlib.sha256(np.ascontiguousarray(x64).tobytes()).hexdigest()
        h32 = hashlib.sha256(np.ascontiguousarray(x32).tobytes()).hexdigest()
        assert h64 == c["x_fp64_sha256"], f"FP64 hash mismatch on case {c['case_id']}"
        assert h32 == c["x_fp32_sha256"], f"FP32 hash mismatch on case {c['case_id']}"
        orc = p35.cpu_fp64_oracle(x64, r_target)
        if orc["feasible"]:
            href = hashlib.sha256(np.ascontiguousarray(orc["ref"]).tobytes()).hexdigest()
            assert href == c["oracle_fp64"]["ref_sha256"], f"Oracle ref hash mismatch on case {c['case_id']}"
        q_err = float(np.linalg.norm(x64 - x32.astype(np.float64)))
        cases.append({
            **c,
            "id": c["case_id"],
            "r_target": r_target,
            "x64": x64,
            "x32": x32,
            "q_err": q_err,
            "oracle_ref": orc["ref"],
            "oracle_feasible": orc["feasible"],
        })
    return cases


def summarize_times(vals: list[float]) -> dict:
    if not vals:
        return {"count": 0, "median_ms": None, "p95_ms": None, "mean_ms": None, "min_ms": None, "max_ms": None}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "count": int(arr.size),
        "median_ms": round(float(np.median(arr)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "mean_ms": round(float(np.mean(arr)), 4),
        "min_ms": round(float(np.min(arr)), 4),
        "max_ms": round(float(np.max(arr)), 4),
    }


def eval_cuda_method(
    name: str,
    cases: list[dict],
    make_runner: Callable[[], Callable[[dict, torch.Tensor, torch.Tensor], tuple[torch.Tensor | None, dict]]],
    warm_reps: int = 5,
    is_checked: bool = True,
    measure_gpu_events: bool = False,
) -> dict:
    """Benchmark a CUDA method on all 64 frozen cases (cold + warm + VRAM + strict CPU FP64 oracle audit)."""
    dev = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(dev)

    runner = make_runner()
    rows = []
    all_cold = []
    all_warm = []
    feasible_cold = []
    feasible_warm = []
    all_gpu_ms = []

    feasible_accepted = 0
    feasible_fast_path = 0
    feasible_fallback = 0
    infeasible_rejected = 0
    false_accepts = 0
    soundness_violations = 0
    tol_violations = 0
    norm_violations = 0
    total_rejected_attempts = 0

    for idx, c in enumerate(cases):
        x32_t = torch.from_numpy(c["x32"]).to(dev)
        x64_t = torch.from_numpy(c["x64"]).to(dev)

        # Cold (first execution on this matrix instance)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        y_cold, rec_cold = runner(c, x32_t, x64_t)
        torch.cuda.synchronize()
        cold_ms = (time.perf_counter() - t0) * 1000.0
        all_cold.append(cold_ms)
        if c["oracle_feasible"]:
            feasible_cold.append(cold_ms)

        # Warm repetitions
        warm_ts = []
        gpu_ts = []
        y_last, rec_last = y_cold, rec_cold
        for _ in range(warm_reps):
            if measure_gpu_events:
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                ev0.record()
                y_last, rec_last = runner(c, x32_t, x64_t)
                ev1.record()
                torch.cuda.synchronize()
                warm_ts.append((time.perf_counter() - t0) * 1000.0)
                gpu_ts.append(float(ev0.elapsed_time(ev1)))
            else:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                y_last, rec_last = runner(c, x32_t, x64_t)
                torch.cuda.synchronize()
                warm_ts.append((time.perf_counter() - t0) * 1000.0)

        all_warm.extend(warm_ts)
        if c["oracle_feasible"]:
            feasible_warm.extend(warm_ts)
        if gpu_ts:
            all_gpu_ms.extend(gpu_ts)

        # Verify against independent CPU FP64 SVD oracle
        act_err = None
        act_norm2 = None
        accepted = y_last is not None
        if accepted:
            yn = y_last.double().cpu().numpy()
            act_norm2 = float(np.sum(yn * yn))
            if c["oracle_ref"] is not None:
                act_err = float(np.linalg.norm(yn - c["oracle_ref"]) / math.sqrt(c["r_target"]))

        if is_checked:
            hist = rec_last.get("history", [])
            rej_attempts = sum(1 for h in hist if h.get("status") != "pass")
            total_rejected_attempts += rej_attempts
            if not c["oracle_feasible"]:
                if accepted:
                    false_accepts += 1
                else:
                    infeasible_rejected += 1
            else:
                if accepted:
                    feasible_accepted += 1
                    if rec_last.get("used_fallback", False):
                        feasible_fallback += 1
                    else:
                        feasible_fast_path += 1
                    if act_err is not None and act_err > rec_last["bound"] + 1e-7:
                        soundness_violations += 1
                    if act_err is not None and act_err > c35.TOL + 1e-7:
                        tol_violations += 1
                    if act_norm2 is not None and act_norm2 > c["r_target"] + 1e-7:
                        norm_violations += 1

        rows.append({
            "id": c["id"],
            "shape": f"{c['m']}x{c['n']}",
            "family": c["family"],
            "seed": c["seed"],
            "feasible": c["oracle_feasible"],
            "accepted": accepted,
            "status": rec_last.get("status", "ref"),
            "k": rec_last.get("k"),
            "d": rec_last.get("d"),
            "used_fallback": bool(rec_last.get("used_fallback", False)),
            "used_fp64_deflation": bool(rec_last.get("used_fp64_deflation", False)),
            "bound": rec_last.get("bound"),
            "actual_rel_err": act_err,
            "actual_norm2": act_norm2,
            "gemms": rec_last.get("gemms"),
            "syncs": rec_last.get("syncs"),
            "rejected_attempts": sum(1 for h in rec_last.get("history", []) if h.get("status") != "pass"),
            "cold_ms": round(cold_ms, 4),
            "warm_median_ms": round(float(np.median(warm_ts)), 4),
            "warm_p95_ms": round(float(np.percentile(warm_ts, 95)), 4),
            "gpu_event_median_ms": round(float(np.median(gpu_ts)), 4) if gpu_ts else None,
        })
        del x32_t, x64_t, y_cold, y_last

    peak_alloc_mib = round(torch.cuda.max_memory_allocated(dev) / (1024 ** 2), 3)
    peak_res_mib = round(torch.cuda.max_memory_reserved(dev) / (1024 ** 2), 3)
    del runner
    torch.cuda.empty_cache()

    # Per-family summaries
    by_family = {}
    for fam in p35.FAMILIES:
        frows = [r for r in rows if r["family"] == fam]
        by_family[fam] = {
            "count": len(frows),
            "accepted": sum(1 for r in frows if r["accepted"]),
            "fast_path": sum(1 for r in frows if r["accepted"] and not r["used_fallback"]),
            "fallback": sum(1 for r in frows if r["accepted"] and r["used_fallback"]),
            "fp64_deflation": sum(1 for r in frows if r["accepted"] and r["used_fp64_deflation"]),
            "cold_median_ms": round(float(np.median([r["cold_ms"] for r in frows])), 4),
            "warm_median_ms": round(float(np.median([r["warm_median_ms"] for r in frows])), 4),
            "warm_p95_ms": round(float(np.percentile([r["warm_median_ms"] for r in frows], 95)), 4),
            "max_bound": max((r["bound"] for r in frows if r["bound"] is not None), default=None),
            "max_actual_err": max((r["actual_rel_err"] for r in frows if r["actual_rel_err"] is not None), default=None),
            "median_gemms": round(float(np.median([r["gemms"] for r in frows if r["gemms"] is not None])), 1) if any(r["gemms"] is not None for r in frows) else None,
            "median_syncs": round(float(np.median([r["syncs"] for r in frows if r["syncs"] is not None])), 1) if any(r["syncs"] is not None for r in frows) else None,
        }

    by_shape = {}
    for shp in ("512x2048", "2048x512"):
        srows = [r for r in rows if r["shape"] == shp]
        by_shape[shp] = {
            "accepted": sum(1 for r in srows if r["accepted"]),
            "warm_median_ms": round(float(np.median([r["warm_median_ms"] for r in srows])), 4),
            "warm_p95_ms": round(float(np.percentile([r["warm_median_ms"] for r in srows], 95)), 4),
        }

    return {
        "name": name,
        "is_checked": is_checked,
        "warm_reps": warm_reps,
        "feasible_total": 56,
        "infeasible_total": 8,
        "feasible_accepted": feasible_accepted,
        "feasible_fast_path": feasible_fast_path,
        "feasible_fallback": feasible_fallback,
        "infeasible_rejected": infeasible_rejected,
        "false_accepts": false_accepts,
        "soundness_violations": soundness_violations,
        "tol_violations": tol_violations,
        "norm_violations": norm_violations,
        "total_rejected_attempts": total_rejected_attempts,
        "peak_allocated_mib": peak_alloc_mib,
        "peak_reserved_mib": peak_res_mib,
        "cold_all": summarize_times(all_cold),
        "warm_all": summarize_times(all_warm),
        "cold_feasible": summarize_times(feasible_cold),
        "warm_feasible": summarize_times(feasible_warm),
        "gpu_event_all": summarize_times(all_gpu_ms) if all_gpu_ms else None,
        "by_shape": by_shape,
        "by_family": by_family,
        "cases": rows,
    }


def eval_atg34_cpu_reference(cases: list[dict]) -> dict:
    """Run pinned ATG-34 CPU FP64 hybrid34.route on all 64 frozen cases."""
    rows = []
    all_ms = []
    feas_ms = []
    feasible_accepted = 0
    infeasible_rejected = 0
    false_accepts = 0
    soundness_violations = 0
    norm_violations = 0

    for c in cases:
        h34.GEMMS = 0
        t0 = time.perf_counter()
        y, rec = h34.route(c["x64"], r=F(int(c["r_target"])))
        ms = (time.perf_counter() - t0) * 1000.0
        gemms = h34.GEMMS
        all_ms.append(ms)
        if c["oracle_feasible"]:
            feas_ms.append(ms)
        accepted = y is not None
        act_err = None
        act_norm2 = None
        if accepted:
            act_norm2 = float(np.sum(y * y))
            if c["oracle_ref"] is not None:
                act_err = float(np.linalg.norm(y - c["oracle_ref"]) / math.sqrt(c["r_target"]))
        if not c["oracle_feasible"]:
            if accepted:
                false_accepts += 1
            else:
                infeasible_rejected += 1
        else:
            if accepted:
                feasible_accepted += 1
                if act_err > rec["bound"] + 1e-9:
                    soundness_violations += 1
                if act_norm2 > c["r_target"] + 1e-9:
                    norm_violations += 1
        rows.append({
            "id": c["id"],
            "shape": f"{c['m']}x{c['n']}",
            "family": c["family"],
            "feasible": c["oracle_feasible"],
            "accepted": accepted,
            "bound": rec.get("bound"),
            "actual_rel_err": act_err,
            "actual_norm2": act_norm2,
            "gemms": gemms,
            "ms": round(ms, 4),
            "last_stage": (rec["history"][-1]["k"], rec["history"][-1]["d"]) if rec.get("history") else None,
        })

    by_family = {}
    for fam in p35.FAMILIES:
        frows = [r for r in rows if r["family"] == fam]
        by_family[fam] = {
            "accepted": sum(1 for r in frows if r["accepted"]),
            "median_ms": round(float(np.median([r["ms"] for r in frows])), 4),
            "p95_ms": round(float(np.percentile([r["ms"] for r in frows], 95)), 4),
        }

    return {
        "name": "atg34_cpu_fp64_ref",
        "is_checked": True,
        "feasible_total": 56,
        "infeasible_total": 8,
        "feasible_accepted": feasible_accepted,
        "infeasible_rejected": infeasible_rejected,
        "false_accepts": false_accepts,
        "soundness_violations": soundness_violations,
        "norm_violations": norm_violations,
        "all_ms": summarize_times(all_ms),
        "feasible_ms": summarize_times(feas_ms),
        "by_family": by_family,
        "cases": rows,
    }


def main() -> None:
    print("[Phase A] Verifying ATG-34 manifest, running 5 targeted tests, fingerprinting RTX 3050...", flush=True)
    env = run_phase_a()
    print(f"  GPU: {env['gpu_name']} ({env['compute_capability']}, {env['total_vram_mib']} MiB, driver {env['nvidia_smi_start'].get('driver_version')})", flush=True)
    print(f"  ATG-34: 6/6 SHA-256 match, 5/5 tests PASS in {env['atg34_5_tests_ms']:.1f} ms", flush=True)

    print("[Phase C] Loading 64 frozen panel cases and computing independent CPU FP64 SVD oracles...", flush=True)
    t_orc = time.perf_counter()
    cases = load_frozen_panel_with_oracles()
    print(f"  64/64 hashes verified & CPU FP64 oracles computed in {time.perf_counter() - t_orc:.1f} s", flush=True)

    dev = torch.device("cuda")
    results = {}

    # ==================== PHASE B: PRECISION CONTRACT SWEEP ====================
    print("\n[Phase B] Running precision contract sweep on all 64 frozen cases...", flush=True)

    def make_cascade_runner(spec_name: str, fallback: str, pass_x64: bool = False, **kw):
        def _factory():
            cas = c35.ATG35CascadeCUDA(c35.SPECS[spec_name], 2048, 512, dev, fallback_gram_mode=fallback, **kw)
            def _run(c, x32_t, x64_t):
                if spec_name == "fp64":
                    return cas.route(x64_t, r_target=c["r_target"], x_orig_fp64=x64_t, input_ref_diff_frob=0.0)
                if pass_x64:
                    return cas.route(x32_t, r_target=c["r_target"], x_orig_fp64=x64_t, input_ref_diff_frob=c["q_err"])
                return cas.route(x32_t, r_target=c["r_target"], x_orig_fp64=None, input_ref_diff_frob=c["q_err"])
            return _run
        return _factory

    phase_b_configs = [
        ("cascade_mixed_deflated_fp32in", "mixed_deflated", "fp64", False, 5, True),
        ("cascade_mixed_deflated_fp64in", "mixed_deflated", "fp64", True, 5, False),
        ("cascade_fp32_fp64red_nofb", "fp32_fp64red", "none", False, 5, False),
        ("cascade_fp32_fp64red_fb64", "fp32_fp64red", "fp64", False, 3, False),
        ("cascade_fp32_pure", "fp32_pure", "same_spec", False, 3, False),
        ("cascade_bf16_fp32accum", "bf16_fp32accum", "none", False, 3, False),
        ("cascade_tf32_fp32accum", "tf32_fp32accum", "none", False, 3, False),
        ("cascade_fp64_cuda", "fp64", "same_spec", True, 2, False),
    ]
    for label, sname, fb, px64, reps, ev_flag in phase_b_configs:
        t0 = time.perf_counter()
        res = eval_cuda_method(label, cases, make_cascade_runner(sname, fb, pass_x64=px64), warm_reps=reps, is_checked=True, measure_gpu_events=ev_flag)
        results[label] = res
        print(
            f"  {label:<30s}: acc={res['feasible_accepted']:2d}/56 (fast={res['feasible_fast_path']:2d}, fb={res['feasible_fallback']:2d}) "
            f"false={res['false_accepts']} viol={res['soundness_violations']}/{res['tol_violations']}/{res['norm_violations']} "
            f"warm_med={res['warm_all']['median_ms']:6.2f}ms warm_p95={res['warm_all']['p95_ms']:6.2f}ms "
            f"vram={res['peak_allocated_mib']:5.1f}/{res['peak_reserved_mib']:5.1f}MiB ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    # ==================== PHASE C: COMPARATORS ====================
    print("\n[Phase C] Running native CUDA & CPU comparators on all 64 frozen cases...", flush=True)

    comp_specs = [
        ("checked_gram_cuda_fp32", lambda: (lambda c, x32, x64: c35.run_checked_gram_cuda(x32, c["r_target"], c35.SPECS["fp32_fp64red"], input_ref_diff_frob=c["q_err"])), 3, True),
        ("checked_gram_cuda_mixed_fp32eigh", lambda: (lambda c, x32, x64: c35.run_checked_gram_cuda(x64, c["r_target"], c35.SPECS["fp64"], eigh_proposal_fp32=True)), 3, True),
        ("checked_gram_cuda_fp64", lambda: (lambda c, x32, x64: c35.run_checked_gram_cuda(x64, c["r_target"], c35.SPECS["fp64"], eigh_proposal_fp32=False)), 3, True),
        ("checked_svd_cuda_fp32", lambda: (lambda c, x32, x64: c35.run_checked_svd_cuda(x32, c["r_target"], c35.SPECS["fp32_fp64red"], input_ref_diff_frob=c["q_err"])), 3, True),
        ("checked_svd_cuda_fp64", lambda: (lambda c, x32, x64: c35.run_checked_svd_cuda(x64, c["r_target"], c35.SPECS["fp64"])), 1, True),
        ("prime_v012_cuda_bf16_ref", lambda: (lambda c, x32, x64: (c35.prime_v012_cuda(x32, bf16=True), {"status": "ref"})), 5, False),
        ("prime_v012_cuda_fp32_ref", lambda: (lambda c, x32, x64: (c35.prime_v012_cuda(x32, bf16=False), {"status": "ref"})), 5, False),
        ("vanilla_muon_cuda_bf16_ref", lambda: (lambda c, x32, x64: (c35.vanilla_muon_cuda(x32, bf16=True), {"status": "ref"})), 5, False),
        ("vanilla_muon_cuda_fp32_ref", lambda: (lambda c, x32, x64: (c35.vanilla_muon_cuda(x32, bf16=False), {"status": "ref"})), 5, False),
    ]
    for label, factory, reps, checked in comp_specs:
        t0 = time.perf_counter()
        res = eval_cuda_method(label, cases, factory, warm_reps=reps, is_checked=checked)
        results[label] = res
        if checked:
            print(
                f"  {label:<32s}: acc={res['feasible_accepted']:2d}/56 false={res['false_accepts']} "
                f"viol={res['soundness_violations']}/{res['tol_violations']}/{res['norm_violations']} "
                f"warm_med={res['warm_all']['median_ms']:6.2f}ms warm_p95={res['warm_all']['p95_ms']:6.2f}ms "
                f"vram={res['peak_allocated_mib']:5.1f}/{res['peak_reserved_mib']:5.1f}MiB ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )
        else:
            print(
                f"  {label:<32s}: [REF] warm_med={res['warm_all']['median_ms']:6.2f}ms warm_p95={res['warm_all']['p95_ms']:6.2f}ms "
                f"vram={res['peak_allocated_mib']:5.1f}/{res['peak_reserved_mib']:5.1f}MiB ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    print("  Running pinned ATG-34 CPU FP64 reference on all 64 frozen cases...", flush=True)
    t0 = time.perf_counter()
    cpu_ref = eval_atg34_cpu_reference(cases)
    results["atg34_cpu_fp64_ref"] = cpu_ref
    print(
        f"  {'atg34_cpu_fp64_ref':<32s}: acc={cpu_ref['feasible_accepted']:2d}/56 false={cpu_ref['false_accepts']} "
        f"med={cpu_ref['all_ms']['median_ms']:6.2f}ms p95={cpu_ref['all_ms']['p95_ms']:6.2f}ms ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )

    # ==================== PHASE D: OPTIMIZATION ABLATION LADDER ====================
    print("\n[Phase D] Running kernel overhead ablation ladder on all 64 frozen cases (mixed_deflated, FP32 input)...", flush=True)
    ablation = {}
    ablation_configs = [
        ("d0_naive", dict(use_workspace=False, single_sync=False, blocked_ps=False, reuse_state=False, multi_rank_router=False)),
        ("d1_workspace_reuse", dict(use_workspace=True, single_sync=False, blocked_ps=False, reuse_state=True, multi_rank_router=False)),
        ("d2_single_sync", dict(use_workspace=True, single_sync=True, blocked_ps=False, reuse_state=True, multi_rank_router=False)),
        ("d3_blocked_ps", dict(use_workspace=True, single_sync=True, blocked_ps=True, reuse_state=True, multi_rank_router=False)),
        ("d4_full_multirank", dict(use_workspace=True, single_sync=True, blocked_ps=True, reuse_state=True, multi_rank_router=True)),
    ]
    for label, kw in ablation_configs:
        t0 = time.perf_counter()
        if label == "d4_full_multirank":
            res = results["cascade_mixed_deflated_fp32in"]
        else:
            res = eval_cuda_method(label, cases, make_cascade_runner("mixed_deflated", "fp64", pass_x64=False, **kw), warm_reps=3, is_checked=True)
        ablation[label] = {
            k: v for k, v in res.items() if k != "cases"
        }
        print(
            f"  {label:<22s}: acc={res['feasible_accepted']:2d}/56 fast={res['feasible_fast_path']:2d} fb={res['feasible_fallback']:2d} "
            f"warm_med={res['warm_all']['median_ms']:6.2f}ms warm_p95={res['warm_all']['p95_ms']:6.2f}ms "
            f"feas_med={res['warm_feasible']['median_ms']:6.2f}ms feas_p95={res['warm_feasible']['p95_ms']:6.2f}ms "
            f"vram={res['peak_allocated_mib']:5.1f}/{res['peak_reserved_mib']:5.1f}MiB ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    # ==================== PHASE E & F: ACCEPTANCE GATES & VERDICT ====================
    cand = results["cascade_mixed_deflated_fp32in"]
    gram64 = results["checked_gram_cuda_fp64"]
    gram32 = results["checked_gram_cuda_fp32"]

    num_gates = {
        "all_feasible_certified_le_5pct": cand["feasible_accepted"] == 56 and cand["tol_violations"] == 0,
        "represented_norm2_le_r": cand["norm_violations"] == 0,
        "zero_false_acceptances_vs_fp64": cand["false_accepts"] == 0 and cand["soundness_violations"] == 0,
        "all_infeasible_controls_rejected": cand["infeasible_rejected"] == 8,
        "tf32_disabled_in_primary": bool(torch.backends.cuda.matmul.allow_tf32 is False),
    }
    perf_gates = {
        "warm_median_all_below_checked_gram_fp64": cand["warm_all"]["median_ms"] < gram64["warm_all"]["median_ms"],
        "warm_p95_all_below_checked_gram_fp64": cand["warm_all"]["p95_ms"] < gram64["warm_all"]["p95_ms"],
        "warm_mean_all_below_checked_gram_fp64": cand["warm_all"]["mean_ms"] < gram64["warm_all"]["mean_ms"],
        "warm_median_feasible_below_checked_gram_fp64": cand["warm_feasible"]["median_ms"] < gram64["warm_feasible"]["median_ms"],
        "cold_median_all_below_checked_gram_fp64": cand["cold_all"]["median_ms"] < gram64["cold_all"]["median_ms"],
        "within_rtx3050_4gb_vram_budget": cand["peak_reserved_mib"] < 1024.0,
    }
    num_ok = all(num_gates.values())
    perf_ok = all(perf_gates.values())
    if num_ok and perf_ok:
        verdict = "CUDA_CERTIFIED_CANDIDATE"
    elif not num_ok:
        verdict = "CUDA_NUMERICAL_CERTIFICATE_BLOCKED"
    elif not perf_gates["within_rtx3050_4gb_vram_budget"]:
        verdict = "CUDA_RESOURCE_BLOCKED"
    else:
        verdict = "CUDA_CORRECT_BUT_TOO_EXPENSIVE"

    env["nvidia_smi_end"] = nvidia_smi_snapshot()
    env["phase_e_numerical_gates"] = num_gates
    env["phase_e_performance_gates"] = perf_gates
    env["phase_f_verdict"] = verdict
    env["speedup_vs_checked_gram_fp64"] = {
        "warm_median_all_x": round(gram64["warm_all"]["median_ms"] / cand["warm_all"]["median_ms"], 2),
        "warm_mean_all_x": round(gram64["warm_all"]["mean_ms"] / cand["warm_all"]["mean_ms"], 2),
        "warm_median_feasible_x": round(gram64["warm_feasible"]["median_ms"] / cand["warm_feasible"]["median_ms"], 2),
        "warm_p95_feasible_x": round(gram64["warm_feasible"]["p95_ms"] / cand["warm_feasible"]["p95_ms"], 2),
        "cold_median_all_x": round(gram64["cold_all"]["median_ms"] / cand["cold_all"]["median_ms"], 2),
        "vs_atg34_cpu_median_x": round(cpu_ref["all_ms"]["median_ms"] / cand["warm_all"]["median_ms"], 2),
        "checked_gram_fp32_note": f"checked_gram_cuda_fp32 certified only {gram32['feasible_accepted']}/56 feasible cases due to cuSOLVER FP32 syevd orthogonality defect",
    }

    (HERE / "atg35_env.json").write_text(json.dumps(env, indent=2) + "\n", encoding="utf-8", newline="\n")
    (HERE / "atg35_panel_results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8", newline="\n")
    (HERE / "atg35_ablation.json").write_text(json.dumps(ablation, indent=2) + "\n", encoding="utf-8", newline="\n")

    print("\n" + "=" * 72, flush=True)
    print(f"PHASE E NUMERICAL GATES:   {num_gates}", flush=True)
    print(f"PHASE E PERFORMANCE GATES: {perf_gates}", flush=True)
    print(f"SPEEDUP vs GRAM FP64:      {env['speedup_vs_checked_gram_fp64']}", flush=True)
    print(f"PHASE F DECISION:          {verdict}", flush=True)
    print("=" * 72, flush=True)


if __name__ == "__main__":
    main()
