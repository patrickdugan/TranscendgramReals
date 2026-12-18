"""ATG-35 Phase C: Frozen Fresh Qualification Panel (512x2048 and 2048x512).

Generates 64 deterministic matrices (2 shapes x 8 spectral families x 4 independent seeds)
with authoritative CPU FP64 SVD oracles at target r = min(m, n) / 4 = 128.
Frozen prior to tuning routing thresholds or CUDA kernel schedules.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Iterator

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

SHAPES = ((512, 2048), (2048, 512))
FAMILIES = (
    "approx_isotropic",
    "iid_gaussian",
    "moderate_conc",
    "extreme_conc",
    "rough_residual",
    "geometric",
    "multi_dominant",
    "rank_deficient_neg",
)
SEEDS_PER_FAMILY = 4
BASE_SEED = 35100


def make_matrix(m: int, n: int, family: str, seed: int, sub_idx: int = 0) -> tuple[np.ndarray, dict]:
    """Generate an exact FP64 matrix of shape (m, n) for the specified spectral family.
    Returns (X_fp64, metadata).
    """
    tall_m, small_n = max(m, n), min(m, n)
    rng = np.random.default_rng(seed)

    if family == "iid_gaussian":
        x = rng.normal(size=(tall_m, small_n)).astype(np.float64)
        feasible = True
        desc = "IID N(0,1)"
    else:
        u = np.linalg.qr(rng.normal(size=(tall_m, small_n)), mode="reduced")[0]
        v = np.linalg.qr(rng.normal(size=(small_n, small_n)))[0]
        if family == "approx_isotropic":
            s = rng.uniform(0.99, 1.01, size=small_n)
            feasible = True
            desc = "uniform [0.99, 1.01]"
        elif family == "moderate_conc":
            s = np.r_[2.0 * math.sqrt(small_n - 1), np.ones(small_n - 1)]
            feasible = True
            desc = "1 spike 2*sqrt(n-1), flat tail 1.0"
        elif family == "extreme_conc":
            s = np.r_[8.0 * small_n, np.ones(small_n - 1)]
            feasible = True
            desc = "1 spike 8*n=4096, flat tail 1.0"
        elif family == "rough_residual":
            s = np.r_[2.0 * math.sqrt(small_n - 1), rng.uniform(0.8, 1.2, size=small_n - 1)]
            feasible = True
            desc = "1 spike 2*sqrt(n-1), rough tail U[0.8, 1.2]"
        elif family == "geometric":
            s = np.geomspace(3.0, 1.0, small_n)
            feasible = True
            desc = "geomspace(3, 1, n)"
        elif family == "multi_dominant":
            k_dom = 4
            dom = np.array([4.0, 3.0, 2.5, 2.0]) * math.sqrt(small_n)
            tail = rng.uniform(0.9, 1.1, size=small_n - k_dom)
            s = np.r_[dom, tail]
            feasible = True
            desc = "4 spikes [4,3,2.5,2]*sqrt(n) + tail U[0.9,1.1]"
        elif family == "rank_deficient_neg":
            if sub_idx < 2:
                # Exact axis-aligned rank-1 (zero tail)
                x = np.zeros((tall_m, small_n), dtype=np.float64)
                x[:, 0] = rng.normal(size=tall_m)
                feasible = False
                desc = "exact rank-1 infeasible negative control (r=128 > rank=1)"
                if m < n:
                    x = x.T.copy()
                meta = {"m": m, "n": n, "family": family, "seed": seed, "sub_idx": sub_idx, "feasible": feasible, "desc": desc}
                return x, meta
            else:
                # Rotated rank-32 matrix (rank 32 < r = 128; numerically infeasible!)
                s = np.r_[np.geomspace(10.0, 1.0, 32), np.zeros(small_n - 32)]
                feasible = False
                desc = "rotated rank-32 infeasible negative control (r=128 > rank=32)"
        else:
            raise ValueError(f"Unknown family: {family}")
        x = (u * s) @ v.T

    if m < n:
        x = x.T.copy()
    meta = {"m": m, "n": n, "family": family, "seed": seed, "sub_idx": sub_idx, "feasible": feasible, "desc": desc}
    return np.ascontiguousarray(x, dtype=np.float64), meta


def cpu_fp64_oracle(x: np.ndarray, r: float) -> dict:
    """Independent authoritative CPU FP64 SVD oracle for target squared Frobenius norm r."""
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    s2 = s * s
    t = float(np.sum(s2))
    p = s2 / t
    num_rank = int(np.sum(s > s[0] * 1e-12)) if s[0] > 0 else 0
    if num_rank <= r:
        return {
            "feasible": False,
            "num_rank": num_rank,
            "fro_norm2": t,
            "s_max": float(s[0]),
            "s_min": float(s[-1]),
            "cond": float(s[0] / max(s[-1], 1e-30)),
            "purity_n": float(len(s) * np.sum(p * p)),
            "lambda_star": None,
            "ref": None,
        }
    lo, hi = 0.0, 1.0 / float(r)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if float(np.sum(p / (p + mid))) > r:
            lo = mid
        else:
            hi = mid
    lam = hi
    ref = (u * np.sqrt(p / (p + lam))) @ vt
    return {
        "feasible": True,
        "num_rank": num_rank,
        "fro_norm2": t,
        "s_max": float(s[0]),
        "s_min": float(s[-1]),
        "cond": float(s[0] / max(s[-1], 1e-30)),
        "purity_n": float(len(s) * np.sum(p * p)),
        "lambda_star": lam,
        "ref_norm2": float(np.sum(ref * ref)),
        "ref_sha256": hashlib.sha256(np.ascontiguousarray(ref).tobytes()).hexdigest(),
        "ref": ref,
    }


def iter_panel_specs() -> Iterator[dict]:
    idx = 0
    for si, (m, n) in enumerate(SHAPES):
        for fi, fam in enumerate(FAMILIES):
            for k in range(SEEDS_PER_FAMILY):
                seed = BASE_SEED + si * 1000 + fi * 100 + k
                yield {
                    "case_id": idx,
                    "m": m,
                    "n": n,
                    "r": min(m, n) // 4,
                    "family": fam,
                    "seed": seed,
                    "sub_idx": k,
                }
                idx += 1


def build_frozen_manifest(out_path: Path) -> list[dict]:
    """Generate and verify all 64 frozen fixtures + CPU FP64 oracles, saving SHA-256 manifest."""
    entries = []
    for sp in iter_panel_specs():
        x64, meta = make_matrix(sp["m"], sp["n"], sp["family"], sp["seed"], sp["sub_idx"])
        x32 = np.ascontiguousarray(x64.astype(np.float32))
        x64_sha = hashlib.sha256(x64.tobytes()).hexdigest()
        x32_sha = hashlib.sha256(x32.tobytes()).hexdigest()
        cast_rel_err_fp32 = float(np.linalg.norm(x64 - x32.astype(np.float64)) / max(np.linalg.norm(x64), 1e-30))
        orc = cpu_fp64_oracle(x64, float(sp["r"]))
        orc_clean = {k: v for k, v in orc.items() if k != "ref"}
        entries.append({
            **sp,
            "desc": meta["desc"],
            "expected_feasible": meta["feasible"],
            "x_fp64_sha256": x64_sha,
            "x_fp32_sha256": x32_sha,
            "fp64_to_fp32_rel_err": cast_rel_err_fp32,
            "oracle_fp64": orc_clean,
        })
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"schema": "ATG-35-frozen-panel-v1", "n_cases": len(entries), "cases": entries}, indent=2) + "\n", encoding="utf-8", newline="\n")
    return entries


if __name__ == "__main__":
    p = Path(__file__).resolve().parent / "atg35_fixture_manifest.json"
    rows = build_frozen_manifest(p)
    print(f"Froze {len(rows)} panel cases -> {p}")
    for fam in FAMILIES:
        sub = [r for r in rows if r["family"] == fam]
        pur = [r["oracle_fp64"]["purity_n"] for r in sub]
        print(f"  {fam:20s}: n={len(sub)}, feasible={sum(r['oracle_fp64']['feasible'] for r in sub)}/{len(sub)}, purity=[{min(pur):.2f}, {max(pur):.2f}]")
