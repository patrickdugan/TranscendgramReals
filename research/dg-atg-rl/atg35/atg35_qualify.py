"""ATG-35 setup only. No optimizer, CUDA allocation or network calls."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path
import subprocess

import numpy as np

HERE = Path(__file__).resolve().parent


def canonical_q(a):
    q, r = np.linalg.qr(a, mode="reduced")
    return q * np.where(np.diag(r) < 0, -1.0, 1.0)


def fixture(shape, family, seed):
    m, n = max(shape), min(shape)
    rng = np.random.Generator(np.random.PCG64(seed))
    if family == "rank_deficient":
        x = np.zeros((m, n))
        k = min(n, max(1, n // 8))
        x[np.arange(k), np.arange(k)] = rng.uniform(0.5, 1.5, k)
        x = x[rng.permutation(m)][:, rng.permutation(n)]
    elif family == "iid":
        x = rng.standard_normal((m, n))
    else:
        u = canonical_q(rng.standard_normal((m, n)))
        v = canonical_q(rng.standard_normal((n, n)))
        if family == "isotropic":
            s = rng.uniform(0.995, 1.005, n)
        elif family == "moderate":
            s = np.r_[2 * np.sqrt(n - 1), np.ones(n - 1)]
        elif family == "extreme":
            s = np.r_[8 * n, np.ones(n - 1)]
        elif family == "rough":
            s = np.r_[2 * np.sqrt(n - 1), rng.uniform(0.55, 1.55, n - 1)]
        elif family == "geometric":
            s = np.geomspace(3, 0.15, n)
        elif family == "multispike":
            s = np.r_[np.sqrt(n) * np.array([2, 1.4, 1, 0.8]), np.ones(n - 4)]
        else:
            raise ValueError(f"Unknown family: {family}")
        x = (u * s) @ v.T
    return np.ascontiguousarray(x if shape[0] >= shape[1] else x.T, dtype="<f8")


def cpu_reference(x, r, exact_rank=None):
    """Independent numerical diagnostic; never a device arithmetic proof."""
    if exact_rank is not None and exact_rank <= r:
        return None
    u, s, vh = np.linalg.svd(x, full_matrices=False)
    if s[0] == 0 or not np.isfinite(s).all():
        raise ValueError("Invalid singular values")
    p = (s / s[0]) ** 2
    p /= p.sum()
    lo, hi = 0.0, 1.0 / r
    for _ in range(80):
        mid = (lo + hi) / 2
        if np.sum(p / (p + mid)) > r:
            lo = mid
        else:
            hi = mid
    return np.ascontiguousarray((u * np.sqrt(p / (p + hi))) @ vh, dtype="<f8")


def sha(x):
    return hashlib.sha256(x.tobytes(order="C")).hexdigest()


def preflight():
    args = ["nvidia-smi", "--query-gpu=index,name,uuid,compute_cap,memory.total,"
            "memory.free,utilization.gpu,driver_version", "--format=csv,noheader,nounits"]
    try:
        p = subprocess.run(args, check=True, text=True, capture_output=True, timeout=12)
        gpu = [[v.strip() for v in row] for row in csv.reader(p.stdout.splitlines())]
    except (OSError, subprocess.SubprocessError) as exc:
        gpu = []
        print(json.dumps({"gpu_probe_error": str(exc)}))
    try:
        torch_version = importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError:
        torch_version = None
    matches = [row for row in gpu if len(row) == 8 and "RTX 3050" in row[1]
               and 3800 <= int(row[4]) <= 4200]
    state = "TARGET_VISIBLE_NOT_LEASED" if matches else "CUDA_RESOURCE_BLOCKED"
    print(json.dumps({"stage": "read-only preflight", "verdict": state,
                      "python": platform.python_version(), "numpy": np.__version__,
                      "torch_package": torch_version, "devices": gpu,
                      "target_indices": [row[0] for row in matches]}))
    return state


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--manifest", type=Path, default=HERE / "fixtures.json")
    ap.add_argument("--cpu-reference", action="store_true")
    ap.add_argument("--case", action="append")
    args = ap.parse_args()
    if args.preflight:
        preflight()
    if not args.cpu_reference:
        return
    mf = json.loads(args.manifest.read_text(encoding="utf-8"))
    r = mf["target_squared_frobenius_norm"]
    for case in mf["cases"]:
        if args.case and case["id"] not in args.case:
            continue
        x = fixture(case["shape"], case["family"], case["seed"])
        n = min(x.shape)
        k = min(n, max(1, n // 8)) if case["expected"] == "infeasible" else None
        y = cpu_reference(x, r, exact_rank=k)
        print(json.dumps({**case, "input_sha256": sha(x), "target": r,
                          "reference_sha256": None if y is None else sha(y),
                          "reference_squared_norm": None if y is None else float(np.sum(y*y)),
                          "exact_rank": k}), flush=True)


if __name__ == "__main__":
    main()
