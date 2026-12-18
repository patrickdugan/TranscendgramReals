# ATG-35: Certified Adaptive Tensor Muon — Native CUDA Qualification (RTX 3050 4 GB)

**Date:** 2026-12-18  
**Branch:** `research/atg35-cuda3050-rtx3050` (base `research/atg-consolidation` at `01a41bf4cb1938888b532e6e198d7b63b90577c2`, starting ATG-34 source baseline `6b2c88af77fcff872c323feb3ee07326026220f2`)  
**Prior Preflight Status:** Supersedes the prior CPU-only preflight (`CUDA_RESOURCE_BLOCKED` in PR #3 / `7eed059`, run on a host exposing only an RTX 5080 with CPU-only PyTorch `2.15.0+cpu`; all six preflight artifacts under `research/dg-atg-rl/atg35/` remain preserved unmodified). This bundle executes the complete native RTX 3050 4 GB CUDA qualification on an actual RTX 3050 host with CUDA `12.6` / PyTorch `2.10.0+cu126`.  
**Scope:** Bounded, training-free native CUDA numerical & performance qualification on a local RTX 3050 Laptop GPU (4 GB VRAM). No `AGENTS.md` exists anywhere in the pinned repository tree. No model training, paid compute, QPU runs, or RTX 5080 execution were performed. **Prime v0.12 remains the production incumbent.**

**Phase F Decision:** **`CUDA_CERTIFIED_CANDIDATE`**

---

## Executive Summary

On the frozen 64-case qualification panel (`512×2048` and `2048×512`, 8 spectral families × 4 independent seeds, target squared Frobenius norm `r = n/4 = 128`, 56 feasible + 8 infeasible rank-deficient negative controls, frozen prior to routing or kernel tuning):

- **Primary candidate (`cascade_mixed_deflated_fp32in`, pure FP32 GPU input, TF32 OFF):**
  - Certified **`56 / 56` feasible cases (100%)** entirely on the **fast path (`0` fallbacks to `eigh`)**, and rejected **`8 / 8` infeasible negative controls (`0` false acceptances)**.
  - Verified **`0` soundness violations, `0` 5%-tolerance violations, and `0` norm-ceiling violations** against independent CPU FP64 SVD oracles across all 64 cases (max observed relative error `0.3563%`, max certified bound `4.877% <= 5%`, all represented squared norms `<= 128.0`).
  - Achieved **`8.99 ms` warm median** (`54.18 ms` p95 including infeasible fallback rejections; **`8.07 ms` feasible median / `15.56 ms` feasible p95**) at **`101.3 MiB` peak allocated / `114.0 MiB` peak reserved VRAM** (`2.8%` of 4 GB) — **`10.22×` faster median** (`11.52×` feasible median, `6.73×` feasible p95, `8.74×` cold median) than checked CUDA FP64 Gram eigen (`91.94 ms` median, `48/56` accepted), **`64.8×` faster** than checked CUDA FP64 SVD (`582.23 ms`, `56/56`), and **`22.81×` faster** than the pinned ATG-34 CPU FP64 reference (`205.14 ms`, `56/56`).
- **Critical CUDA numerical findings (why CPU certificates do not transfer naively):**
  1. Pure FP32 reductions (`fp32_pure`) fail closed `0/56` because worst-case FP32 summation error `gamma(2N+2, u32) = 14.3% > 5%` at `N = 1,048,576`. FP64 scalar reductions eliminate this completely (`~10^-7` error, zero matrix VRAM).
  2. Native cuSOLVER FP32 `syevd` (`checked_gram_cuda_fp32`) and FP32 `gesvd` (`checked_svd_cuda_fp32`) both certify **`0/56`**, failing to bracket due to cuSOLVER FP32 orthogonality loss (`||V32^T V32 - I||_F ≈ 5.1×10^-3`) and Higham `gamma_m * n ≈ 6.25%` basis-check scaling.
  3. BF16 (`0/56`) and TF32 (`8/56`, `approx_isotropic` only) GEMM certificates are blocked by explicit input-truncation charges (`2*u16 + u16^2 = 7.83×10^-3` and `2*utf32 + utf32^2 = 9.77×10^-4`).
  4. Pure FP32 GEMMs + FP64 scalar reductions (`fp32_fp64red_nofb`) certify `24/56` (100% of flat/IID/geometric matrices in `2.6–5.2 ms` with zero FP64 matrices), but fail all 32 concentrated/spiked matrices because forming `G = X^T X / t` in FP32 squares the condition number. Adding **lazy `O(m*n*k)` FP64 skinny deflation** (`k in {1, 4}`, no `O(m*n^2)` FP64 GEMMs) lifts certified fast-path coverage from `24/56` to **`56/56` (100%)**, including all 8 `4096:1` `extreme_conc` cases where even full FP64 checked Gram eigen fails (`0/8`).

---

## Phase A: ATG-34 Reproduction & RTX 3050 Environment Fingerprint

- **Pinned ATG-34 SHA-256 verification:** All `6 / 6` digests in `atg13/atg34_SHA256SUMS` (`ATG-34.md`, `hybrid34.py`, `probe34.py`, `atg34_receipt.json`, `atg34_misc.json`, `atg34_large.json`) matched bit-for-bit prior to and after ATG-35 work; no pinned ATG-34 file was modified.
- **ATG-34 targeted tests:** All `5 / 5` tests (`test_theorem`, `test_exact_moments`, `test_outputs`, `test_comparator`, `test_other`) passed in `245.7 ms` (using an in-memory stub for POSIX-only `resource.getrusage` on Windows without modifying `probe34.py`).
- **BLAS determinism catch:** Multi-threaded OpenBLAS `qr` introduces 1-ULP variation across thread schedules; pinning `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1` before importing NumPy (enforced inside `panel35.py` and `bench35.py`) guarantees bit-exact SHA-256 fixture and CPU FP64 oracle reproduction (`64 / 64` verified).

| Property | Measured Value (`atg13/atg35_env.json`) |
|---|---|
| Host OS / Python | Windows 11 (`10.0.26300-SP0`), Python `3.12.5` |
| Libraries | PyTorch `2.10.0+cu126`, NumPy `2.4.3`, SymPy `1.14.0` |
| CUDA / cuDNN / Driver | CUDA `12.6`, cuDNN `91002`, NVIDIA Driver `610.62` |
| Target GPU | `NVIDIA GeForce RTX 3050 Laptop GPU` (SM `8.6`, 16 SMs) |
| VRAM Total / Available | `4095.5 MiB` total (`3305.7 MiB` free via `mem_get_info`; `3890 MiB` free via `nvidia-smi`) |
| Precision Settings | `bf16_supported = True`; `allow_tf32_matmul` enforced `False` initially (default `False`), `allow_tf32_cudnn` enforced `False` (default `True`) |
| Thermal / Clocks (Start → End) | `71 °C` (`210 / 405 MHz` idle P8) → `86 °C` (`1515 / 6001 MHz` boost P0) |
| Preallocated `ATG35Workspace` (`2048×512`) | `20.02 MiB` (`fp32_fp64red`), `24.02 MiB` (`mixed_deflated`), `40.03 MiB` (`fp64`) |

---

## Phase B: Native CUDA Architecture & Explicit Precision Contracts

`atg13/cuda35.py` cleanly separates **numerical proposals** (Gram/subspace power iteration, Ritz rotation, floating-point bisection) from **deterministic outward-rounded FP64 interval certificates** (`u_add`, `u_mul`, `u_div`, `d_div`, `su`, `sd`, `gamma_up`, `invsqrt_interval`, `to_f32_scalar`, `prev_f32_scalar` using exact IEEE-754 bit stepping). Every arithmetic assumption is encoded as an explicit `PrecisionSpec` contract:

| Precision Contract | Matrix Storage | GEMM Input / Accum | Scalar Reductions | `c_mm(512)` | `c_mm(2048)` | `c_norm2(1M)` | `TF32` |
|---|---|---|---|---:|---:|---:|:---:|
| `fp64` | FP64 | FP64 / FP64 (`u64 = 2^-53`) | FP64 | `5.70e-14` | `2.28e-13` | `2.33e-10` | OFF |
| `fp32_fp64red` | FP32 | FP32 / FP32 (`u32 = 2^-24`) | FP64 (`u32` sq + `u64` sum) | `3.06e-05` | `1.22e-04` | `1.76e-07` | OFF |
| `fp32_pure` | FP32 | FP32 / FP32 (`u32 = 2^-24`) | FP32 (`gamma(2N+2, u32)`) | `3.06e-05` | `1.22e-04` | `1.43e-01` | OFF |
| `bf16_fp32accum` | FP32 | BF16 (`u16 = 2^-8`) / FP32 (`torch.mm(..., out_dtype=fp32)`) | FP64 | `7.86e-03` | `7.95e-03` | `1.76e-07` | OFF |
| `tf32_fp32accum` | FP32 | TF32 (`utf32 = 2^-11`) / FP32 (explicitly enabled) | FP64 | `1.01e-03` | `1.10e-03` | `1.76e-07` | **ON** |
| `mixed_deflated` | FP32 (+ lazy `O(mnk)` FP64 deflation when `k>0 & purity>25`) | FP32 GEMMs + skinny FP64 `m×k`/`n×k` | FP64 | `3.06e-05` | `1.22e-04` | `1.76e-07` | OFF |

### Explicitly Charged Error Sources

1. **Input quantization error (`X_64 → X_32`):** Whenever the kernel runs from an FP32 input tensor against the FP64 reference, `||X_64 - X_32||_F / sqrt(t * b_lam)` is explicitly added via the damped-polar Frobenius Lipschitz theorem (`hybrid34` / `probe34`).
2. **GEMM accumulation & input truncation:** Higham (2002) Theorem 3.5 & §4.2 guarantees `|(fl(AB) - AB)_ij| <= gamma_d (|A||B|)_ij` unconditionally across arbitrary GPU tile/K-split summation trees (every summand enters `1` multiply and `<= d-1` additions). We charge `gamma(d + 1, u_acc)` for 1 extra rounding margin, plus `(2*u_in + u_in^2) + (1 + u_in)^2 * gamma(d+1, u_acc)` for BF16/TF32 operand truncation.
3. **Basis defect (`delta < 1/2`):** Polar-corrected witness `||V - Q||_F <= ||V^T V - I||_F + err(V^T V - I) < 1/2` certified independently on CUDA; defective bases raise and fail closed.
4. **Gram construction, recentering cancellation & polynomial accumulation:** Every subtraction (`B - c0 P`), reciprocal scaling (`1/t`, `1/radius`), Taylor coefficient interval (`[c_j_lo, c_j_hi]`), Paterson-Stockmeyer baby/giant-step combination, and FP64↔FP32 deflation cast (`u32 * ||X_tail64||_F`, `u32 * ||Q64||_F`, `u32 * ||H64||_F`) is tracked outward in FP64.
5. **Output norm ceiling (`<= r`):** Certified upper norm bound `on^2 <= r`; if violated, exact downward FP32 shrinkage via `prev_f32_scalar` is applied and `((1 - v) + u_op * v) * on` is charged to the error bound.
6. **Arithmetic assumptions (qualified scope):** Assumes IEEE-754 finite round-to-nearest normal arithmetic without harmful subnormal underflow/overflow; verified empirically on RTX 3050 (`sm_86`, CUDA `12.6`, PyTorch `2.10.0`) with zero violations across all 64 cases × all precision contracts, and does not constitute a formal machine proof across arbitrary future drivers or hardware.

---

## Phase C: Frozen 64-Case Qualification Panel & Full Results

The panel (`atg13/panel35.py`, frozen in `atg13/atg35_fixture_manifest.json`, SHA-256 `5b98ffd74eb733161b7547cfcb33a36ac25c976fcc751fe0207c7e241f29cec5`) covers **2 shapes** (`512×2048`, `2048×512`) × **8 spectral families** × **4 independent seeds** (`35100..35899`) at `r = n/4 = 128`:
`approx_isotropic` (`U[0.99, 1.01]`), `iid_gaussian` (`N(0,1)`), `moderate_conc` (1 spike `2*sqrt(n-1)` + flat tail `1`), `extreme_conc` (1 spike `8*n = 4096` + flat tail `1`), `rough_residual` (1 spike `2*sqrt(n-1)` + tail `U[0.8, 1.2]`), `geometric` (`geomspace(3, 1, n)`), `multi_dominant` (4 spikes `[4, 3, 2.5, 2]*sqrt(n)` + tail `U[0.9, 1.1]`), and `rank_deficient_neg` (4 exact axis-aligned rank-1 + 4 rotated rank-32 `< r=128`, all 8 infeasible).

### Aggregate 64-Case Qualification Table (All Casts, Syncs, Certificates, Routing & Fallbacks Charged)

| Method | Checked | Feasible Acc (`/56`) | Fast / Fallback | False Acc (`/8`) | Viol (Snd/Tol/Nrm) | Cold Med (ms) | Warm Med (ms) | Warm p95 (ms) | Feas Med / p95 (ms) | Peak Alloc / Res (MiB) |
|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`cascade_mixed_deflated_fp32in`** | **Yes** | **56 / 56** | **56 / 0** | **0** | **0 / 0 / 0** | **10.40** | **8.99** | **54.18** | **8.07 / 15.56** | **101.3 / 114.0** |
| `cascade_mixed_deflated_fp64in` | Yes | 56 / 56 | 56 / 0 | 0 | 0 / 0 / 0 | 9.68 | 8.47 | 56.05 | 8.09 / 14.62 | 101.3 / 114.0 |
| `cascade_fp32_fp64red_nofb` | Yes | 24 / 56 | 24 / 0 | 0 | 0 / 0 / 0 | 7.91 | 7.79 | 13.30 | 7.66 / 13.30 | 65.1 / 78.0 |
| `cascade_fp32_fp64red_fb64` | Yes | 48 / 56 | 24 / 24 | 0 | 0 / 0 / 0 | 73.09 | 75.95 | 106.91 | 91.39 / 107.51 | 120.2 / 138.0 |
| `cascade_fp32_pure` | Yes | 0 / 56 | 0 / 0 | 0 | 0 / 0 / 0 | 37.08 | 36.55 | 45.09 | 36.99 / 45.14 | 55.2 / 80.0 |
| `cascade_bf16_fp32accum` | Yes | 0 / 56 | 0 / 0 | 0 | 0 / 0 / 0 | 9.82 | 9.59 | 15.30 | 9.49 / 16.05 | 56.1 / 78.0 |
| `cascade_tf32_fp32accum` *(TF32 ON)* | Yes | 8 / 56 | 8 / 0 | 0 | 0 / 0 / 0 | 8.99 | 8.55 | 13.21 | 8.49 / 13.35 | 65.1 / 78.0 |
| `cascade_fp64_cuda` *(diag ref)* | Yes | 56 / 56 | 56 / 0 | 0 | 0 / 0 / 0 | 36.32 | 36.65 | 79.82 | 36.11 / 45.96 | 108.3 / 122.0 |
| `checked_gram_cuda_fp32` | Yes | 0 / 56 | 0 / 0 | 0 | 0 / 0 / 0 | 29.05 | 29.08 | 35.75 | 29.20 / 36.24 | 36.1 / 48.0 |
| `checked_gram_cuda_mixed_fp32eigh` | Yes | 0 / 56 | 0 / 0 | 0 | 0 / 0 / 0 | 49.30 | 50.06 | 69.42 | 50.23 / 70.37 | 73.1 / 84.0 |
| **`checked_gram_cuda_fp64`** | **Yes** | **48 / 56** | **48 / 0** | **0** | **0 / 0 / 0** | **90.90** | **91.94** | **104.46** | **93.02 / 104.69** | **88.1 / 102.0** |
| `checked_svd_cuda_fp32` | Yes | 0 / 56 | 0 / 0 | 0 | 0 / 0 / 0 | 55.57 | 56.05 | 77.14 | 56.05 / 63.99 | 54.1 / 68.0 |
| `checked_svd_cuda_fp64` | Yes | 56 / 56 | 56 / 0 | 0 | 0 / 0 / 0 | 585.83 | 582.23 | 1125.27 | 582.23 / 1130.02 | 96.1 / 136.0 |
| `atg34_cpu_fp64_ref` *(CPU)* | Yes | 56 / 56 | — | 0 | 0 / 0 / 0 | — | 205.14 | 547.19 | 194.49 / — | — |
| `prime_v012_cuda_bf16_ref` *(diff map)* | Ref | n/a | — | — | — | 1.89 | 1.71 | 1.93 | 1.73 / 1.94 | 32.1 / 42.0 |
| `prime_v012_cuda_fp32_ref` *(diff map)* | Ref | n/a | — | — | — | 4.87 | 4.73 | 5.04 | 4.73 / 5.04 | 38.1 / 64.0 |
| `vanilla_muon_cuda_bf16_ref` *(diff map)* | Ref | n/a | — | — | — | 2.04 | 1.86 | 2.04 | 1.87 / 2.05 | 32.1 / 42.0 |
| `vanilla_muon_cuda_fp32_ref` *(diff map)* | Ref | n/a | — | — | — | 4.87 | 4.78 | 5.02 | 4.78 / 5.02 | 38.1 / 64.0 |

*Separate computational reference note:* `prime_v012` and `vanilla_muon` compute a fixed 5-step Newton-Schulz polar approximation rather than the target-norm damped-polar map (`r = 128`); against the CPU FP64 damped-polar oracle across the 56 feasible cases, `prime_v012_bf16` has median relative error `1.027` (range `[0.761, 1.051]`) and squared norm `[9.1, 529.0]`, and `vanilla_muon_bf16` has median relative error `0.667` (`[0.366, 1.044]`) and squared norm `[8.3, 493.4]`. Prime v0.12 remains the uncertified production incumbent.

### Per-Family Breakdown (Warm Median Latency in ms, Certified Bounds & Observed Errors)

| Spectral Family (8 cases each) | Primary `mixed_defl` (FP32-in) | Steady P0 `mixed_defl` (FP64-in) | Max Cert Bound | Max Obs Err | Med GEMMs / Syncs | `cascade_fp64` | `gram_cuda_fp64` | `svd_cuda_fp64` | `atg34_cpu` | `prime_bf16` *(ref)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `approx_isotropic` | 7.14* (`8/8`) | 2.64 (`8/8`) | 0.443% | 0.1492% | 2 / 5 | 24.44 | 93.36 (`8/8`) | 574.59 | 137.31 | 1.70 |
| `iid_gaussian` | 4.69 (`8/8`) | 4.49 (`8/8`) | 1.052% | 0.2524% | 6 / 6 | 36.67 | 90.67 (`8/8`) | 543.39 | 209.42 | 1.71 |
| `moderate_conc` | 7.97 (`8/8`) | 8.28 (`8/8`) | 0.382% | 0.1038% | 16 / 10 | 29.85 | 88.53 (`8/8`) | 1115.77 | 179.19 | 1.73 |
| `extreme_conc` | 7.82 (`8/8`) | 8.83 (`8/8`) | 4.877% | 0.1039% | 16 / 10 | 30.39 | 85.59 (**`0/8`**) | 892.23 | 179.20 | 1.75 |
| `rough_residual` | 10.73 (`8/8`) | 10.81 (`8/8`) | 0.677% | 0.1894% | 20 / 14 | 43.10 | 95.84 (`8/8`) | 576.03 | 380.59 | 1.68 |
| `geometric` | 5.15 (`8/8`) | 4.49 (`8/8`) | 1.553% | 0.3563% | 6 / 6 | 36.82 | 93.58 (`8/8`) | 561.26 | 182.68 | 1.73 |
| `multi_dominant` | 12.37 (`8/8`) | 12.57 (`8/8`) | 0.588% | 0.1667% | 20 / 14 | 44.94 | 97.50 (`8/8`) | 593.00 | 546.75 | 1.74 |
| `rank_deficient_neg` *(infeas)* | 52.96 (`0/8` OK) | 55.30 (`0/8` OK) | — | — | 22 / 13 | 79.40 | 47.07 (`0/8` OK) | 413.79 | 349.42 | 1.67 |

*\*Clock-ramp transparency:* `approx_isotropic` cases `0–3` (`512×2048`) were the very first kernels launched from idle P8 clock (`210 MHz`), recording `26.94 → 23.47 → 11.55 → 11.52 ms` during GPU frequency ramp-up, whereas cases `32–35` (`2048×512`) and `mixed_deflated_fp64in` at steady P0 (`1515 MHz`) ran at **`2.42–2.76 ms`**. Even absorbing this cold P-state ramp, the primary candidate beat `checked_gram_cuda_fp64` by `10.22×` aggregate median (`512×2048`: `9.99 ms`, `2048×512`: `7.87 ms`).

---

## Phase D: Kernel Overhead Reduction, Certificate Tightening & Rejected Attempts

### 1. Three Proven Certificate Tightenings (Identified via Profiling)

Initial profiling of `geometric` and `iid_gaussian` in FP32 showed `bound = 5.196%` (`damp = 1.98%`, `num = 3.19%`), narrowly missing the 5% gate and forcing fallback to `eigh`. Tracing the dominant terms yielded three rigorous tightenings that eliminated every feasible fallback:

1. **Tight spectral-cap operator bound (`10×–22×` tighter `X @ P_d` error, zero flops):** `hybrid34` left `||X||_op = ||X||_F`, inflating `||X||_op * err(P_d)` by `sqrt(n) ≈ 22.6×`. Because Step 2 already certifies `||B||_op <= high_spec` where `B = (1/t) X_tail^T X_tail`, we have the exact identity `||X_tail||_op <= sqrt(t * high_spec)` (and for `k=0`, `||X||_op <= sqrt(t * high_spec)`), dropping `num` from `3.19%` to `~0.3%`.
2. **Certified 10-step CPU bisection bracket refinement (`< 0.05 ms` CPU, zero GPU work):** Replacing the coarse 4-point width grid `(1e-3, 5e-3, 2e-2, 4e-2)` with independent certified bisection on `[lo_lam, hi_lam]` cut `damp` from `1.98%` to `0.1%–0.4%`.
3. **Exact Higham Theorem 3.5 / §4.2 `gamma_{d+1}` (`2×` tighter GEMM error):** Tightened the blanket FP64 `gamma_{2d+2}` constant to `gamma_{d+1}`, which holds unconditionally across GPU tile/tree summation orders.

### 2. Kernel Optimization Ablation Ladder (64 Frozen Cases, `mixed_deflated`, Pure FP32 Input)

| Configuration | Feas Acc (`/56`) | Fast / Fallback | Rejected Attempts | Warm Med (ms) | Warm p95 (ms) | Feas Med (ms) | Feas p95 (ms) | Peak Alloc / Res (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `d0_naive` (fresh allocs, unbatched syncs, sequential `Z^0..Z^8`, `k<=1`) | 56 / 56 | 48 / 8 | 64 | 10.51 | 119.69 | 9.17 | 120.54 | 101.2 / 138.0 |
| `d1_workspace_reuse` (`+ATG35Workspace`, `+Gram/Q/B/Z/ps4 cache`) | 56 / 56 | 48 / 8 | 64 | 9.53 | 113.68 | 8.76 | 114.83 | 124.2 / 142.0 |
| `d2_single_sync` (`+packed red_buf` batched reductions) | 56 / 56 | 48 / 8 | 64 | 9.41 | 119.00 | 9.01 | 119.43 | 124.2 / 142.0 |
| `d3_blocked_ps` (`+Paterson-Stockmeyer Z2,Z3,Z4,Z8`, `0→4→8` ladder) | 56 / 56 | 48 / 8 | 64 | 8.76 | 112.24 | 8.50 | 114.08 | 124.2 / 134.0 |
| **`d4_full_multirank`** (`+k in {0,1,4,8}` 8-Ritz deterministic router) | **56 / 56** | **56 / 0** | **48** | **8.99** | **54.18** | **8.07** | **15.56** | **101.3 / 114.0** |

- **Dominant speedup levers:** Multi-rank subspace routing (`k in {0, 1, 4, 8}`) eliminated all 8 `multi_dominant` `eigh` fallbacks, cutting feasible p95 latency by **`7.75×`** (`120.54 ms → 15.56 ms`) and peak reserved VRAM from `138–142 MiB` down to **`114.0 MiB`**; Paterson-Stockmeyer blocked evaluation + packed syncs cut `d=4`/`d=8` syncs from `27–85` down to `6–14` and GEMMs on `rough_residual` from `37` to `20`.
- **Host vs GPU time breakdown:** CUDA event timing across all 320 warm repetitions of `d4_full_multirank` measured `8.94 ms` median (`14.51 ms` mean) vs `8.99 ms` wall-clock median (`15.76 ms` mean) — host-side Python/certificate overhead averages `~1.25 ms` (and `< 0.1 ms` at median), with zero large matrix CPU↔GPU transfers during execution.

### 3. Rejected Optimization Attempts (Preserved Negative Results)

1. **`fp32_pure` (all-FP32 reductions):** Rejected (`0/56`); `gamma(2N+2, u32) = 14.3%` violates the 5% gate at `N = 1,048,576`.
2. **`bf16_fp32accum` (BF16 TensorCore GEMMs with FP32 accumulation):** Rejected (`0/56`); `2*u16 + u16^2 = 7.83×10^-3` exceeds certified Frobenius error budgets at `n = 512`.
3. **`tf32_fp32accum` (TF32 TensorCore GEMMs):** Rejected as general route (`8/56`, `approx_isotropic` only); `2*utf32 + utf32^2 = 9.77×10^-4` blocks all non-flat spectra.
4. **`checked_gram_cuda_mixed_fp32eigh` (FP32 `eigh` proposal + FP64 check):** Rejected (`0/56`); cuSOLVER FP32 `syevd` orthogonality defect `||V32^T V32 - I||_F ≈ 5.15×10^-3` widens certified Rayleigh intervals past the 4% bracket.
5. **Cholesky-QR subspace proposal (`chol_qr`):** Rejected; microbenchmark on `512×8` measured `0.282 ms` vs native `torch.linalg.qr` at `0.173 ms` (`1.63×` slower on RTX 3050).

---

## Phase E: Acceptance Gates Audit

| Gate Category | Criterion | Measured Result | Status |
|---|---|---|:---:|
| Numerical 1 | Full-direction certified relative error `<= 5%` on all feasible cases | `56 / 56` certified; max bound `4.877%`, max observed `0.3563%` | **PASS** |
| Numerical 2 | Represented squared output norm `<= r = 128` | `0 / 56` norm violations (`max <= 128.0`) | **PASS** |
| Numerical 3 | Zero false acceptances & zero soundness violations vs CPU FP64 oracles | `0` false accepts, `0` soundness violations across all 64 cases × all modes | **PASS** |
| Numerical 4 | Correct rejection of infeasible / rank-deficient negative controls | `8 / 8` rejected (`4` rank-1 + `4` rotated rank-32); zero/NaN/defective-basis rejected | **PASS** |
| Numerical 5 | Explicit qualification of every arithmetic assumption; TF32 disabled by default | All 6 `PrecisionSpec` contracts explicitly charged; TF32 verified `False` | **PASS** |
| Performance 1 | Aggregate warm median latency below checked CUDA Gram eigen (`91.94 ms`) | `8.99 ms` (**`10.22×` faster**; `11.52×` on feasible cases) | **PASS** |
| Performance 2 | Aggregate warm p95 & mean latency below checked CUDA Gram eigen (`104.46 / 87.80 ms`) | `54.18 ms` p95 (`1.93×`), `15.76 ms` mean (`5.57×`); feasible p95 `15.56 ms` (`6.73×`) | **PASS** |
| Performance 3 | Cold median latency below checked CUDA Gram eigen (`90.90 ms`) | `10.40 ms` (**`8.74×` faster**) | **PASS** |
| Performance 4 | Includes casts, syncs, certificates, routing, fallbacks; no uncertified fallbacks | All charged inside timed region; `0` uncertified fallbacks | **PASS** |
| Performance 5 | Peak allocated & reserved VRAM within RTX 3050 4 GB budget | `101.3 MiB` allocated / `114.0 MiB` reserved (`2.8%` of `4096 MiB`) | **PASS** |

---

## Phase F: Decision & Prepared RTX 5080 Continuation Plan (Not Executed)

### Decision

**`CUDA_CERTIFIED_CANDIDATE`**

All numerical and performance gates pass cleanly on the RTX 3050 4 GB qualification hardware. **Prime v0.12** remains the production incumbent; optimizer promotion and model training remain gated behind a separate learning qualification campaign.

### Prepared RTX 5080 16 GB Continuation Plan (`2048×2048`, `8192×2048`, `8960×2048` — Unexecuted)

Do **not** execute automatically; requires explicit operator authorization.

| Shape (`m × n`, `r = n/4`) | Preallocated FP32 Workspace | Lazy FP64 Deflation Temp | Est. Peak VRAM (`< 16,384 MiB`) | Worst-Case FP32 `g_err = gamma(m+1, u32)` | Eigenvalue Scale `1/n` | `m * n * u32` Scaling Ratio |
|---|---:|---:|---:|---:|---:|---:|
| `2048 × 2048` (`r = 512`) | `240.0 MiB` | `64.0 MiB` | `~464 MiB` (`2.8%`) | `1.221e-04` | `4.883e-04` | `0.250` (FP32 Gram viable) |
| `8192 × 2048` (`r = 512`) | `384.0 MiB` | `256.0 MiB` | `~896 MiB` (`5.5%`) | `4.886e-04` | `4.883e-04` | **`1.000` (FP32 Gram wall!)** |
| `8960 × 2048` (`r = 512`) | `402.0 MiB` | `280.0 MiB` | `~950 MiB` (`5.8%`) | `5.344e-04` | `4.883e-04` | **`1.094` (FP32 Gram wall!)** |

- **Pre-registered scaling finding & remedy:** VRAM fits easily (`< 1.0 GiB` of `16 GiB`), **however** at `m >= 8192, n = 2048` the Higham worst-case FP32 Gram error `gamma(m+1, u32)` reaches and exceeds the mean eigenvalue `1/n = 4.88×10^-4` (`m * n * u32 >= 1.0`), which will inflate `g_err / radius` on non-flat spectra. The RTX 5080 continuation should therefore evaluate:
  1. **2-slice Ozaki split-FP32 Gram** (`X = X_hi + X_lo`, `G = X_hi^T X_hi + X_hi^T X_lo + X_lo^T X_hi` via 3 FP32 GEMMs → ~42-bit effective mantissa, cutting `g_err` by `~10^5×` without `1/64`-rate FP64 GEMMs) vs direct **FP64 Gram** for the single `G = X^T X` product, keeping Paterson-Stockmeyer powers `Z2..Z8` and `X @ P_d` in FP32.
  2. Fresh frozen panel (`3` shapes × `8` spectral families × `4` seeds = `96` cases, `r = 512`), comparing against checked CUDA FP64 Gram eigen (`2048×2048` `eigh` is `O(n^3)` = `64×` more work than `n=512`, amplifying the cascade speedup substantially) and BF16/FP32 Prime v0.12 reference timings.
  3. Same strict Phase E gates (`<= 5%` certified error, `norm2 <= 512`, zero false acceptances vs CPU FP64 SVD oracles, aggregate cold/warm median & p95 latency below checked CUDA Gram eigen).

---

## Reproduction Commands & Test Ledger

From `research/dg-atg-rl/atg13` (Python `3.12.5`, PyTorch `2.10.0+cu126`, NumPy `2.4.3`, SymPy `1.14.0`, RTX 3050 CUDA `12.6`):

```bash
# 1. Verify frozen panel manifest determinism (single-threaded BLAS pinned internally)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python panel35.py

# 2. Run CPU + CUDA unit and soundness test suite (7 tests)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python test_cuda35.py

# 3. Reproduce full Phases A–F 64-case qualification benchmark & raw JSON receipts
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python bench35.py
```

### Separated Test Status

- **Local executed — PASS:**
  - `atg34_SHA256SUMS` verification: `6 / 6` exact SHA-256 match.
  - Pinned ATG-34 targeted tests (`hybrid34` + `probe34`): `5 / 5 PASS` (`245.7 ms`).
  - `test_cuda35.py` (CPU + RTX 3050 CUDA): `7 / 7 PASS` (`test_outward_interval_soundness`, `test_cpu_deterministic_panel_and_interval_contracts`, `test_blocked_vs_sequential_equivalence`, `test_workspace_bit_identical_and_transpose`, `test_negative_controls_and_all_families_small`, `test_tf32_guard_and_fp32_pure_fail_closed`, `test_full_scale_512x2048_and_comparators`).
  - `bench35.py` full 64-case qualification campaign: `64 / 64` fixture & oracle SHA-256 verified, `0` soundness/tolerance/norm violations across all 18 evaluated arms, `11 / 11` Phase E gates PASS.
- **Hosted CI:** Checked after pushing `research/atg35-cuda3050` (reported in PR/handoff).
- **Explicitly unrun (out of scope / requires authorization):** RTX 5080 `2048×2048` / `8192×2048` / `8960×2048` continuation, neural model training, paid cloud compute, physical QPU runs.

### Deliverables & Raw Receipts (`atg13/atg35_SHA256SUMS`)

- `research/dg-atg-rl/ATG-35.md` — Qualification report (Phases A–F).
- `research/dg-atg-rl/atg13/cuda35.py` — Tested native CUDA certified cascade, workspaces, precision contracts & comparators.
- `research/dg-atg-rl/atg13/test_cuda35.py` — 7-test CPU & CUDA soundness/determinism suite.
- `research/dg-atg-rl/atg13/panel35.py` — Deterministic frozen 64-case qualification panel generator & CPU FP64 SVD oracle.
- `research/dg-atg-rl/atg13/bench35.py` — End-to-end Phases A–F reproducibility & benchmark runner.
- `research/dg-atg-rl/atg13/atg35_fixture_manifest.json` — Frozen 64-case manifest with FP64/FP32/oracle SHA-256 hashes.
- `research/dg-atg-rl/atg13/atg35_env.json` — Hardware/software/thermal/TF32 fingerprint, Phase A checks & Phase E/F verdict.
- `research/dg-atg-rl/atg13/atg35_panel_results.json` — Complete raw 64-case × 18-method benchmark receipts.
- `research/dg-atg-rl/atg13/atg35_ablation.json` — Phase D optimization ablation ladder receipts.
- `research/dg-atg-rl/atg13/atg35_SHA256SUMS` — SHA-256 integrity manifest covering all ATG-35 deliverables.
