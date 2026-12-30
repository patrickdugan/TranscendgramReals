# TGR-RAMANUJAN-REAL-02: Schur/Kreiss Certified Early-Exit Training and Real Looped-Model Covering-Tower Sieve

Status: `LEAN_4_35_FORMAL_PASS`; `BENCHMARK1_TRAINED_SCHUR_EARLY_EXIT_PASS`; `BENCHMARK2_REAL_DEV_COVER_SIEVE_PASS`; `APPROX_EQUIVARIANCE_WALL_LOCALIZED`; `EXACT_REAL_GALOIS_COVER_REJECTED`; `SEALED_RESERVE_AND_GPU_UNTOUCHED`.

Parent: `e14cf29` (`research/tgr-ramanujan-cover-01`). CPU only (`0 MiB` discrete GPU VRAM, `$0` paid compute, `0` sealed-reserve reads). Real-model analysis reads ONLY archived `dev` splits of `Nanbeige4.3-3B` (`400 × 6 × 3072`) and `Basil-1B` (`72 × 6 × 2048`); no raw activation tensors or weights are committed.

---

## 1. Scientific Motivation and Continuity with `TranscendgramReals`

`TGR-RAMANUJAN-COVER-01` established on synthetic Cayley/Paley matrices and opaque finite towers that both **spectral temperedness** and **normality (vanishing quadratic transient)** are necessary for sound early-exit certification, and that `TGR-FOURIER-LOOP-01` suffered **zero deterministic terminal early-exit coverage** on unconstrained trained `tanh` cores because learned operator norms exceeded `1` (`‖W‖₂ ≈ 1.45–1.67`).

`TGR-RAMANUJAN-REAL-02` advances this track across three concrete fronts:

1. **Pure `Init`-only Lean 4.35.0 Formalization** ([SchurKreissEarlyExit.lean](SchurKreissEarlyExit.lean)): proves exact 2×2 real Schur normality / Henrici departure / commutator identities, `NormalZeroOvershoot`, `SchurPowerBound` (`‖T^t v‖² ≤ (ρ^t + t ρ^{t-1} |η|)² ‖v‖²`), `normal_monotone_early_exit_sound`, `jordan_breaks_naive_early_exit` (both 1-step critical shear threshold and exact fixed-point failure for every `η ≠ 0`), `schur_corrected_early_exit_sound` (`(ρ/(1-ρ) + η/(1-ρ)²) δ`), and `approx_cover_defect_growth` / `approx_cover_telescoping_wall_bound` for approximate covering towers.
2. **Benchmark 1 — 4-Arm Tied-Core Training & Certified Early Exit** ([tgr_schur_tempered_train.py](../../experiments/tgr_schur_tempered_train.py)): trains matched-architecture linear and nonlinear `tanh` tied-core recurrent networks across 3 seeds on disjoint train/val/test splits, comparing unconstrained, spectral-radius-only (`ρ ≤ 0.90` via Schur diagonal clamping without suppressing shear), Henrici commutator regularization (`λ_nn · ¼ ‖WᵀW - WWᵀ‖_F²`), and exact Cayley orthogonal tempered cores (`W = α Q`, `Δ_F = 0`).
3. **Benchmark 2 — Covering-Tower Quotient Sieve on Real `Nanbeige4.3-3B` & `Basil-1B` Dev Trajectories** ([tgr_real_cover_sieve.py](../../experiments/tgr_real_cover_sieve.py)): discretizes real `v0..v5` trajectories using root-disjoint train-fitted hierarchical binary-tree vector quantization (`K₂ = 16 → K₁ = 8 → K₀ = 4`) and tests covering-tower equivariance, Markov fiber lumpability, deck-involution symmetry, and multi-step rollout defect bounds across within-pass vs cross-pass `InterLoopRMSNorm` (`v2 → v3`) and prelude/coda boundaries.

---

## 2. Lean 4.35.0 Formal Verification

File: [SchurKreissEarlyExit.lean](SchurKreissEarlyExit.lean) (standalone `Init`-only Lean 4, `set_option autoImplicit false`, zero Mathlib download).

- **Compiler**: `Lean (version 4.35.0, x86_64-w64-windows-gnu, commit eb6cafb7290e8bd5f2937522d8d804f58f02bafc, Release)`
- **Verification**: `elan run leanprover/lean4:v4.35.0 lean research/TGR-RAMANUJAN-REAL-02/SchurKreissEarlyExit.lean` exits `0` with **0 errors, 0 warnings, 0 `sorry`, 0 `admit`, 0 custom `axiom` declarations**.
- **Theorem inventory**: **59 public theorems** (+ 16 private helper lemmas = **75 total theorems**):
  - **Section 1 (18 public theorems — exact `QNN` order & cleared-denominator geometric / arithmetico-geometric series)**: `QNN.{le_refl,le_trans,add_le_add,mul_le_mul,zero_add_le,add_zero_le,one_mul_le,le_one_mul,mul_add_right_le,add_mul_right_le,mul_comm_le,mul_assoc_le,pow_num_den}`, `geomNum0_identity`, `geomNum1_identity`, `arithGeomNum_identity`, `arithGeomNum_le`, `geomSum_le_geomNum0`, `geomSum_le_inv_one_sub`, `geomSumPos_le_geomNum1`, `geomSumPos_le_rho_div_one_sub`, `arithGeomSum_le_arithGeomNum`, `arithGeomSum_le_inv_one_sub_sq`.
  - **Section 2 (12 public theorems — 2×2 real Schur normality, Henrici departure, `NormalZeroOvershoot`, `SchurPowerBound`)**: `Vec2.normSq_nonneg`, `schur2_henrici_eq_shear_sq` (`Δ_F²(T) = η²`), `schur2_normal_iff_zero_shear` (`TᵀT = TTᵀ ↔ η = 0`), `schur2_commutator_normSq_exact` (`‖TᵀT - TTᵀ‖_F² = 2η²(η² + (a-d)²)`), `schur2_commutator_zero_iff_zero_shear`, `schur2_iter_exact`, `jordan2_nilpotent_sq_zero`, `jordan2_offDiagSum_eq`, `jordan2_iter_exact`, `schur2_offDiagSum_abs_le`, `normal_zero_overshoot_bound`, `schur_power_normSq_bound`, `jordan_power_normSq_bound`.
  - **Section 3 (15 public theorems — `KreissEarlyExitGate`, normal & shear-corrected early-exit soundness, Jordan failure)**: `traj_dist_le_step_sum`, `qnnSum_mono`, `qnnSum_mul_right_le`, `qnnSum_pow_succ_le_geomSumPos`, `normal_step_bound_monotone`, **`normal_monotone_early_exit_sound`** (`dist(x_{t0+1}, x_{t0+H}) ≤ (ρ/(1-ρ)) δ`), `normal_monotone_early_exit_from_t0`, **`schur_corrected_early_exit_sound`** (`dist(x_{t0+1}, x_{t0+H}) ≤ (ρ/(1-ρ) + η/(1-ρ)²) δ`), `schur_gate_reduces_to_normal_when_zero_shear`, **`jordan_breaks_naive_early_exit`** (explicit 1-step critical threshold `η²(q-p)² > p³(2q-p)`), `jordan_exact_fixed_point_error_algebra`, `jordan_breaks_naive_early_exit_any_nonzero_shear` (every `η ≠ 0` strictly violates the naive normal certificate at the exact fixed point!), `jordan_fixed_point_obeys_schur_bound` (tightness up to `√2`), `jordan_naive_failure_witness` (`ρ = 3/4, η = 3`).
  - **Section 4 (9 public theorems — approximate covering-tower defect propagation)**: **`approx_cover_defect_growth`** (`(∑_{k=0}^{T-1} L^k) ε`), `geomSum_one_le_ofNat`, `approx_cover_defect_isometric` (`T ε` linear growth under isometric covers), `approx_cover_defect_contractive` (`ε/(1-ρ)` uniform bound), `exp_defect_strictly_exceeds_linear_t6` (`63 ε > 6 ε` at `T=6`), `approx_cover_telescoping_wall_bound` (time-varying wall defect `∑ γ(T-1-j) ε_j`), `approx_cover_defect_schur_amplified` (`(1/(1-ρ) + η/(1-ρ)²) ε`), `approx_tower_composite_defect` (`L₀ ε₂₁ + ε₁₀`), `early_exit_sign_preservation`.
- **Axiom audit (`#print axioms` across all 59 public theorems)**:
  - **4 theorems**: no axioms (`none`)
  - **8 theorems**: `[propext]` only
  - **41 theorems**: `[propext, Quot.sound]` only
  - **6 theorems**: `[propext, Classical.choice, Quot.sound]` only
  - **Zero** `sorryAx`, **zero** `Lean.ofReduceBool`, **zero** custom axioms.

---

## 3. Benchmark 1: Schur-Regularized & Ramanujan-Tempered Tied-Core Training

Executable reference: [tgr_schur_tempered_train.py](../../experiments/tgr_schur_tempered_train.py) (pure NumPy/SciPy FP64 CPU, `0 MiB` GPU VRAM). Analytic gradients for the Henrici commutator penalty (`dL/dW = WC - CW`), Cayley orthogonal reparameterization (`‖QᵀQ - I‖_max = 4.44e-16`), and `tanh` BPTT all match centered finite differences to `< 5 × 10⁻¹⁰`.

Each task uses `d = 12`, horizon `H = 16`, strictly disjoint train (`512`) / val (`256`) / test (`512`) splits, and 3 training seeds (`101, 202, 303`; `1,536` held-out test evaluations per arm). Both ground-truth teachers combine 3 damped rotational oscillator blocks with two 3-stage non-normal feed-forward cascade blocks (`ρ = 0.82`, `Δ_F ≈ 1.87–1.96`, peak overshoot `24.5×–27.4×`).

### 3.1 Task A: `linear_cascade_oscillator` (`h_{t+1} = W h_t + B x`)

| Arm | Params | Test Acc | Test Term MSE | `ρ(W)` | `‖W‖₂` | Henrici `Δ_F` | Peak Overshoot `max ‖W^t‖₂/ρ^t` | Naive Cov / Err / All-Step Viol | Shear-Corrected Schur Cov / Err / Steps Saved | Exact Kreiss Steps Saved |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| `arm_unconstrained` | 252 | **99.67%** | **0.0005** | 0.856 | 1.154 | 1.350 | 3.21× | 99.3% / **12** / **1,861** | 98.8% / **0** / 27.0% | 31.2% |
| `arm_spectral_norm_only` | 252 | 99.35% | 0.0064 | 0.890 | 1.029 | 1.121 | 1.19× | 99.2% / 0 / 0 | 98.9% / **0** / 33.9% | 39.9% |
| `arm_schur_normal_reg` | 252 | 99.09% | 0.0094 | 0.896 | 0.902 | 0.420 | 1.01× | 98.6% / 0 / 0 | 98.6% / **0** / 34.3% | 34.5% |
| `arm_ramanujan_cayley_orth` | 175 | 99.41% | 0.0040 | 0.809 | **0.809** | **0.000** | **1.00×** | 99.3% / **0** / **0** | **99.3%** / **0** / **42.0%** | **42.0%** |

Key findings on Task A:
- Even though `arm_unconstrained` converges to a strictly contracting spectral radius `ρ = 0.856 < 0.90`, its learned non-normal shear (`Δ_F = 1.350`, `3.21×` transient overshoot) causes **12 real naive early-exit sign mismatches** (`0.78%` error) and **1,861 bound violations** (`8.65%` of all step checks).
- Applying our shear-corrected Henrici-Schur gate eliminates **100% of errors (`12 → 0`) and bound violations (`1,861 → 0`)** across all 24 trained models.
- `arm_ramanujan_cayley_orth` achieves exact zero shear (`Δ_F = 0.000`), `1.00×` overshoot, `0` naive and shear-corrected errors, **outperforms both `spectral_norm_only` and `schur_normal_reg` on accuracy (`99.41%`) and MSE (`0.0040`)**, and maximizes certified steps saved (**`42.0%` vs `27.0%` unconstrained, +15.0 pp**) with `30.6%` fewer parameters (`175` vs `252`).

### 3.2 Task B: `nonlinear_tanh_pointer_osc` (`h_{t+1} = tanh(W h_t + B x)`)

| Arm | Params | Test Acc | Test Term MSE | `ρ(W)` | `‖W‖₂` | Henrici `Δ_F` | Peak Overshoot `max ‖W^t‖₂/ρ^t` | Naive Cov / Err / All-Step Viol | Sound Schur-Lipschitz Cov / Err / Steps Saved |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `arm_unconstrained` | 252 | 95.96% | 0.0260 | 0.952 | 1.517 | 1.609 | 4.90× | 99.0% / 0 / 11 | 98.2% / **0** / 32.8% |
| `arm_spectral_norm_only` | 252 | **96.09%** | **0.0256** | 0.900 | **1.408** | **1.488** | **4.48×** | 98.6% / **1** / **57** | 98.3% / **0** / 37.5% |
| `arm_schur_normal_reg` | 252 | 94.66% | 0.0332 | 0.900 | **0.946** | **0.384** | **1.65×** | 100.0% / **0** / 7 | **100.0%** / **0** / **59.0%** |
| `arm_ramanujan_cayley_orth` | 175 | 93.36% | 0.0448 | 0.837 | **0.837** | **0.000** | **1.00×** | 99.5% / **0** / **0** | **99.5%** / **0** / 53.5% |

Key findings and **honest accuracy-vs-normality trade-off** on Task B:
- **Controlled ablation (`arm_spectral_norm_only` vs `arm_schur_normal_reg`)**: both enforce exact `ρ(W) ≤ 0.90` (`0.900` vs `0.900`). Without suppressing non-normality, `arm_spectral_norm_only` retains massive shear (`Δ_F = 1.488`, `‖W‖₂ = 1.408 > 1`, `4.48×` overshoot), triggering **57 naive bound violations and 1 real early-exit sign mismatch** (more violations than unconstrained because capping `ρ` makes the naive gate overconfident while shear persists!), and limits sound 1-Lipschitz early exit to `37.5%` steps saved.
- Adding the Henrici commutator penalty (`arm_schur_normal_reg`) cuts `Δ_F` **3.9×** (`1.488 → 0.384`), pulls `‖W‖₂` below `1` (`1.408 → 0.946`), eliminates naive mismatches (`1 → 0`), achieves **`100.0%` certified coverage with `0` errors**, and raises certified steps saved to **`59.0%` (+21.5 pp over spectral-only; +26.2 pp over unconstrained)** — directly breaking through the `0%` deterministic guard coverage wall reported in `TGR-FOURIER-LOOP-01`!
- **Honest trade-off**: Because the nonlinear ground-truth teacher itself contains strong non-normal feed-forward cascades (`Δ_F = 1.961`), suppressing non-normality incurs a measurable accuracy cost: **`-1.43 pp`** for `arm_schur_normal_reg` (`96.09% → 94.66%`, MSE `0.0256 → 0.0332`) and **`-2.73 pp`** for single-radius `arm_ramanujan_cayley_orth` (`96.09% → 93.36%`, MSE `0.0256 → 0.0448`). Normality regularization (`arm_schur_normal_reg`) gives the strongest Pareto operating point on multi-timescale nonlinear tasks (`59.0%` certified compute saved for `-1.43 pp` accuracy), whereas Cayley orthogonality provides exact zero-violation guarantees at higher rigidity cost.

---

## 4. Benchmark 2: Covering-Tower Quotient Sieve on Real `Nanbeige4.3-3B` & `Basil-1B` Dev Trajectories

Executable reference: [tgr_real_cover_sieve.py](../../experiments/tgr_real_cover_sieve.py) (CPU only, `0 MiB` GPU, `0` sealed-reserve reads). Every quantizer (`K₂ = 16 → K₁ = 8 → K₀ = 4` binary-tree VQ, exact `2:1` and `4:1` covering maps `s // 2` and `s // 4`) and transition table is fitted strictly on root-disjoint train splits (`nb43`: `root_idx < 60` = 240 train / 160 eval; `basil`: stratified 48 train / 24 eval across 3 domains).

### 4.1 Calibration Controls (Synthetic `M₁₆` Galois Cover vs Injected `v2 → v3` Wall)

| Control (`per_visit_tree_vq`) | Active `(S₀/S₂)` | Within-pass `eq20` | Within-pass `fTV20` | `v2→v3` `eq20` | `v2→v3` `fTV20` | `v2→v3` `I_leak` | `v2→v3` `deckFlip` |
|---|---|---:|---:|---:|---:|---:|---:|
| `synthetic_exact_galois_m16` | `[4/16 × 6]` | **1.000** | **0.000** | **1.000** | **0.000** | **0.000 b** | **1.000** |
| `synthetic_wall_broken_m16` | `[4/16 × 6]` | **1.000** | **0.000** | **0.263** | **1.000** | **1.950 b** | **0.000** |

The sieve passes both calibration controls with zero false positives and sharp wall localization.

### 4.2 Real `Nanbeige4.3-3B` Dev (`H_6: 400 × 6 × 3072`, 240 train / 160 eval)

**Shared global codebook (`global_unit_sphere`) diagnostic**: active occupancy collapses to `[1/2, 1/1, 1/2, 1/2, 1/1, 2/8]` because cross-visit manifold shifts dominate within-visit variance (`v0` and `v3` share coarse basin `S₀=0`; `v1, v2, v4` share coarse basin `S₀=1`; `v5` jumps to orthogonal exit basins `S₀ ∈ {2, 3}`, `cos(v4, v5) = +0.054`). Consequently, the **time-homogeneous shared tied-core hypothesis cleanly FAILS** (`tied_eq20 = 0.600`, `tied_pred0 = 0.600`, `tied_fiberTV = 0.600`, `tied_Ileak = 0.951 bits`), because fine states inside `S₀ = 1` branch to three conflicting next basins (`v1 → S₀=1`, `v2 → S₀=0` across `InterLoopRMSNorm`, `v4 → S₀ ∈ {2,3}` at exit).

**Per-visit binary-tree VQ (`per_visit_tree_vq`, active `[4/15, 4/15, 4/16, 4/15, 4/15, 4/15]` — zero visit collapse)**:

| Transition | Role | Mean Cos | Rel. Disp | `eq20` (`S₂→S₀`) | `eq21` (`S₂→S₁`) | Held-out `pred0` | Metric Defect `ε_M` | Fiber TV `2→0` | `H(S₀'\|S₀)` | Fiber Leak `I` | Deck Flip Commute |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v0→v1` | Pass 1 within-pass | +0.686 | 2.17 | **0.981** | **0.969** | **0.856** | **0.064** | **0.199** | **0.31 b** | **0.059 b** | **0.838** |
| `v1→v2` | Pass 1 within-pass | +0.689 | 0.90 | 0.775 | 0.887 | 0.762 | 0.062 | 0.805 | 0.66 b | 0.462 b | 0.450 |
| **`v2→v3`** | **Cross-pass `InterLoopRMSNorm` wall** | +0.698 | **2.41** | **0.688** | **0.756** | **0.637** | **0.147** | 0.678 | **0.79 b** | 0.338 b | **0.000** |
| `v3→v4` | Pass 2 within-pass | +0.768 | 1.46 | 0.812 | 0.781 | 0.838 | 0.079 | 0.402 | 0.42 b | 0.205 b | 0.169 |
| `v4→v5` | Pass 2 → Exit | +0.054 | 1.55 | 0.869 | 0.869 | 0.825 | 0.087 | 0.270 | 0.56 b | 0.061 b | 0.244 |
| **Within-pass mean (4 steps)** | — | — | 1.52 | **0.859** | **0.877** | **0.820** | **0.073** | 0.419 | 0.49 b | 0.197 b | **0.425** |
| **Cross-pass `v2→v3` vs within-pass** | — | — | **+0.89** | **-17.1 pp** | **-12.1 pp** | **-18.3 pp** | **2.02×** | +0.259 | +0.30 b | +0.141 b | **-42.5 pp (0.000)** |

Key findings on real `Nanbeige4.3-3B`:
- **Sharp wall localization at `v2 → v3`**: Crossing `InterLoopRMSNorm` produces the global minimum in covering-tower equivariance (`eq20 = 0.688`, `eq21 = 0.756`), global minimum in coarse quotient predictability (`pred0 = 0.637`), a **2.02× jump in continuous centroid-metric defect** (`ε_M = 0.147` vs `0.073` within-pass), the global peak in relative displacement (`2.41`) and coarse transition entropy (`0.79 bits`), and **total collapse of binary-tree deck-involution symmetry (`deckFlip = 0.000`, `deckExact = 1`)**.
- **Rollout & Lean 4 wall-bound audit**: In 5-step rollout from `v0`, exact coarse match drops to its global minimum `46.25%` (`emp_centroid_defect = 0.232`) right at `v0 → v3` (where step Lipschitz jumps `1.033 → 1.271`), staying strictly inside our Lean 4 `approx_cover_telescoping_wall_bound` (`0.309`) at every horizon `T = 1..5`.
- **Mechanistic link to task observable (`gt_label`)**: Throughout Pass 1 (`v0..v2`), `H(gt_label | S₀) ≈ 1.000 bits` (no coarse task separation). Immediately after the equivariance-breaking `v2 → v3` `InterLoopRMSNorm` reorganization, `H(gt_label | S₀)` drops to `0.857 bits` at `v3`, reaching `H(gt_label | S₂) = 0.445 bits` (`H(margin_sign | S₂) = 0.225 bits`) at `v5`.
- **Honest negative/nuance**: Even within Pass 1, `v1 → v2` exhibits substantial fiber mixing (`fTV20 = 0.805`, `I_leak = 0.462 bits`) as activation norms compress `182.2 → 27.4` entering `InterLoopRMSNorm`; thus real `Nanbeige4.3-3B` trajectories are **NOT** an exact finite Galois covering tower, only an approximate within-pass quotient (`~86%` equivariance) shattered at the inter-loop boundary.

### 4.3 Real `Basil-1B` Dev (`prefill_last: 72 × 6 × 2048`, 48 train / 24 eval)

**Shared global codebook (`global_unit_sphere`) diagnostic**: `v1..v4` collapse into a single smooth tied-loop basin (`S₀=3`, `cos = 0.944 → 0.985 → 0.995`, relative displacement contracting `0.36 → 0.18 → 0.11`), while `v0` (prelude, `cos(v0, v1) = -0.026`, `disp = 6.19`) and `v5` (coda, `cos(v4, v5) = +0.110`, `disp = 2.72`) occupy separate orthogonal basins (`tied_fiberTV = 0.267`, `tied_pred0 = 0.800`).

**Per-visit binary-tree VQ (`per_visit_tree_vq`, active `[4/12, 4/13, 4/12, 4/11, 4/11, 4/13]`)**:

| Transition | Role | Mean Cos | Rel. Disp | `eq20` (`S₂→S₀`) | `eq21` (`S₂→S₁`) | Held-out `pred0` | Metric Defect `ε_M` | Fiber TV `2→0` | `H(S₀'\|S₀)` | Fiber Leak `I` | Deck Flip Commute |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v0→v1` | **Prelude entry wall** | -0.026 | **6.19** | **0.750** | **0.375** | 0.875 | **0.013** | 0.250 | 0.16 b | 0.163 b | 0.250 |
| `v1→v2` | Tied-loop interior | +0.944 | 0.36 | 0.958 | 0.708 | 0.958 | 0.004 | 0.125 | 0.11 b | 0.115 b | 0.292 |
| `v2→v3` | Tied-loop interior | +0.985 | 0.18 | 0.917 | **1.000** | 0.917 | 0.009 | 0.333 | 0.27 b | 0.270 b | **0.667** |
| `v3→v4` | Tied-loop interior | +0.995 | 0.11 | **1.000** | **1.000** | **1.000** | **0.000** | **0.000** | **0.00 b** | **0.000 b** | **0.667** |
| `v4→v5` | **Coda exit wall** | +0.110 | **2.72** | **0.833** | 1.000 | **0.833** | **0.017** | 0.250 | 0.23 b | 0.230 b | 0.667 |
| **Loop interior (`v1..v4`) mean** | — | +0.975 | **0.22** | **0.958** | **0.903** | **0.958** | **0.0045** | **0.153** | 0.13 b | 0.128 b | **0.542** |
| **Prelude/coda (`v0→v1, v4→v5`) mean** | — | +0.042 | **4.46** | **0.792 (-16.7 pp)** | **0.688** | **0.854 (-10.4 pp)** | **0.0149 (3.3×)** | **0.250** | 0.20 b | 0.196 b | 0.458 |

Key architectural contrast with `Nanbeige4.3-3B`:
- Unlike `Nanbeige4.3-3B`, `Basil-1B` has **no `InterLoopRMSNorm` reset between `v2` and `v3`**. Accordingly, its `v2 → v3` transition remains highly equivariant (`eq20 = 0.917`, `eq21 = 1.000`, `deckFlip = 0.667`), and its smooth contracting tied-loop interior (`v1 → v2 → v3 → v4`) reaches **exact `1.000` equivariance with `0.000` fiber TV defect at `v3 → v4`**, maintaining `91.67%` 4-step rollout match (`emp_centroid_defect = 0.0080` vs Lean bound `0.0302`).
- Instead, covering-tower equivariance in `Basil-1B` breaks specifically at the **non-tied architectural boundaries**: prelude entry `v0 → v1` (`eq20 = 0.750`, `eq21 = 0.375`, `disp = 6.19`) and coda exit `v4 → v5` (`eq20 = 0.833`, `pred0 = 0.833`, `ε_M = 0.017`, rollout drops `91.7% → 75.0%`).
- Observable factorization on `Basil-1B`: the 3-way task `domain` (`arithmetic` / `logic` / `storyworld`, `1.585 bits`) factors **losslessly (`H = 0.000 bits`)** through the 4-state coarse quotient `S₀` at every visit `v0..v5`, whereas fine-grained `verification_correct` (`1.000 bit`) requires the `S₂` fine fiber (`H = 0.000–0.281 bits`). Secondary `prefill_mean` check (recorded in `receipt.json`) confirms the same loop-interior smoothing (`cos = 0.998–1.000`, `v2→v3 eq20 = 1.000, deckFlip = 1.000`) with `n = 24` eval caveat noted below.

---

## 5. Replay, Verification, and Honest Limitations

From repository root (`0 MiB` GPU VRAM, CPU only):

```bash
elan run leanprover/lean4:v4.35.0 lean research/TGR-RAMANUJAN-REAL-02/SchurKreissEarlyExit.lean
python experiments/tgr_schur_tempered_train.py
python experiments/tgr_real_cover_sieve.py --synthetic-only
python -m pytest -v research/TGR-RAMANUJAN-REAL-02/test_tgr_ramanujan_real_02.py
```

To replay Benchmark 2 against local archived dev captures (read-only), pass `--nb43-npz`, `--basil-npz`, and `--basil-jsonl` (or set `TGR_NB43_DEV_NPZ`, `TGR_BASIL_DEV_NPZ`, `TGR_BASIL_DEV_JSONL`). Full machine-verified outputs and SHA-256 digests are recorded in [receipt.json](receipt.json).

**Honest limitations & open gates**:
1. Benchmark 1 trains small (`d = 12`, `175–252` parameter) synthetic recurrent cores on CPU, not multi-billion-parameter pretrained transformers; transferring Henrici/Schur regularization into full transformer fine-tuning requires separate GPU/NPU qualification.
2. Benchmark 2's `Basil-1B` dev split has only `72` total trajectories (`48` train / `24` eval), so fine-level `K₂ = 16` counts per state are sparse (`1–3` eval trajectories per leaf) and `prefill_mean` shows sample-size variance at `v3→v4`; `Nanbeige4.3-3B` (`240` train / `160` eval) has much stronger statistical support.
3. Neither real model is an exact finite Galois covering tower: both reject exact time-homogeneous shared-codebook equivariance and both carry nonzero stochastic fiber leak; the operational value of the sieve is **architectural boundary diagnosis** (localizing `InterLoopRMSNorm` and prelude/coda walls) rather than exact lossless symbolic compilation of pretrained 1B–3B weights.
4. No sealed-reserve splits, QPU circuits, or discrete GPU workloads were touched in this study.
