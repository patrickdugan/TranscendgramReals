# TGR-RAMANUJAN-REAL-02 Verdict

**Overall Verdict**: `QUALIFIED_FORMAL_AND_CPU_BENCHMARK_PASS` (with explicit negative/trade-off results preserved).

## 1. Gate-by-Gate Outcome

| Deliverable / Gate | Status | Verified Evidence |
|---|---|---|
| **Lean 4.35.0 Formalization** (`SchurKreissEarlyExit.lean`) | **PASS** | `59` public theorems (`75` total), `Init`-only, `set_option autoImplicit false`, `0` errors, `0` warnings, `0` `sorry`/`admit`, `0` custom axioms (`#print axioms`: `4` none, `8` `propext`, `41` `propext+Quot.sound`, `6` `propext+Classical.choice+Quot.sound`). |
| **Benchmark 1: 4-Arm Tied-Core Training & Certified Early Exit** | **PASS (with honest trade-off)** | Across `2` tasks × `4` arms × `3` seeds (`24` models, `1,536` held-out tests/arm): unconstrained linear (`ρ=0.856`, `Δ_F=1.350`) suffers **12 naive mismatches / 1,861 violations**; spectral-only nonlinear (`ρ=0.900`, `Δ_F=1.488`) suffers **1 mismatch / 57 violations**. Shear-corrected Schur/Kreiss gate achieves **0 errors / 0 violations across all 24 models**. Henrici regularization (`arm_schur_normal_reg`) cuts `Δ_F` `3.9×` and lifts nonlinear certified steps saved `37.5% → 59.0%` at a **`-1.43 pp`** accuracy cost; Cayley orth (`Δ_F=0`) achieves `0` naive & shear errors and `42.0%` linear steps saved (top accuracy `99.41%` among constrained linear arms) at **`-2.73 pp`** nonlinear accuracy cost. |
| **Benchmark 2: Real Dev Covering-Tower Sieve (`Nanbeige4.3-3B` & `Basil-1B`)** | **PASS (wall localized; exact real Galois cover REJECTED)** | Calibration controls pass (`1.000` exact cover; `v2→v3` wall localized to `0.263` eq20 / `1.000` fTV). On real `Nanbeige4.3-3B` dev (`240/160` root-split, `per_visit_tree_vq`), `v2→v3` (`InterLoopRMSNorm`) causes the global minimum in covering equivariance (`0.688` vs `0.859` within-pass, `-17.1 pp`), `2.02×` metric defect spike (`0.147` vs `0.073`), and total deck-flip collapse (`0.000`). On real `Basil-1B` dev (`48/24` domain-stratified), the smooth tied loop `v1..v4` achieves `0.958` mean equivariance (`1.000` at `v3→v4`), while equivariance breaks at the prelude (`v0→v1`, `0.750`) and coda (`v4→v5`, `0.833`) boundaries. All multi-step rollouts strictly obey Lean's `approx_cover_telescoping_wall_bound`. |
| **Governance & Test Suite** | **PASS** | `0 MiB` GPU VRAM, `$0` paid compute, `0` sealed-reserve reads, `6/6` pytest tests PASS, zero leaked local paths/tokens across all committed files. |

## 2. What Is Claimed vs Not Claimed

- **Claimed & Verified**:
  1. Exact algebraic proof in Lean 4.35.0 that spectral contraction `ρ < 1` alone is unsound for residual-based early exit under any nonzero Jordan shear, while incorporating Schur off-diagonal norm `η` yields the tight-up-to-`√2` certified bound `(ρ/(1-ρ) + η/(1-ρ)²) δ`.
  2. Training-time Henrici commutator regularization (`‖WᵀW - WWᵀ‖_F²`) or Cayley orthogonality unlocks `42%–59%` zero-error deterministic early-exit step savings on nonlinear `tanh` tied cores where unconstrained spectral bounds previously gave low/zero coverage (`TGR-FOURIER-LOOP-01`).
  3. Real pretrained looped transformers (`Nanbeige4.3-3B`, `Basil-1B`) do **not** obey exact global time-homogeneous Galois covering towers, yet hierarchical per-visit covering-tower sieves cleanly localize the exact architectural equivariance walls (`InterLoopRMSNorm` `v2→v3` in `Nanbeige4.3-3B`; prelude/coda `v0→v1`, `v4→v5` in `Basil-1B`).
- **Explicitly NOT Claimed**:
  1. No lossless symbolic compilation of 1B–3B pretrained transformers.
  2. No sealed-cohort generalization, GPU/NPU training speedup, or QPU qualification.
