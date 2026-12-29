# TGR-RAMANUJAN-COVER-01: Ramanujan–Selberg temperedness, vanishing-quadratic diffusion, and covering-tower quotient lifting

Status: LEAN_4_35_FORMAL_PASS; SYNTHETIC_RAMANUJAN_AND_NONNORMAL_CPU_PASS; OPAQUE_COVERING_TOWER_CPU_PASS; REAL_MODEL_AND_QPU_UNQUALIFIED.

Parent `6cb1be8aea40753de4fce61f719badb4e25fd581`. Public synthetic research, CPU only (0 MiB GPU VRAM). No external checkpoints, weights, credentials, protected cohorts, or accelerator jobs.

## 1. Mathematical grounding and transfer into TranscendgramReals

This track connects four formal pillars of `constantterm/gln` directly to the spectral forecasting (`TGR-FOURIER-LOOP-01`, `TGR-SPECTRAL-JEPA-01`) and reversible latent-factor (`TGR-LATENT-FACTOR-01`, `TGR-RELATION-SIEVE-01`) studies in `TranscendgramReals`:

1. **Ramanujan–Selberg temperedness** (`Results.ramanujan_selberg`, `Results/Main.lean:127-130`; `Results.arthurForm`, `Results.genericTempered`, `Results/Beyond.lean:9-15`; `MainClauses.ArithmeticGeometry.Congruence.Hyperbolic.real`, `SelbergBoundClassicalForms`):
   - At unramified finite places, Satake parameters satisfy unit-circle temperedness `‖g_i‖ = 1`. For a `d`-regular Cayley/Hecke adjacency operator (`d = p + 1 ≥ 2`), this is equivalent to nonpositivity of the Satake quadratic discriminant `λ² - 4(d - 1) ≤ 0`, yielding the exact normalized spectral gap identity `d² - 4(d - 1) = (d - 2)²` and strict mixing contraction for `d ≥ 3`.
   - At archimedean real places, the Selberg `1/4` threshold `λ₁ ≥ 1/4` is equivalent to nonpositivity of the Laplace discriminant `1 - 4λ₁ ≤ 0`, placing `s(1 - s) = λ₁` on the tempered critical line `Re(s) = 1/2`, with equality `λ₁ = 1/4` marking the Artin boundary (`Results.eigenvalue_one_quarter_implies_artin`, `Results/Main.lean:152-155`).
2. **Vanishing quadratic diffusion vs non-normal transients** (`Results.cusp_forms_are_covers`, `Results/Main.lean:122-125`; `FiniteCoverTheory.Main.coversHaveVanishingQuadraticPart`, `GaussianModel/FiniteCovers/MainTheoremPart01.lean:25`; `FiniteCoverTheory.Plane.noDiffusion`, `GaussianModel/FiniteCovers/Diffusion/Main.lean:13`; `QuaternionForms.Sig.HasFormula`, `GaussianModel/Signature.lean:138-148`):
   - A purely tempered normal operator has vanishing quadratic energy drift (`δ = c² + s² - r² = 0`) and monotone contraction without overshoot (`‖M^t‖₂ ≤ ρ^t`).
   - By contrast, eigenvalue temperedness alone does **not** certify finite-horizon trajectories when the evolution operator is non-normal: an isospectral Jordan shear `[[p, η], [0, p]]` has identical eigenvalues yet injects polynomial/quadratic transient energy growth (`1 + t²η²` on unit spectrum; transient overshoot `‖M^t‖₂ ≫ 1` even when `ρ = |p/q| < 1`).
3. **Covering-tower quotient lifting for reversible latent factors** (`MainClauses.AnabelianReciprocity.Tower.{derived, Extension, Extension.Surjection, Level, Lift, Lift.Isomorphic, MetabelianTheorem, LiftingTheorem, Chain, Chain.Cone, LimitTheorem}`, `AnabelianGeometry/CoveringTowers/Statement.lean`):
   - `TGR-LATENT-FACTOR-01` and `TGR-RELATION-SIEVE-01` extract a minimal reversible observable quotient `S_0` from a deterministic or relational finite transition system.
   - Lifting through a tower of surjective equivariant reversible covers `... → S_{k+1} → S_k → ... → S_0` preserves word equivariance inductively, determines compatible lifts uniquely up to a unique deck automorphism (`DeckAut`) on connected regular (Galois) covers, and lifts every level-`k` observable through level `k + m` with zero extra transient delay and exact deck invariance.

## 2. Lean 4.35.0 formal verification

File: [RamanujanCover.lean](RamanujanCover.lean) (standalone `Init`-only Lean 4; zero Mathlib download required).

- **Compiler**: `Lean (version 4.35.0, x86_64-w64-windows-gnu, commit eb6cafb7290e8bd5f2937522d8d804f58f02bafc, Release)`
- **Verification**: `elan run leanprover/lean4:v4.35.0 lean research/TGR-RAMANUJAN-COVER-01/RamanujanCover.lean` exits `0` with zero errors, zero warnings, zero `sorry`, zero `admit`, and zero custom `axiom` declarations.
- **Theorem inventory**: **52 public theorems** (+ 6 private helper lemmas = 58 total):
  - **Part A1 (12 public theorems)**: `ramanujan_iff_satake_disc_nonpos`, `ramanujan_gap_identity`, `ramanujan_strict_contraction_factor`, `ramanujan_cycle_boundary`, `ramanujan_normalized_gap_sq`, `ramanujan_strict_sub_degree`, `ramanujan_tempered_mixing_decay`, `ramanujan_strict_energy_decay`, `selberg_quarter_iff_disc_nonpos`, `selberg_exceptional_param_identity`, `selberg_critical_line_iff_quarter`, `ramanujan_laplacian_strict_bounds`.
  - **Part A2 (12 public theorems)**: `Vec2.normSq_nonneg`, `rot2_normSq_exact`, `rot2_iter_normSq`, `vanishing_quadratic_diffusion_iff_isometric`, `tempered_rotation_iter_preserves_norm`, `normal_contraction_no_overshoot`, `quadratic_diffusion_strict_escape`, `jordan_unit_iter_exact`, `jordan_unit_quadratic_energy_growth`, `jordan_scaled_iter_e2`, `nonnormal_contracting_transient_overshoot`, `nonnormal_transient_overshoot_witness`.
  - **Part B1 (23 public theorems)**: `RevSystem.runWord_{nil,cons,append,left_inv,right_inv}`, `CoverLift.{inv_equivariant,runWord_equivariant,comp_proj,comp_assoc_proj}`, `CoveringTower.projUp_runWord_equivariant`, `TowerCone.compatible_projUp`, `DeckAut.runWord_equivariant`, `cover_map_determined_on_orbit`, `deck_aut_free_of_connected`, `deck_aut_unique_of_connected`, `deck_aut_exists_unique_on_fiber`, `cover_iso_unique_up_to_deck_aut`, `observable_factors_lifts_losslessly`, `tower_observable_lifts_losslessly`, `factored_observable_deck_invariant`, `iterFn_succ_eq`, `iterFn_retraction_equivariant`, `eventual_retraction_lifts_zero_extra_delay`.
  - **Part B2 (5 public theorems — concrete 3-level metabelian tower `M₁₆ = ℤ/4ℤ ⋊ ℤ/4ℤ → ℤ/2ℤ × ℤ/4ℤ → ℤ/4ℤ`)**: `m16_nonabelian`, `sysM16_connected`, `liftM16ToCyc4_regular`, `m16_cyclic_observable_lossless`, `m16_cover_iso_unique_up_to_deck`.
- **Axiom audit (`#print axioms` on all 52 public theorems)**:
  - **25 theorems** depend on **no axioms** (including all 23 abstract Part B1 covering-tower, deck-automorphism, and lossless-observable-lifting theorems, plus `ramanujan_cycle_boundary` and `nonnormal_transient_overshoot_witness`).
  - **1 theorem** (`m16_nonabelian`) depends only on `[propext]`.
  - **18 theorems** depend only on `[propext, Quot.sound]`.
  - **8 theorems** depend only on `[propext, Classical.choice, Quot.sound]`.
  - Zero `sorryAx`, zero `Lean.ofReduceBool`, zero custom axioms.

## 3. Benchmark 1: Ramanujan expanders, non-normal transients, and selective endpoint forecasting

Executable reference: [ramanujan_cover_sieve.js](../../experiments/ramanujan_cover_sieve.js) (zero-dependency Node.js); deterministic output receipt: [receipt.json](receipt.json) (**179,223 assertions passed**).

### 3.1 Exact spectral audit of explicit Ramanujan, random regular, and bottleneck graphs

Every adjacency matrix is verified symmetric, simple (`0/1`, zero diagonal), exactly `d`-regular, and spectrally decomposed by cyclic Jacobi eigendecomposition with trace, Frobenius (`∑ λᵢ² = n·d`), and relative eigenvector residual `< 10⁻¹³`:

| Graph | Family | `n` | `d` | Bipartite | `λ_max,nt` | `2√(d-1)` | Ratio | Norm. gap `1-λ/d` | Ramanujan? |
|---|---|---:|---:|---|---:|---:|---:|---:|---|
| `Petersen` | Ramanujan Schreier | 10 | 3 | no | 2.000000 | 2.828427 | 0.7071 | 0.3333 | PASS |
| `Heawood` | Ramanujan `PG(2,2)` | 14 | 3 | yes | 1.414214 | 2.828427 | 0.5000 | 0.5286 | PASS |
| `Paley(13)` | Ramanujan Cayley | 13 | 6 | no | 2.302776 | 4.472136 | 0.5149 | 0.6162 | PASS |
| `Paley(17)` | Ramanujan Cayley | 17 | 8 | no | 2.561553 | 5.291503 | 0.4841 | 0.6798 | PASS |
| `Paley(29)` | Ramanujan Cayley | 29 | 14 | no | 3.192582 | 7.211103 | 0.4427 | 0.7720 | PASS |
| `LPS(13,5)` | Ramanujan LPS on `PGL₂(𝔽₅)` | 120 | 14 | yes | 4.000000 | 7.211103 | 0.5547 | 0.7143 | PASS |
| `RandomReg(10,3,s7101)` | Random `d`-regular | 10 | 3 | no | 2.456193 | 2.828427 | 0.8684 | 0.1813 | PASS (near-Ram.) |
| `RandomReg(13,6,s7102)` | Random `d`-regular | 13 | 6 | no | 3.649274 | 4.472136 | 0.8160 | 0.3918 | PASS (near-Ram.) |
| `RandomReg(17,8,s7103)` | Random `d`-regular | 17 | 8 | no | 4.040806 | 5.291503 | 0.7636 | 0.4949 | PASS (near-Ram.) |
| `RandomReg(29,14,s7104)` | Random `d`-regular | 29 | 14 | no | 5.126018 | 7.211103 | 0.7109 | 0.6339 | PASS (near-Ram.) |
| `Bottleneck(14,6)` | Untempered 2-clique bridge | 14 | 6 | no | 5.531129 | 4.472136 | 1.2368 | 0.0781 | FAIL (violates) |
| `Bottleneck(18,8)` | Untempered 2-clique bridge | 18 | 8 | no | 7.623475 | 5.291503 | 1.4407 | 0.0471 | FAIL (violates) |
| `Bottleneck(30,14)` | Untempered 2-clique bridge | 30 | 14 | no | 13.761356 | 7.211103 | 1.9084 | 0.0170 | FAIL (violates) |

Notes:
- All `Paley(q)` eigenvalues match the exact Gauss-sum closed form `(√q + 1)/2` and `LPS(13,5)` matches exact nontrivial spectral radius `4` (independently cross-checked via NumPy `eigvalsh`).
- Consistent with Friedman's theorem, small sampled random `d`-regular graphs frequently satisfy the Ramanujan bound themselves, though with strictly smaller normalized spectral gaps than the algebraic Paley/LPS expanders (`0.4949` vs `0.6798` at `n=17, d=8`; `0.3918` vs `0.6162` at `n=13, d=6`).

### 3.2 Isospectral non-normal Jordan overshoot & selective endpoint forecasting (`H = 8`, `N = 256`)

Restricting `P = (1/d)A` to the mean-zero subspace `1^⊥`, we compare normal Ramanujan cores against **isospectral** upper-bidiagonal Jordan perturbations (`η ∈ {0.8, 2.0}`, identical eigenvalues to machine precision), matched random regular cores, and untempered bottleneck controls at cut depth `t_cut = 1` forecasting `H = 8`:

| Panel / Arm | `ρ(M)` | Peak `‖M^t‖₂` (step) | `t_mix(10⁻²)` | `t_mix(10⁻³)` | Ram. cert cov. (`cut_1`) | Ram. cert errors (`cut_1`) | Naive eig. bound violations (`cut_1`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Paley(13)_normal` | 0.3838 | 0.3838 (t=1) | 5 | 8 | 94.92% | **0** | **0** |
| `Paley(13)_jordan_eta0.8` | 0.3838 | 1.9573 (t=6) | 21 | 24 | 78.13% | 1 | 190/256 |
| `Paley(13)_jordan_eta2.0` | 0.3838 | 2704.59 (t=11) | >24 | >24 | 40.23% | 16 | 192/256 |
| `RandomReg(13,6)_normal` | 0.6082 | 0.6082 (t=1) | 10 | 14 | 89.84% | **0** | **0** |
| `Bottleneck(14,6)_untempered` | 0.9219 | 0.9219 (t=1) | >24 | >24 | 85.16%* | 6* | 0 (28.13% sound cov.) |
| `Paley(17)_normal` | 0.3202 | 0.3202 (t=1) | 5 | 7 | 100.00% | **0** | **0** |
| `Paley(17)_jordan_eta0.8` | 0.3202 | 1.7953 (t=8) | 22 | >24 | 87.89% | 14 | 192/256 |
| `Paley(17)_jordan_eta2.0` | 0.3202 | 43151.22 (t=15) | >24 | >24 | 71.09% | 50 | 192/256 |
| `RandomReg(17,8)_normal` | 0.5051 | 0.5051 (t=1) | 7 | 11 | 97.66% | **0** | **0** |
| `Bottleneck(18,8)_untempered` | 0.9529 | 0.9529 (t=1) | >24 | >24 | 95.31%* | 36* | 0 (26.56% sound cov.) |

`*` For `Bottleneck`, applying the Ramanujan bound is invalid because `ρ > 2√(d-1)/d`; it causes `147/256` (`d=6`) and `186/256` (`d=8`) bound violations and `6` / `36` certified errors, whereas using the bottleneck's true normal spectral radius `ρ` restores `0` errors at the cost of collapsing early-exit coverage from `94.9%–100%` down to `26.6%–28.1%`.

Key empirical finding: **both** conditions proved in `RamanujanCover.lean` are necessary for sound high-coverage early exit — spectral temperedness (`λ ≤ 2√(d-1)`) controls asymptotic mixing depth and certified coverage, while normality / vanishing quadratic transient prevents isospectral Jordan overshoot (`‖M^t‖₂` reaching `43,151.22` at `t = 15` despite `ρ = 0.3202`!).

## 4. Benchmark 2: Covering-tower lifting of reversible latent quotients

Three non-abelian 3-level finite covering towers (`S_2 → S_1 → S_0`) are wrapped in independently seeded opaque random state relabellings (matching `TGR-LATENT-FACTOR-01`). All quotient extractions, equivariance checks, and exhaustive deck-automorphism enumerations operate solely on the opaque transition tables:

| Tower | Structure `S_2 → S_1 → S_0` | Sizes | Blind extracted `|S_0|` (bits) | `|Deck(S_2/S_1)|`, `|Deck(S_2/S_0)|` | Fiber-pair uniqueness | Exhaustive len-4 endpoints | `10¹²`-step endpoints | Deck invariance | Fault control |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `M16_metabelian_Z4xZ4` | `ℤ/4⋊ℤ/4 → ℤ/2×ℤ/4 → ℤ/4` | 16→8→4 | 4 (4.00→2.00) | 2, 4 | 96/96 | 10,000/10,000 | 1,024/1,024 | 4,096/4,096 | Rejected (`Deck: 4→1`) |
| `F20_frobenius_Z5xZ4` | `ℤ/5⋊ℤ/4 → ℤ/4 → ℤ/2` | 20→4→2 | 2 (4.32→1.00) | 5, 10 | 300/300 | 5,120/5,120 | 1,280/1,280 | 12,800/12,800 | Rejected (`Deck: 10→1`) |
| `D28_dihedral_tower` | `D₂₈ → D₁₄ → ℤ/2` | 28→14→2 | 2 (4.81→1.00) | 2, 14 | 448/448 | 7,168/7,168 | 1,792/1,792 | 25,088/25,088 | Rejected (`Deck: 14→1`) |

- Every tower is verified non-abelian at `S_2`, word-connected, and regular (Galois): the deck group extracted blindly from opaque tables has exact order equal to the fiber degree, acts freely (only the identity fixes any state), and acts sharply transitively on every fiber pair (844/844 unique deck checks across all three towers).
- Total exact endpoint agreements: **22,288 / 22,288** across all exhaustive length-4 words, **4,096 / 4,096** across `10¹²`-step binary-powered long words, and **41,984 / 41,984** deck-automorphism invariance checks.
- Reversible negative control: swapping a single pair of transitions in `S_2` across distinct `S_0` fibers preserves bijectivity of every generator while breaking equivariance; the verifier rejects all three faulty covers and observes immediate collapse of the deck group to trivial order `1`.

## 5. Replay, cross-verification, and honest limitations

From repository root (zero external dependencies beyond Node.js and Lean 4.35.0):

```bash
elan run leanprover/lean4:v4.35.0 lean research/TGR-RAMANUJAN-COVER-01/RamanujanCover.lean
node experiments/ramanujan_cover_sieve.js --output research/TGR-RAMANUJAN-COVER-01/receipt.json
```

- Two independent CPU executions of `experiments/ramanujan_cover_sieve.js` (~0.53 s each, Node.js `v22.24.0`) produce bit-identical `receipt.json` with SHA-256 `AFCD2AC4BEE0531D900D601CD5B07D1AC59FBF2A9910F8D11DA925733015DDB0` and `179,223` passed assertions.
- An independent Python/NumPy (`2.5.4`) cross-check verified `Paley(13/17/29)` and `LPS(13,5)` (`λ_max,nt = 4.000000`) via `numpy.linalg.eigvalsh` and `Paley(17)_jordan_eta2.0` (`max ‖M^t‖₂ = 43151.216928`) via `numpy.linalg.svd`.

**Scope and open gates**:
- All graphs, linear tied cores, and 3-level finite covering towers here are **synthetic finite CPU fixtures**; `10¹²`-step checks use exact permutation binary powering, not unrolled neural recurrence.
- No trained neural network, pretrained transformer, continuous nonlinear invariant tube, native circuit transpilation, or physical QPU/GPU qualification is claimed. Those gates remain open and directly motivate combining the `TGR-CREAL-INTERPRETER-01` interval verifier with normality/pseudospectral bounds (`‖M^t‖₂`) and covering-tower factorization on actual trained tied-attention weights.
