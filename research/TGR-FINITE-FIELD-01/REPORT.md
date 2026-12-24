# TGR-FINITE-FIELD-01: Certified Algebraic Operator Decomposition for ML

**Verdict: `HOLD` for ML integration, real-valued optimizers, and full-paper formalization.**
**`CONDITIONAL GO` (noncryptographic educational & symbolic tooling only) for the unconditional zero-trust verifier, benchmark fixtures, and 6 kernel-checked Lean 4.36.0 lemmas.**

| Field | Value |
|---|---|
| Base commit (`TranscendgramReals`) | `6cb1be8aea40753de4fce61f719badb4e25fd581` (`origin/main`) |
| Pinned `Polynomial-Field-Factor` | [`2d5661e4e0a50715e085b4b4a6873550b87c4952`](https://github.com/xuda-ye-math/Polynomial-Field-Factor/tree/2d5661e4e0a50715e085b4b4a6873550b87c4952) |
| Pinned `ATG-34.md` (contrast only) | [`6b2c88af77fcff872c323feb3ee07326026220f2`](https://github.com/patrickdugan/TranscendgramReals/blob/6b2c88af77fcff872c323feb3ee07326026220f2/research/dg-atg-rl/ATG-34.md) |
| Compute / Scope | CPU-only (Python `3.12.10`, SymPy `1.14.0`, NumPy `2.5.4`), `0` GPU hours, `0` QPU seconds; noncryptographic educational/symbolic workloads only |
| Lean verification | Lean `4.36.0` + Mathlib `v4.36.0` (`fc4f59e`), 6/6 theorems, `0` errors, `0` warnings, `0` `sorry`, standard axioms only |
| Automated checks | `pytest`: `6 passed in 1.68s`; `12/12` operators cross-verified across all baselines; `0/24` false accepts on tampered controls |

---

## Executive Summary

Ye & Zhang (December 2026) present a 192-page research draft proving a conditional deterministic polynomial-time algorithm for factoring dense univariate polynomials over finite fields $\mathbb{F}_{p^e}$. We mapped its assumptions, dependency graph, and complexity bounds ([`THEORY_MAP.md`](THEORY_MAP.md)), formalized its smallest operator-relevant unconditional core in Lean 4 ([`lean/TgrFiniteField01.lean`](lean/TgrFiniteField01.lean)), built a CPU-only structured operator study and zero-trust certificate verifier ([`src/`](src/)), and generated a benign synthetic educational benchmark with held-out polynomial families and tampered negative controls ([`fixtures/`](fixtures/)).

**Bottom line:** Deterministic finite-field polynomial factorization **does not transfer** to real tensor SVD, Muon/ATG-34, or BPD, and it is **unnecessary** even for certified exact discrete operator decomposition — because a practical Las Vegas factorizer (Cantor–Zassenhaus, $\widetilde O(d^2)$) paired with a deterministic zero-trust verifier (multiplication + Bézout + Rabin irreducibility) achieves identical exact certification without `as::RH`, without cyclic covers, and without the $d^{6.1}$–$d^{6.77}$ asymptotic cost. Keep ML integration on **`HOLD`** unless a concrete learned model family is explicitly linear over $\mathbb{F}_q$.

---

## 1. Paper Audit: Assumptions, Dependencies, and Complexity Bounds

Full module-by-module mapping is in [`THEORY_MAP.md`](THEORY_MAP.md). Key verified facts at commit `2d5661e4e0a50715e085b4b4a6873550b87c4952`:

- **Artifact status:** 19 LaTeX sections (`14,513` lines, 192-page PDF), `134` pseudo-proof Markdown modules, `401` unique tagged statements (`92` definitions, `261` lemmas, `45` propositions, `2` assumptions, `1` theorem). **Zero** formal proof files (`.lean`, `.v`, `.thy`, `.agda`) exist in the repository; formalization is explicitly on hold. **`thm::factorization` remains unproved and conditional.**
- **Assumption 1 (`as::RH`):** Riemann hypothesis for the Dedekind zeta functions of $\mathbb{Q}(\zeta_\ell, p^{1/\ell})$ ($\ell \le r$ odd prime, $\ell \ne p$) and, for odd $p$, $\mathbb{Q}(i, \sqrt{p})$. Enters **only** through `1_arithmetic/6_fields.md` (`lem::periods` / `lem::field_table`) via Grenié & Molteni's (2020) conditional prime-ideal bound. Does **not** enter `1_arithmetic/3_reduction.md` (`lem::queries`, `lem::enumeration`).
- **Assumption 2 (`as::multiplication`):** Uniform constructive bilinear matrix multiplication at exponent $9/4 < \omega \le 3$ over $\mathbb{F}_p$ and all commutative $\mathbb{F}_p$-algebras by scalar extension. Unconditionally satisfied at $\omega = 3$ (ordinary triple loop).
- **Complexity bound (`thm::factorization`):**
  $$\widetilde O_{\omega,\varepsilon}\!\Bigl((d^4 + r^{\alpha(\omega)+\varepsilon}) e M + \bigl(r^{6+\varepsilon} e^{1+\varepsilon} + (de)^{1+\varepsilon}\bigr) M^2\Bigr), \quad \alpha(\omega) = \frac{61}{10} + \frac{102}{115}\Bigl(\omega - \frac{9}{4}\Bigr).$$
  - At $\omega = 3$ (unconditional): $\alpha(3) = 778/115 \approx 6.765217$.
  - At Strassen ($\omega = \log_2 7 \approx 2.807355$): $\alpha \approx 6.594350$.
  - At $\omega \to 9/4^+$ (reference endpoint, below best known $\omega \approx 2.3716$): $\alpha \to 61/10 = 6.1$.
  - When $q \le C d^3$, `lem::enumeration` bypasses `as::RH` and Chapters 2–28 entirely, answering all split queries in $\widetilde O(d^4 e M)$ bits via brute-force enumeration of $F$.
- **Why full formalization is unwarranted:** Chapters 6–27 comprise `95` modules (`258` statements, `9,481` LaTeX lines) solely to exclude combinatorial cases on ordered 4-tuples of roots for the large-field deterministic bound. None of that is required to certify outputs or decompose small discrete operators.

### Smallest Independently Formalizable Core (`lean/TgrFiniteField01.lean`)

Verified with Lean `4.36.0` and Mathlib `v4.36.0` (rev `fc4f59e577feb1a4956671bc04ac18aaaf8cd842`), **zero `sorry`, zero warnings, zero custom axioms**:

| Theorem | Role | Axioms (`#print axioms`) |
|---|---|---|
| `nilpotent_fixed_eq_zero` | `lem::queries` Step 1 core: $q \ge 2$, nilpotent $n$, $n^q = n \implies n = 0$ | `[propext]` |
| `fixed_poly_mod_irred_pow_const` | `lem::queries` Step 1 local factor: over finite field $F$ ($\lvert F\rvert = q$), irreducible $P$, $P^a \mid f^q - f \implies \exists c \in F,\, P^a \mid f - c$ | `[propext, Classical.choice, Quot.sound]` |
| `coprime_separator_of_distinct_scalars` | `lem::queries` Step 2: $c_1 \ne c_2$, $Q^b \mid z - c_2 \implies \mathrm{IsCoprime}(Q^b, z - c_1)$ | `[propext, Classical.choice, Quot.sound]` |
| `coprime_factor_operator_split` | Characteristic-free operator CRT splitting from Bézout $su + tv = 1$ and $(uv)(A) = 0$: complementary orthogonal commuting idempotents, $M = \ker u(A) \oplus \ker v(A)$, $A = A E_1 + A E_2$ | `[propext, Classical.choice, Quot.sound]` |
| `coprime_powers_of_bezout` | Pairwise Bézout witnesses on distinct factors imply $\mathrm{IsCoprime}(P^a, Q^b)$ | `[propext, Classical.choice, Quot.sound]` |
| `minpoly_eq_irred_pow_of_bounds` | Soundness of `verify.py`: monic irreducible $P$, $P(B)^a = 0$, $P(B)^{a-1} \ne 0 \implies \mathrm{minpoly}_F(B) = P^a$ | `[propext, Classical.choice, Quot.sound]` |

`thm::factorization` is **not** stated as an axiom or `sorry` in the Lean file.

---

## 2. CPU-Only Toy Study: Structured Finite-Field Linear Operators

We implemented exact arithmetic over $\mathbb{F}_p$ and $\mathbb{F}_{p^e} = \mathbb{F}_p[Z]/(b)$ ([`src/ff.py`](src/ff.py)), univariate polynomial factorization ([`src/poly.py`](src/poly.py)), structured operators and CRT primary decomposition ([`src/operators.py`](src/operators.py)), and a **zero-trust verifier** ([`src/verify.py`](src/verify.py)) that imports **zero** factorization routines.

Baselines compared on 12 operators (`circulant`, `skew_circulant`, `lfsr_companion`, `linear_ca_r90`, `linear_ca_r150_periodic`, `conjugated_structured`, and two `random_dense_control` operators):
- `yz_queries`: exact implementation of Ye–Zhang `lem::queries` + `lem::enumeration` (fixed algebra of $z \mapsto z^q$ on $F[X]/(G)$ *before* squarefree decomposition, minimal-polynomial splitting via enumeration, and $p^j$-exponent contraction at leaves).
- `berlekamp`: deterministic Berlekamp over arbitrary $\mathbb{F}_{p^e}$.
- `cz`: Cantor–Zassenhaus (Las Vegas, seeded) over arbitrary $\mathbb{F}_{p^e}$ (including char-2 trace splitting).
- `sympy_gf_{factor,berlekamp,zassenhaus,shoup}`: SymPy `1.14.0` `galoistools` baselines (**prime fields $\mathbb{F}_p$ only**; SymPy raises `DomainError` on algebraic extensions over $\mathrm{GF}(p)$).

### Decomposition Time, Certificate Size, and Verification Cost (from [`fixtures/receipt.json`](fixtures/receipt.json))

All `12 × (7 for F_p, 3 for F_{p^e})` runs agreed identically on factors and multiplicities and passed zero-trust verification. Every `yz_queries` run satisfied $\sum n_i \le 2(s - 1)$.

| Operator | Field | $n$ | $\deg m_A$ | $s$ (block dims) | Poly factor ms (`yz`/`b`/`cz`/`sy_f`) | Poly verify ms (`yz`) | Op decomp ms (`yz`/`b`/`cz`/`sy_f`) | Op verify ms (`yz`, w/ idem) | Cert bytes (no idem / w/ idem) | YZ $\sum n_i \le 2(s-1)$ |
|---|---|---:|---:|---:|---|---|---|---|---:|---:|
| `circulant_gf5_n8` | $\mathbb{F}_5$ | 8 | 8 | 6 `[1,1,1,1,2,2]` | 0.98 / 1.25 / 0.73 / 0.58 | 0.37 | 6.53 / 6.33 / 6.40 / 6.41 | 8.90 | 1,782 / 2,674 | `8 <= 10` |
| `circulant_gf7_n12` | $\mathbb{F}_7$ | 12 | 9 | 7 `[1,1,1,1,2,4,2]` | 1.60 / 2.65 / 3.59 / 0.90 | 0.51 | 49.53 / 38.14 / 34.00 / 37.86 | 42.20 | 2,642 / 4,856 | `8 <= 12` |
| `skew_circ_gf13_n12` | $\mathbb{F}_{13}$ | 12 | 12 | 1 `[12]` | 0.23 / 0.25 / 0.39 / 0.56 | 0.99 | 1.48 / 2.70 / 1.81 / 2.88 | 28.91 | 1,585 / 1,915 | `0 <= 0` |
| `lfsr_insep_gf2_n10` | $\mathbb{F}_2$ | 10 | 10 | 2 `[4,6]` | 0.57 / 0.27 / 0.14 / 0.13 | 0.19 | 3.27 / 2.61 / 2.69 / 3.17 | 2.76 | 1,226 / 1,686 | `2 <= 2` |
| `ca_rule90_gf2_n12` | $\mathbb{F}_2$ | 12 | 12 | 1 `[12]` | 0.59 / 0.29 / 0.32 / 0.28 | 0.37 | 3.73 / 2.55 / 1.63 / 2.10 | 9.22 | 1,570 / 1,900 | `0 <= 0` |
| `ca_rule150p_gf2_n12` | $\mathbb{F}_2$ | 12 | 6 | 2 `[8,4]` | 0.24 / 0.11 / 0.08 / 0.08 | 0.06 | 8.62 / 13.08 / 10.48 / 8.92 | 7.11 | 1,541 / 2,185 | `2 <= 2` |
| `conj_blocks_gf9_n6` | $\mathbb{F}_{3^2}$ | 6 | 6 | 3 `[2,3,1]` | 4.94 / 1.56 / 1.32 / n/a | 0.52 | 27.41 / 48.43 / 39.08 / n/a | 43.24 | 1,521 / 2,227 | `3 <= 4` |
| `circulant_gf4_n9` | $\mathbb{F}_{2^2}$ | 9 | 9 | 5 `[1,1,1,3,3]` | 3.43 / 2.60 / 2.46 / n/a | 1.61 | 44.40 / 21.79 / 28.82 / n/a | 48.65 | 3,099 / 5,645 | `6 <= 8` |
| `conj_blocks_gf7_n12` | $\mathbb{F}_7$ | 12 | 10 | 5 `[3,3,1,2,3]` | 3.98 / 1.59 / 0.80 / 1.68 | 1.01 | 52.14 / 54.83 / 64.28 / 51.06 | 37.77 | 2,120 / 3,706 | `7 <= 8` |
| `random_dense_gf13_n12` | $\mathbb{F}_{13}$ | 12 | 12 | 3 `[1,3,8]` | 3.33 / 11.19 / 5.44 / 2.16 | 12.40 | 128.88 / 73.63 / 59.72 / 65.31 | 68.26 | 1,929 / 2,983 | `3 <= 4` |
| `random_dense_gf3_n10` | $\mathbb{F}_3$ | 10 | 10 | 3 `[1,4,5]` | 2.22 / 2.63 / 1.25 / 0.78 | 0.89 | 24.24 / 14.17 / 16.13 / 18.80 | 25.23 | 1,428 / 2,110 | `4 <= 4` |
| `circulant_gf2_n15` | $\mathbb{F}_2$ | 15 | 15 | 5 `[1,2,4,4,4]` | 1.99 / 0.76 / 0.84 / 0.78 | 0.83 | 32.98 / 30.20 / 31.47 / 23.83 | 35.47 | 2,796 / 5,222 | `8 <= 8` |

**Empirical observations on cost:**
1. **Factoring is a minor share of operator decomposition.** On these small operators, Krylov minimal polynomial, CRT idempotents, nullspace basis, and matrix inversion dominate (`1.5–129 ms` total vs `0.08–4.94 ms` for polynomial factoring).
2. **Zero-trust deterministic verification is NOT automatically cheaper than factoring at small $n$:**
   - Polynomial verification was faster than `yz_queries` on 10/12 cases (`0.06–1.61 ms`), but slower on `skew_circ_gf13_n12` (`0.99` vs `0.23 ms`) and `random_dense_gf13_n12` (`12.40` vs `3.33 ms`) because Rabin's check computes $X^{q^d} \bmod P$ for high-degree irreducibles ($13^{12}$ and $13^8$).
   - Full deterministic operator verification (checking $U U^{-1} = I$, $U^{-1} U = I$, $A U = U D$, $P_i(B_i)^{a_i} = 0$, $P_i(B_i)^{a_i-1} \ne 0$, and explicit idempotent axioms $E_i^2 = E_i, E_i E_j = 0, A E_i = E_i A, \sum E_i = I$) runs $O(s n^3)$ matrix operations in pure Python and took `2.76–68.26 ms` (often comparable to or slower than decomposition itself, e.g., `28.91` vs `1.48 ms` on irreducible `skew_circ_gf13_n12`).
   - Explicit idempotents inflate certificate JSON size by `~1.2×–1.8×` (`O(s n^2)` storage) without adding soundness beyond `U`, `U_inv`, `B_i`, and Bézout witnesses.

### Downstream Powering Control: Does Factorization Beat Unfactored `m_A`?

Computing $A^k v$ at $k = 2^{20} + 17$ (1 query and 20 distinct queries, warmed up, median of 5 repeats). **All three methods produced identical exact vectors on all 12 operators.**

| Operator | $s$ (max block) | 1 query ms (`naive` / `unfactored m_A` / `factored CRT`) | 20 queries ms (`naive` / `unfactored m_A` / `factored CRT`) | `unfactored / factored` (20q) |
|---|---:|---|---|---:|
| `circulant_gf5_n8` | 6 (2) | 0.39 / 0.06 / 0.36 | 10.13 / 2.88 / 10.73 | **0.27× (hurts)** |
| `circulant_gf7_n12` | 7 (4) | 16.02 / 0.77 / 0.53 | 465.47 / 25.81 / 12.78 | 2.02× |
| `skew_circ_gf13_n12` | 1 (12) | 0.83 / 0.33 / 0.48 | 22.58 / 8.20 / 8.92 | **0.92× (hurts)** |
| `lfsr_insep_gf2_n10` | 2 (6) | 1.77 / 0.50 / 0.30 | 56.67 / 15.73 / 10.43 | 1.51× |
| `ca_rule90_gf2_n12` | 1 (12) | 1.41 / 0.86 / 0.67 | 44.11 / 16.75 / 27.82 | **0.60× (hurts)** |
| `ca_rule150p_gf2_n12` | 2 (8) | 3.23 / 0.39 / 0.16 | 96.62 / 13.07 / 4.79 | **2.73×** |
| `conj_blocks_gf9_n6` | 3 (3) | 29.97 / 10.68 / 4.67 | 732.86 / 228.71 / 61.55 | **3.72×** |
| `circulant_gf4_n9` | 5 (3) | 1.05 / 0.54 / 2.16 | 35.13 / 17.51 / 58.26 | **0.30× (hurts)** |
| `conj_blocks_gf7_n12` | 5 (3) | 22.35 / 3.47 / 1.15 | 781.02 / 90.35 / 38.13 | 2.37× |
| `random_dense_gf13_n12` | 3 (8) | 38.04 / 6.84 / 4.76 | 994.07 / 168.68 / 81.33 | 2.07× |
| `random_dense_gf3_n10` | 3 (5) | 16.08 / 3.89 / 1.46 | 249.82 / 63.19 / 32.55 | 1.94× |
| `circulant_gf2_n15` | 5 (4) | 2.07 / 0.19 / 1.92 | 35.36 / 6.78 / 39.38 | **0.17× (hurts)** |

**Critical negative control:** Unfactored `m_A` alone already beats naive matrix exponentiation by `2.01×–18.04×` on 20 queries (`1.64×–20.79×` on 1 query) **with zero polynomial factorization**. Factoring further speeds up powering by `1.51×–3.72×` on 7/12 cases (when `U`/`U_inv` transform cost is smaller than smaller-degree `poly_pow_mod` + block `mat_vec` savings, e.g., `conj_blocks_gf9_n6`, `ca_rule150p_gf2_n12`), **loses `1.09×–5.81×` (`0.17×–0.92×`) on 5/12 cases** (including sparse circulants and irreducible operators), and requires amortizing upfront decomposition + verification latency. *(Note: pure-Python timings measure algorithmic trade-offs at toy scale; optimized BLAS/bit-packed GF(2) kernels would shift crossover points.)*

---

## 3. Synthetic Educational Algebraic-Decomposition Benchmark

Built deterministically with seed `20261224` ([`src/benchmark.py`](src/benchmark.py)), zero cryptographic or secret inputs:

- **Train (`fixtures/benchmark_train.jsonl`, 36 items):** `split_linear`, `sqf_mixed_deg`, `repeated_char_coprime` over $\mathbb{F}_3, \mathbb{F}_5, \mathbb{F}_7, \mathbb{F}_{11}, \mathbb{F}_{2^2}$.
- **Holdout (`fixtures/benchmark_holdout.jsonl`, 36 items):** Disjoint families — `char_p_inseparable` (derivative identically `0`), `cyclotomic_shift` ($X^n - c$), `high_mult_few_distinct` ($r \le 3$, degree up to 18), `irreducible_and_ed_trap` (equal-degree products & irreducibles) — over $\mathbb{F}_2, \mathbb{F}_3, \mathbb{F}_{13}, \mathbb{F}_{17}, \mathbb{F}_{19}, \mathbb{F}_{2^3}, \mathbb{F}_{3^2}$.
- **Tampered controls (`fixtures/benchmark_controls.jsonl`, 24 items):** 8 mutation classes × 3 instances each.

### Exact Solver Verification Results

| Split | `yz_queries` | `berlekamp` | `cz` | `sympy_gf_factor` ($\mathbb{F}_p$ only) |
|---|---|---|---|---|
| Train (`36`) | `36/36` exact (`0` $\sum n_i$ violations, `1.25 ms` med) | `36/36` (`0.55 ms` med) | `36/36` (`0.45 ms` med) | `31/31` (`0.43 ms` med; 5 ext skipped) |
| Holdout (`36`) | `36/36` exact (`0` $\sum n_i$ violations, `1.13 ms` med) | `36/36` (`0.57 ms` med) | `36/36` (`0.63 ms` med) | `27/27` (`0.40 ms` med; 9 ext skipped) |

*Scope note:* Exact algebraic baselines naturally achieve 100%; this fixture tests **verification soundness and held-out family generalization**, not frontier LLM accuracy (no LLM was evaluated here).

### Exact Certified Score vs. Partial-Credit Score on Tampered Controls

Partial credit rubric: `0.20 * lc_match + 0.30 * product_match + 0.25 * unique_irred_f1 + 0.25 * mult_weighted_f1`. Exact certified score: `1.0` iff `verify_poly_factor_cert` returns `True`.

| Mutation class | Exact certified | Mean partial credit | Product match | Unique irred F1 | Mult-weighted F1 | Why verifier catches it |
|---|---:|---:|---:|---:|---:|---|
| `bad_bezout` | `0/3` | **`1.0000`** | `1.0` | `1.0000` | `1.0000` | `s_ij P_i + t_ij P_j ≠ 1` |
| `duplicate_factor` | `0/3` | **`1.0000`** | `1.0` | `1.0000` | `1.0000` | Duplicate irreducible factor in cert |
| `wrong_deg_prime_factor` | `0/3` | **`1.0000`** | `1.0` | `1.0000` | `1.0000` | Invalid/forged degree prime factorization |
| `dropped_multiplicity` | `0/3` | `0.6548` | `0.0` | `1.0000` | `0.8190` | Reconstruction mismatch |
| `missing_factor` | `0/3` | `0.5333` | `0.0` | `0.6667` | `0.6667` | Reconstruction mismatch |
| `merged_reducible` | `0/3` | `0.5000` | **`1.0`** | `0.0000` | `0.0000` | Fails Rabin irreducibility despite exact product |
| `wrong_lc` | `0/3` | `0.5000` | `0.0` | `1.0000` | `1.0000` | Leading coefficient mismatch |
| `swap_prime_field` | `0/3` | `0.0000` | `0.0` | `0.0000` | `0.0000` | Wrong field / polynomial mismatch |

This directly quantifies why partial-credit or reconstruction-only grading rewards invalid algebraic certificates (`0.50–1.00` partial credit for `0/3` valid certificates).

---

## 4. Assessment: Does This Transfer to Discrete ML Representations?

### Explicit Separation from Real Tensor SVD, Muon/ATG-34, and BPD

| Property | Finite-Field Factorization ($\mathbb{F}_q[X]$) | Real Tensor SVD | Muon / ATG-34 (`6b2c88a`) | BPD (`Behavioral Parameter Decomp.`) |
|---|---|---|---|---|
| Scalar domain | Finite field $\mathbb{F}_{p^e}$ (no order, no norm, no topology) | $\mathbb{R}$ / $\mathbb{C}$ (inner product, metric) | $\mathbb{R}$ (FP64/BF16), PSD Gram $G = N^\top N$ | $\mathbb{R}$ (neural weight matrices $W_m$) |
| Core target | Exact irreducible factors of $m_A(X)$; $\bigoplus \ker P_i(A)^{a_i}$ | Low-rank approximation $U_k \Sigma_k V_k^\top$ | Damped polar factor $N(G + \lambda I)^{-1/2}$ | Shared rank-1 pairs $(V_m, U_m)$ + pass gates $g_{b,p,\tau,c} \in [0,1]$ |
| Certificate type | Algebraic identity, Bézout, Rabin irreducibility | Singular value gap / Eckart–Young error bound | Scalar moment $R(\lambda)$, $\lVert EJ\rVert_F$, Bernstein/Sturm on $[-1,1]$ | Faithfulness Frobenius loss + trajectory KL + rotation nulls |
| Stability under $10^{-6}$ perturbation | **Discontinuous / undefined** (quantization flips irreducibility) | Continuous (Weyl / Mirsky) | Continuous (bounded by $\lVert EJ\rVert_F$) | Continuous |
| Useful approximation / truncation? | **No** (exact or invalid) | Yes | Yes (rank-$k$ / polynomial damping) | Yes (expected-$L_0$ sparsity) |

**Measured discontinuity control (`receipt.json`):** For the companion matrix of $X^4 - 5X^2 + 6$ (Ye & Zhang's homepage example; real roots $\pm\sqrt{2}, \pm\sqrt{3}$), real singular values are `[7.836697, 1.0, 1.0, 0.765629]`, shifting by at most `1e-6` under a `1e-6` entry perturbation. Modulo $p$, the exact factorization degree pattern jumps discontinuously: `mod 5` → `[2, 2]` (2 factors), `mod 7` → `[1, 1, 2]` (3 factors), `mod 11` → `[1, 1, 2]` (3 factors), `mod 23` → `[1, 1, 1, 1]` (4 factors). There is no useful bridge from real optimizer geometry (ATG-34) or weight-space BPD to finite-field factorization.

### Fit to TranscendgramReals' Discrete Operator Work
- Existing TGR discrete studies (`TGR-LATENT-FACTOR-01`, `TGR-CONTEXT-OPERATOR-02`, `TGR-RELATION-SIEVE-01`) extract finite-state **semigroups / endomorphisms** (e.g., $\mathbb{Z}/4\mathbb{Z}$, opaque 16-state interpreters, 8-node pointer graphs). Those are generally **not** linear operators over a finite field $\mathbb{F}_q$; their natural algebra is monoid/automaton quotients and reversible retractions, not $\mathbb{F}_q[X]$ factorization.
- Finite-field operator certificates **do** fit a narrow, genuinely discrete subclass: **models or compiled circuits explicitly linear over $\mathbb{F}_q$** (GF(2) XOR/parity layers, LFSRs, linear cellular automata, linear error-correcting code operators, modular-shift recurrent layers). Even there:
  1. For one-shot powering ($A^k v$), unfactored `m_A` already captures most of the speedup without factoring.
  2. Use **Cantor–Zassenhaus + zero-trust verifier** (not Ye–Zhang's conditional algorithm) to obtain exact, assumption-free certificates.
  3. The primary ML payoff today is **not** model compression or optimizer speedup — it is **exact synthetic RLVR / curriculum verification** (catching forged/reducible/duplicate algebraic answers where partial credit fails).

---

## 5. GO / HOLD Verdict and Next-Step Gates

| Track | Verdict | Rationale |
|---|---|---|
| Integration with real tensor SVD / Muon / ATG-34 / BPD | **`HOLD` (closed)** | Domain mismatch ($\mathbb{F}_q$ vs $\mathbb{R}$); discontinuous under quantization; no approximation/norm semantics. |
| Full Ye–Zhang (`thm::factorization`) implementation or Lean campaign | **`HOLD`** | Conditional on `as::RH`, 134 unformalized modules, $d^{6.1}$–$d^{6.77}$ complexity; strictly dominated for certification by Las Vegas factoring + deterministic verification. |
| Discrete ML representation compression via $\mathbb{F}_q$ factorization | **`HOLD`** | Only helps explicitly $\mathbb{F}_q$-linear operators; hurts sparse circulants/irreducibles (`0.17×–0.92×`); needs amortizing upfront cost. Re-open only if a real $\mathbb{F}_q$-linear learned layer (e.g. learned GF(2)/GF($2^k$) circuit) shows large $n$ and many repeated powers. |
| Zero-trust verifier + educational benchmark + Lean core lemmas | **`CONDITIONAL GO`** (symbolic/evals only) | Unconditional, axiom-free Lean 4.36.0 core, `0/24` false accepts, crisp exact-vs-partial separation for discrete-algebra RLVR / educational benchmarks. |
