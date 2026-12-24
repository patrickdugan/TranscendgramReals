# Ye & Zhang (Dec 2026) — Assumption, Dependency, and Complexity Map

**Pinned primary source:**
- Draft & dependency guide: https://xuda-ye-math.github.io/Polynomial-Field-Factor/
- Repository: https://github.com/xuda-ye-math/Polynomial-Field-Factor (commit `2d5661e4e0a50715e085b4b4a6873550b87c4952`)
- PDF / LaTeX: 192 pages (`Paper/main.pdf`), 19 LaTeX section files (`14,513` lines), 134 modular pseudo-proof Markdown files (`Pseudo-Proofs/`), `401` unique tagged statements (`92` definitions, `261` lemmas, `45` propositions, `2` assumptions, `1` theorem).
- **Proof & formalization status:** Unformalized research draft (completed by GPT-6.3 Astra; formalization explicitly marked on hold in `README.md`; **0** `.lean`/`.v`/`.thy`/`.agda` files in the repository). `thm::factorization` is therefore treated as **unproved / conditional** in `TGR-FINITE-FIELD-01`.

---

## 1. Explicit Assumptions and Machine Model

| Anchor | Location | Exact assumption / model | Where it enters | Unconditional fallback |
|---|---|---|---|---|
| `def::input` | `1_arithmetic/1_model.md` | Prime `p` in binary, `M = ceil(log_2 p)`, monic irreducible `b ∈ F_p[Z]` of degree `e ≥ 1`, `F = F_p[Z]/(b)`, `q = p^e`, nonzero dense `g ∈ F[X]`, `d = max(2, deg g)`, `r = max(2, #distinct monic irred factors of g)`. | Global input encoding (power basis over `F_p`). | Requires `b` already supplied as irreducible. |
| `def::time` | `1_arithmetic/1_model.md` | Deterministic machine with finite control, fixed number of stacks, bit-addressable RAM charging `1 + a` per bit access at address length `a`; output writing included. `~O` suppresses fixed powers of `log(2 d e M)`. | Global bit-complexity convention. | Standard RAM / Turing-equivalent up to polylog. |
| `as::RH` | `1_arithmetic/1_model.md` | Riemann hypothesis for Dedekind zeta functions of `Q(ζ_ℓ, p^{1/ℓ})` for odd primes `ℓ ≤ r, ℓ ≠ p`, and (for odd `p`) `Q(i, √p)`. | Directly referenced in 10 modules, entering **exclusively** via `1_arithmetic/6_fields.md` (`lem::periods` / `lem::field_table`) using Grenié & Molteni (2020) conditional bound `t ≤ (1.075 log|Δ_L| + 2[L:Q]/|C| + 15)^2 = O(ℓ^4 (M + log 2ℓ)^2)` to find auxiliary primes for period fields. | Not needed for `lem::queries` + `lem::enumeration` (when `q ≤ C d^3`), Berlekamp (small `p`), or randomized Cantor–Zassenhaus. (Note: OpenAI Oct 2026 prime-field preprint is unconditional; Tang 2026 `2611.00135v3` uses a zero-free half-plane for Dedekind zeta functions.) |
| `as::multiplication` | `1_arithmetic/1_model.md` | Fixed `9/4 < ω ≤ 3` with a **uniform constructive bilinear algorithm** multiplying `v × v` matrices over `F_p` (and every commutative `F_p`-algebra by scalar extension) in `~O_ω(v^ω)` scalar ops, generated deterministically from `(p, v)` in `~O_ω(v^ω M)` bits. | Directly referenced in 14 modules (starting at `lem::elimination`, propagated through cyclic-cover polynomial-matrix ops). | **Unconditionally satisfied at `ω = 3`** via ordinary triple-loop matrix multiplication (`α(3) = 778/115 ≈ 6.7652`). The `9/4` reference point is NOT known to be constructively achieved by this uniform scalar-extension spec. |

### External Results Cited (not re-proved in `Polynomial-Field-Factor`)
- Harvey & van der Hoeven (2021): `O(n log n)` integer multiplication (`lem::arithmetic`).
- Brent & Zimmermann (2010): fast integer extended gcd / modular inversion (`lem::arithmetic`).
- von zur Gathen & Gerhard (2013): fast polynomial half-gcd, product/remainder trees, resultant (`lem::arithmetic`, `lem::masks`).
- Kedlaya & Umans (2011): digit expansion and small-grid evaluation ideas (`lem::substitution`).
- Grenié & Molteni (2020, arXiv:1906.01994v2): conditional Artin-symbol prime bound (`lem::periods` — the sole point where `as::RH` enters).
- The Stacks Project (tags `0B5B`, `0C1B`): Riemann–Roch and Riemann–Hurwitz (`2_geometry/1_cover.md`).
- Milne (*Abelian Varieties*, Th. 6.2; *Jacobian Varieties*, Th. 1.1): surjectivity of `[ℓ]` on the Jacobian (`2_geometry/1_cover.md`).
- Hanaki & Uno (2006): prime-order association schemes (`4_relations/1_prime.md`, re-proved in text).
- OpenAI (Oct 2026) & Tang (2026, Hexagon `2611.00135v3`): conceptual predecessors cited for tournament/cover/lattice and Frobenius-reduction ideas; their running times are **not** used as black-box inputs.

---

## 2. Theorem Dependency Graph (28 Chapters, 134 Modules)

```mermaid
flowchart TD
    R["references.md (external citations)"]
    C1a["Ch 1.1–1.3 (1_model, 2_substitution, 3_reduction)\nUNCONDITIONAL wrt as::RH\nlem::queries, lem::enumeration"]
    C1b["Ch 1.4–1.5, 1.7 (products, powers, descent)\nComputing over unknown roots"]
    C1c["Ch 1.6 (6_fields)\nUSES as::RH via Grenie-Molteni\nlem::periods, lem::field_table"]
    C1d["Ch 1.8 (8_tournaments)\nlem::orientation, lem::balance"]
    C2["Ch 2 (2_geometry, 23 stmts)\nCyclic cover Y^l = P(X), ramification,\ncomplementary-level pairing"]
    C3["Ch 3 (3_computation, 34 stmts)\nPolynomial matrices, divisor ops,\nprop::split_cost, lem::local_bounds"]
    C45["Ch 4–5 (relations, sizes, 52 stmts)\nPrime-order coherent configs,\nlem::truncation, prop::entry -> def::large"]
    C6_27["Ch 6–27 (22 chapters, ~250 stmts)\nCase exclusion on 4-tuples, composite/prime indices,\nsign obstructions, semiprimes, moduli, minima"]
    C28["Ch 28 (all_stages -> proper_split -> thm::factorization)\nUNFORMALIZED / CONDITIONAL"]

    R --> C1a
    C1a --> C1b
    C1b --> C1c
    C1a --> C1c
    C1c --> C1d
    C1a --> C2
    C1b --> C2
    C2 --> C3
    C1c --> C3
    C1d --> C3
    C3 --> C45
    C1d --> C45
    C45 --> C6_27
    C6_27 --> C28
    C3 --> C28
    C1d --> C28
```

### Chapter Inventory (Exact Counts from `Pseudo-Proofs/` at `2d5661e`)

| Chapters | Modules | Tagged statements | LaTeX section(s) | Key role | `as::RH`? |
|---|---:|---:|---|---|---|
| Ch. 1 (`1_arithmetic`) | 8 | 31 | `01`–`03` (1,057 lines) | Tower arithmetic, Kedlaya–Umans substitution, `lem::queries`, unknown-root families, period fields, descent, balanced tournaments | Yes (in `1.6` only) |
| Ch. 2 (`2_geometry`) | 5 | 23 | `04` (579 lines) | Cyclic cover `Y^ℓ = P(X)`, branch labels, complementary-level pairing | No (direct) |
| Ch. 3 (`3_computation`) | 10 | 34 | `05`–`06` (1,324 lines) | Polynomial matrices, ideals, divisor arithmetic, class division, support, `prop::split_cost`, `lem::local_bounds` | Inherited via `3.10` |
| Ch. 4–5 (`4_relations`, `5_sizes`) | 13 | 52 | `07`–`08` (1,797 lines) | Coherent configurations, `lem::truncation`, `prop::entry`, reduction to `def::large` (`n = mk+1` prime, `k > n^{102/115}`, `m < n^{13/115}`) | Inherited |
| Ch. 6–27 (combinatorial core) | 95 | 258 | `09`–`18` (9,481 lines) | Exhaustive exclusion of parameter configurations on ordered 4-tuples, signs, divisibility, semiprime tracking, moduli, minima | Inherited via `6.1` |
| Ch. 28 (`28_factorization`) | 3 | 3 | `19` (275 lines) | `prop::all_stages` → `prop::proper_split` → `thm::factorization` | Yes |
| **Total** | **134** | **401** | **19 sections (14,513 lines)** | Full deterministic factorization bound | Conditional |

*(Note: 19 sections total `14,513` lines; `01`–`03` = 1,057, `04` = 579, `05`–`06` = 1,324, `07`–`08` = 1,797, `09`–`18` = 9,481, `19` = 275; sum = 14,513.)*

---

## 3. Complexity Bounds and Asymptotic Reality Check

The claimed worst-case bit complexity in `thm::factorization` is:

$$
\widetilde O_{\omega,\varepsilon}\!\Bigl(
  (d^4 + r^{\alpha(\omega)+\varepsilon}) e M
  + \bigl(r^{6+\varepsilon} e^{1+\varepsilon} + (de)^{1+\varepsilon}\bigr) M^2
\Bigr),
\qquad
\alpha(\omega) = 1 + \frac{102}{115}\Bigl(\omega + \frac{7}{2}\Bigr)
               = \frac{61}{10} + \frac{102}{115}\Bigl(\omega - \frac{9}{4}\Bigr).
$$

### Exact values of `α(ω)`

| Matrix-multiplication exponent `ω` | Exact `α(ω)` | Decimal `α(ω)` | Constructive under `as::multiplication`? |
|---|---|---:|---|
| `9/4 = 2.25` (reference endpoint) | `61/10` | `6.100000` | No (below best known `ω ≈ 2.3716`) |
| `2.371552` (best known non-uniform ref.) | `11154661/1796875` | `6.207811` | No (not uniform scalar-extension bilinear) |
| `log_2(7) ≈ 2.807355` (Strassen) | `75835021/11500000` (approx) | `6.594350` | Yes (small fixed bilinear tensor, scalar-extensible) |
| `3` (ordinary triple loop) | `778/115` | `6.765217` | **Yes (unconditional)** |

### Where the exponents come from
1. **Reduction (`lem::queries`):** `~O_δ(d^4 e M + (de)^{1+δ} M^2)`, independent of `as::RH`. Reduces complete factorization to split squarefree queries of sizes `n_i ≤ r` with `∑ n_i ≤ 2(s - 1) < 2r` (where `s` is the number of distinct monic irreducible factors).
2. **Small field (`lem::enumeration`):** When `q ≤ C d^3`, brute-force Horner evaluation over all `q` elements of `F` answers every query in `~O(d^4 e M)` bits — **no `as::RH`, no cyclic cover, no Ch. 2–28**.
3. **Large field (`prop::proper_split`):** In the hard prime-order case `n = mk + 1` with `k > n^{102/115}`, fixing an ordered edge costs `nk`, leaving local exponents `(4.1, 4)` at `ω = 9/4` over `m` sources (or `O(m log^2 n)` stages on one color); `mnk = n(n-1)` adds `+2` to yield `(6.1, 6)`. Above `k = n^{102/115}`, the ordinary cyclic-cover factor `ℓ^{2(ω - 9/4)}` multiplies by at most `n^{(102/115)(ω - 9/4)}`, leaving the Frobenius exponent fixed at `6`.

### Comparison to practical / baseline algorithms
| Algorithm | Deterministic? | Conditional? | Rough complexity (field/bit ops) | Practical regime |
|---|---|---|---|---|
| Ye–Zhang (`thm::factorization`, `ω=3`) | Yes | Yes (`as::RH`) | `~O_ε(d^{778/115+ε} eM + d^{6+ε} e^{1+ε} M^2)` | Theoretical; **not competitive in runtime** |
| Ye–Zhang (`lem::queries` + `lem::enumeration`) | Yes | **No** | `~O(d^4 eM + (de)^{1+δ} M^2)` for `q ≤ C d^3` | Unconditional core; executable for small `q` |
| Berlekamp (`gf_berlekamp` / `factor_berlekamp`) | Yes | **No** | `~O(d^3 eM + p d^2 eM)` (small `p`) | Standard deterministic baseline for small `p` |
| Cantor–Zassenhaus (`gf_zassenhaus`, `factor_cz`) | No (Las Vegas) | **No** | `~O(d^2 e M)` expected (with fast arithmetic) | Practical workhorse; exact verifiable output |
| Shoup (`gf_shoup`) | No (Las Vegas EDF) | **No** | `~O(d^{1.815} e M)` / subquadratic variants | Large-`p` baseline in SymPy |
| Kedlaya–Umans (2011) | No (Las Vegas) | **No** | `~O(d^{1.5+ε} e M)` | Fastest asymptotic randomized algorithm |

**Key takeaway for engineering:** Even for *exact* deterministic certification in ML/symbolic workloads, you never need a deterministic *factorizer* in the Trusted Computing Base (TCB). A Las Vegas factorizer (Cantor–Zassenhaus) plus a deterministic zero-trust verifier (multiplication + Bézout + Rabin irreducibility with degree prime-factor certificate) achieves **identical certified exactness** at `~O(d^2)` instead of `~O(d^{6.77})` and requires **zero unproven assumptions**.

---

## 4. Smallest Independently Formalizable Lemma Relevant to Operator Decomposition

Rather than attempting Ch. 2–28 or `thm::factorization`, the smallest self-contained slice directly useful to exact finite-field operator decomposition comes from `1_arithmetic/3_reduction.md` (`lem::queries`, Steps 1–2) plus CRT Bézout projection soundness:

1. **`nilpotent_fixed_eq_zero`**: In any commutative semiring, if `q ≥ 2`, `n` is nilpotent, and `n^q = n`, then `n = 0`. *(Exact core sentence of `lem::queries` Step 1: "Its difference from that scalar is both nilpotent and fixed, hence zero.")*
2. **`fixed_poly_mod_irred_pow_const`**: Over any finite field `F` of order `q`, if `P ∈ F[X]` is irreducible and `P^a ∣ f^q - f`, then `∃ c ∈ F, P^a ∣ f - c`. *(Full primary-local characterization of the `q`-Frobenius fixed algebra on `F[X]/(P^a)`.)*
3. **`coprime_separator_of_distinct_scalars`**: If `c₁ ≠ c₂ ∈ F` and `Q^b ∣ z - c₂`, then `IsCoprime (Q^b) (z - c₁)`. *(Exact core of `lem::queries` Step 2: distinct scalar values separate primary factors by gcd.)*
4. **`coprime_factor_operator_split`**: Over any commutative ring `R`, given `A ∈ End_R(M)` and Bézout witness `s u + t v = 1` with `(u v)(A) = 0`, `E₁ = (t v)(A)` and `E₂ = (s u)(A)` are complementary, orthogonal, commuting idempotents yielding `M = ker u(A) ⊕ ker v(A)` and `A = A E₁ + A E₂`.
5. **`coprime_powers_of_bezout`**: Pairwise Bézout witnesses on distinct factors imply coprimality of arbitrary prime-power factors `P^a, Q^b`.
6. **`minpoly_eq_irred_pow_of_bounds`**: For monic irreducible `P`, `a ≥ 1`, and `B ∈ End_F(V)`, verifying `P(B)^a = 0` and `P(B)^(a - 1) ≠ 0` uniquely certifies `minpoly F B = P^a`.

All six lemmas are formalized without `sorry` or custom axioms in `lean/TgrFiniteField01.lean` (Lean 4.36.0 + Mathlib `v4.36.0`), while `thm::factorization` remains strictly unproved and unaxiomatized.
