# TranscendgramReals — Mathematical Specification (Phase 1)

This document defines the pure mathematical foundation, exact invariants, asymptotic estimators, empirical proxies, complexity bounds, failure modes, and theoretical boundaries of **TranscendgramReals** (`transcendgram/`).

---

## 1. Rigor Tiers and Hard Mathematical Guardrails

Every metric emitted by `transcendgram` is annotated with an explicit 4-tier `RigorTier`. **Strict `EXACT` rule:** `RigorTier.EXACT` is permitted **only** for zero-rounding-ambiguity `int`/`Fraction`/`bool` combinatorial invariants or end-to-end outward-rounded `mpmath.iv` certified bounds. Heuristic composite axis `score` values and IEEE-754 `float64` linear algebra are **never** tagged `EXACT`.

| `RigorTier` | Meaning | Examples |
|---|---|---|
| `EXACT` | Zero-rounding-ambiguity `int`/`Fraction`/`bool` invariant on the supplied finite object, or end-to-end outward-rounded `mpmath.iv` certified bound. | Exact finite-prefix factor complexity $p(n)$, exact `Fraction` Borel TV distance, exact prefix-stammering witness counts, interval-certified continued-fraction partial quotients $[a_0; a_1, \dots]$, exact finite-prefix DFAO replay state count, exact `Fraction` base-$b$ prime-factor termination test, exact LZ76/LZ78 phrase counts. |
| `NUMERICAL_FLOAT64` | Deterministic IEEE-754 `float64` / `complex128` linear-algebra invariant, FFT residual, or float64 scalar summary of an exact/interval quantity (with defensive upcasting sealing `float32`/`complex64` passthrough and zero hidden zero-snapping). | Unitary defect $\Vert U^*U - I\Vert_F$, trajectory norm drift, Parseval FFT residual, operator SVD contraction bits, float64 Euler–Maclaurin and quantization residuals, threshold boundary margins, unsubsampled Jacobian spectral radii, float64 summaries of certified `Fraction`/interval witnesses. |
| `ASYMPTOTIC` | Consistent finite-sample estimator of an asymptotic limit ($N \to \infty$ or $T \to \infty$), subsampled Jacobian diagnostics (with explicit `subsampled=True` and `sample_stride` disclosure), or uncertified bare-`mpf` fallbacks. | Block Shannon/Rényi entropy rates $h_2^{(k)}$, conditional entropy drop, FTLE spectra, multi-order Borel normality score, Euler–Maclaurin asymptotic offset, period-doubling Feigenbaum ratio $\hat{\delta}_k$, composite axis scores. |
| `EMPIRICAL_PROXY` | Constructive, falsifiable finite-sample proxy or computable upper bound for an uncomputable, open, or model-relative quantity. | Multi-compressor minimum description ratio (upper bound on uncomputable Kolmogorov complexity $K(x)/N$), NIST SP 800-22 statistical randomness battery, carry-propagation communication-depth proxy, trajectory-only Rosenstein divergence estimate. |

### Hard Guardrails
1. **Open conjectures are never conflated with theorems:**
   - **Euler–Mascheroni constant** $\gamma = \lim_{n \to \infty}\left(\sum_{k=1}^n \frac{1}{k} - \ln n\right) \approx 0.5772156649\dots$ is **not proven irrational or transcendental**. It is used exclusively as an exact asymptotic continuous-to-discrete offset constant, enclosed via a mathematically certified alternating Euler–Maclaurin bracket:
     $$S_m(N) = \sum_{k=1}^{N} \frac{1}{k} - \ln N - \frac{1}{2N} + \sum_{j=1}^{m} \frac{B_{2j}}{2j \, N^{2j}}$$
     Because the Euler–Maclaurin remainder strictly alternates in sign with the first omitted term for all $N \ge 1, m \ge 1$, $\gamma$ lies strictly between $S_m(N)$ and $S_{m+1}(N)$; evaluating both strictly in `mpmath.iv` with outward-rounded rational Bernoulli intervals $B_{2j}$ yields a certified outward hull `[min(S_m.a, S_{m+1}.a), max(S_m.b, S_{m+1}.b)]` verified to width $\le 2^{-\text{prec\_bits}}$.
   - **Feigenbaum's first constant** $\delta = \lim_{k \to \infty} \frac{\mu_k - \mu_{k-1}}{\mu_{k+1} - \mu_k} \approx 4.6692016091\dots$ is **not proven irrational or transcendental**. It is used exclusively as a universal period-doubling renormalization constant for unimodal maps with quadratic maxima.
   - **Borel normality of $\pi, e, \ln 2, \sqrt{2}, \phi$** is **open** (unproven in every base). Finite-prefix normality tests are strictly finite-sample discrepancy diagnostics.
2. **Uncomputable quantities are never claimed computed:**
   - **Chaitin's halting probability $\Omega$** and **prefix-free Kolmogorov complexity $K(x)$** are **uncomputable** (Turing 1936; Chaitin 1975).
   - Every metric on the $\Omega$ axis is labeled `EMPIRICAL_PROXY`. Lossless multi-compressor description lengths are **round-trip verified** prefix-free upper bounds on $K(x)$, never lower bounds.
   - A computable constant such as $\sqrt{2}$ or $\pi$ has $K(x[0:N]) = O(\log N)$ asymptotically, yet general-purpose non-algebraic compressors cannot invert its generating formula and therefore yield empirical compression ratios near $1.0$. This illustrates why the eight regimes are orthogonal rather than redundant.
3. **Exactness & outward-rounded interval soundness first:**
   - Rational expansions use exact integer division (`fractions.Fraction`) and strictly outward-rounded rational intervals `mpmath.iv.mpf(p) / mpmath.iv.mpf(q)` (never degenerate point intervals `[v, v]`).
   - Canonical reals are backed by lazy fuel-bounded `ComputableReal` enclosures under synchronized `work_iv_prec(prec_bits)` (`mp.prec == iv.prec`), exact dyadic integer `certified_floor` on raw `_mpi_` tuples, and `PrecisionBudget(initial_prec_bits, max_prec_bits, max_refinements)`.
   - Generative constants (`tau`, `C_b`, `omega_proxy`) provide lazy on-demand digit oracles so higher precision requests generate additional exact digits seamlessly.
4. **Determinism and reproducibility:**
   - Every report records pinned `dps`, `max_dps`, `base`, `window_length`, `seed`, and `library_version` in `RunMetadata`, and serializes `mpf`/`ivmpf` at full bit precision independent of ambient `mp.dps`.

---

## 2. Theorem vs. Estimator vs. Uncomputability Ledger

| Result / Concept | Status | Mathematical Anchor | Role in TranscendgramReals |
|---|---|---|---|
| Transcendence of $e, \pi, \ln 2$ | **Proven Theorem** | Hermite (1873), Lindemann–Weierstrass (1882) | Canonical harmonic (`e, pi`) and erasure (`ln 2`) reference constants. |
| Transcendence of Thue–Morse $\tau$ | **Proven Theorem** | Mahler (1929), Dekking (1977), Adamczewski–Bugeaud (2007) | Canonical automaticity calibration point. |
| Transcendence and base-2 normality of Champernowne $C_2$ | **Proven Theorem** | Champernowne (1933), Mahler (1937) | Canonical statistical decoy (normal in base 2, $O(\log N)$ generative complexity). |
| Cobham / Eilenberg $k$-kernel theorem | **Proven Theorem** | Cobham (1972), Eilenberg (1974), Allouche–Shallit (2003) | A sequence is $k$-automatic iff its $k$-kernel is finite; finite-prefix kernel closure + minimal DFAO verification. |
| Morse–Hedlund & Cobham linear complexity | **Proven Theorem** | Morse–Hedlund (1938), Cobham (1972), Brlek (1989) | Periodic $\iff p(n)$ bounded; $k$-automatic $\implies p(n) = O(n)$; exact $p_\tau(n) \le \frac{10}{3} n$. |
| Adamczewski–Bugeaud Combinatorial Transcendence Criterion | **Proven Theorem** | Adamczewski & Bugeaud, *Ann. Math.* 165 (2007) | Non-periodic infinite word with infinitely many prefixes $U_k V_k^{w_k}$, $w_k \ge w > 1$, $|U_k|/|V_k| \le C$, $|V_k| \to \infty$ yields a transcendental real; implies $\liminf p(n)/n = \infty$ for algebraic irrationals ($\sqrt{2}, \phi$). |
| Hurwitz / Lagrange / Roth Diophantine bounds | **Proven Theorem** | Hurwitz (1891), Roth (1955) | Every algebraic irrational has irrationality measure $\mu(x) = 2$; $\phi = [1; 1, 1, \dots]$ maximizes $\liminf q|qx - p| = 1/\sqrt{5}$. |
| Finite-state incompressibility of normal sequences | **Proven Theorem** | Schnorr–Stimm (1972), Ziv (1978), Dai–Lathrop–Lutz–Mayordomo (2004) | A sequence is Borel normal iff its finite-state (LZ78) compression rate is $1$. Proves why LZ78 alone cannot unmask $C_2$, motivating beyond-finite-state MDL codecs. |
| Parseval / Plancherel Identity | **Proven Theorem** | Parseval (1799), DFT unitarity | Exact energy conservation $\sum_{t=0}^{N-1} |x_t|^2 = \frac{1}{N} \sum_{k=0}^{N-1} |X_k|^2$. |
| Landauer's Principle (information-theoretic form) | **Proven Lower Bound** | Landauer (1961) | Erasing $E = H(X_t \mid X_{t+1})$ bits (or phase-space contraction $-\sum_{\sigma_i < 1} \log_2 \sigma_i$) imposes thermodynamic cost $\ge k_B T \ln 2 \cdot E$. |
| Euler–Maclaurin Summation Formula | **Proven Asymptotic Identity** | Euler (1732), Maclaurin (1742) | Exact link between discrete sums and integrals with Bernoulli remainder; yields $H_N - \ln N = \gamma + \frac{1}{2N} - \frac{1}{12N^2} + O(N^{-4})$. |
| Feigenbaum Period-Doubling Universality | **Proven Renormalization Theorem** | Feigenbaum (1978), Lanford (1982) | Universal scaling $\delta \approx 4.6692016\dots$ for quadratic-maximum unimodal maps; **arithmetic nature (irrationality/transcendence) of $\delta$ is OPEN**. |
| Irrationality / transcendence of $\gamma$ | **OPEN CONJECTURE** | Unresolved | Never asserted. $\gamma$ is strictly a continuous-to-discrete asymptotic offset. |
| Kolmogorov complexity $K(x)$ & Chaitin's $\Omega$ | **PROVEN UNCOMPUTABLE** | Turing (1936), Kolmogorov (1965), Chaitin (1975) | Only computable prefix-free upper bounds (`EMPIRICAL_PROXY`) and pseudorandom calibration streams (`omega_proxy`) are used. |

---

## 3. Formal Regime Definitions

Each input artifact is presented through one or more typed adapters (`BitStreamAdapter`, `RealSequenceAdapter`, `TrajectoryAdapter`, `OperatorAdapter`) bundled in `ArtifactBundle`. Each analyzer computes exact/asymptotic/proxy metrics, extracts structural witnesses, and outputs a normalized axis score $s \in [0, 1]$ (or `None` when `applicable = False`).

---

### Regime 1: Unitary / Harmonic Transport (`unitary`, symbol `{e, i, pi}`)

**Module:** `transcendgram/analyzers/unitary.py`

#### Metrics & Formulas
1. **Unitary / Orthogonal Defect** (`NUMERICAL_FLOAT64`, or `ASYMPTOTIC` when Jacobian length exceeds `max_exact_steps=2048` with explicit `subsampled=True` and `sample_stride` disclosure; requires operator $U_t \in \mathbb{C}^{d \times d}$):
   $$\delta_U(U_t) = \Vert U_t^* U_t - I_d \Vert_F, \qquad \tilde{\delta}_U(U_t) = \frac{\Vert U_t^* U_t - I_d \Vert_F}{\sqrt{d}}$$
   Across a sequence $(U_t)_{t=0}^{M-1}$, report raw float64 $\max_t \delta_U(U_t)$, $\text{mean}_t \tilde{\delta}_U(U_t)$, and singular-value unit-circle deviation $\max_{t,i} |\sigma_i(U_t) - 1|$ with zero hidden zero-snapping.
2. **Norm-Preservation Drift** (`NUMERICAL_FLOAT64`, requires trajectory/sequence $(x_t)_{t=0}^{T-1}$):
   $$\text{max\_rel\_norm\_drift} = \max_{0 \le t < T} \left| \frac{\Vert x_t \Vert_2}{\Vert x_0 \Vert_2} - 1 \right|, \qquad \text{rms\_step\_norm\_drift} = \sqrt{\frac{1}{T-1} \sum_{t=0}^{T-2} \left( \frac{\Vert x_{t+1} \Vert_2 - \Vert x_t \Vert_2}{\max(\Vert x_t \Vert_2, \varepsilon)} \right)^2}$$
3. **Parseval Residual** (`NUMERICAL_FLOAT64`, for complex/real signal $x \in \mathbb{C}^N$, or bipolarized stream $s_t = e^{2\pi i d_t / b}$):
   $$\varepsilon_{\text{Parseval}} = \frac{\left| \sum_{t=0}^{N-1} |x_t|^2 - \frac{1}{N} \sum_{k=0}^{N-1} |X_k|^2 \right|}{\max\!\left(\sum_{t=0}^{N-1} |x_t|^2,\; 10^{-30}\right)}, \qquad X = \text{DFT}(x)$$
4. **Spectral Energy Concentration** (`ASYMPTOTIC`):
   Let $p_k = |X_k|^2 / \sum_{j=0}^{N-1} |X_j|^2$ (summed over coordinates if vector-valued; mean-centered for non-zero-mean real signals, raw for complex phase trajectories).
   $$H_{\text{spec}} = -\frac{1}{\log_2 N} \sum_{k: p_k > 0} p_k \log_2 p_k \in [0, 1], \qquad C_{\text{spec}} = 1 - H_{\text{spec}} \in [0, 1]$$
   Also report peak power fraction $E_{\max} = \max_k p_k$ and top-$K$ energy share ($K = \max(1, \lceil 0.02 N \rceil)$).

#### Axis Score
- When operator(s) or complex/vector trajectories are present:
  $$s_{\text{unitary}} = w_U e^{-2\tilde{\delta}_U} + w_N e^{-2 \cdot \text{drift}} + w_S \max(C_{\text{spec}}, E_{\text{top-}K})$$
  (weights normalized over available components; pure complex rotation $e^{i\theta t}$ achieves $\tilde{\delta}_U = 0$, $\text{drift} = 0$, $E_{\text{top-}K} \approx 1 \implies s_{\text{unitary}} \approx 1.0$; dissipative contraction yields $s_{\text{unitary}} \ll 0.3$).
- When only a discrete digit stream is supplied: $s_{\text{unitary}} = C_{\text{spec}}$ on the zero-mean bipolar/phase embedding, with `operator_supplied = False`.

#### Complexity & Failure Modes
- **Complexity:** $O(M d^3 + T d + N \log N)$.
- **Failure modes:** Non-commensurate frequencies $\theta / (2\pi) \notin \mathbb{Q}$ exhibit Dirichlet spectral leakage across bins on finite windows (mitigated by top-$K$ energy share and Hann-windowed spectral concentration check). Very short signals ($N < 8$) have poor frequency resolution.

---

### Regime 2: Irreversible Information / Landauer Erasure (`landauer`, symbol `ln(2)`)

**Module:** `transcendgram/analyzers/landauer.py`

#### Metrics & Formulas
1. **Base-2 Block Shannon & Rényi-2 Entropy Rates** (`ASYMPTOTIC`, on discrete streams):
   For block lengths $k = 1, \dots, k_{\max}$ where $k_{\max} = \min(8, \max(2, \lfloor \log_b(N / 20) \rfloor))$:
   $$H_k = -\sum_{w \in \Sigma^k} \hat{p}(w) \log_2 \hat{p}(w), \qquad h_2^{(k)} = \frac{H_k}{k}, \qquad h_{\text{cond}}^{(k)} = H_k - H_{k-1}$$
   $$H_{\text{Renyi}, 2}^{(k)} = -\log_2 \sum_{w \in \Sigma^k} \hat{p}(w)^2, \qquad h_{\text{Renyi}, 2}^{(k)} = \frac{H_{\text{Renyi}, 2}^{(k)}}{k}$$
   Normalized per-symbol rates divide by $\log_2 b$.
2. **Conditional Entropy Drop** (`ASYMPTOTIC`):
   - Single-step predictability drop on streams: $\Delta H_{\text{step}} = H_1 - h_{\text{cond}}^{(2)} = I(X_{t-1}; X_t) \ge 0$.
   - Trajectory preimage erasure (on quantized trajectory states $s_t \to s_{t+1}$):
     $$E_{\text{preimage}} = H(S_t \mid S_{t+1}) = H(S_t, S_{t+1}) - H(S_{t+1}) \ge 0 \quad (\text{bits/step})$$
     Equals $0$ for injective/reversible orbits and $> 0$ for many-to-one state collapse.
3. **Phase-Space Volume Contraction** (`NUMERICAL_FLOAT64` for static operators; `ASYMPTOTIC` along multi-step trajectory Jacobians; explicitly tracks `rank_deficient` and `zero_singular_value_count` for $\sigma_i \le 10^{-15}$ with zero hidden zero-snapping):
   From singular values $\sigma_1(J_t) \ge \dots \ge \sigma_d(J_t) \ge 0$:
   $$\Delta V_t = \sum_{i=1}^d \log_2 \max(\sigma_i(J_t), \varepsilon) \quad (\text{bits/step})$$
   $$\mathcal{E}_{\text{contraction}} = \frac{1}{T} \sum_{t=0}^{T-1} \left( -\sum_{i:\, \sigma_i(J_t) < 1} \log_2 \max(\sigma_i(J_t), \varepsilon) \right) \ge 0$$
   $$\mathcal{E}_{\text{net}} = \max\!\left(0,\; -\frac{1}{T}\sum_{t=0}^{T-1} \Delta V_t\right), \qquad \mathcal{E}_{\text{nats}} = \mathcal{E}_{\text{contraction}} \cdot \ln 2$$

#### Axis Score
- When Jacobians/operators are present: $s_{\text{landauer}} = 1 - \exp(-\mathcal{E}_{\text{contraction}})$ (yields $0.0$ for unitary operators where all $\sigma_i = 1$, and $> 0.5$ for contractive maps erasing $\ge 1$ bit/step).
- When trajectory is present without Jacobians: combines empirical log-norm contraction $\max(0, -\text{mean}_t \log_2(\Vert x_{t+1}\Vert/\Vert x_t\Vert))$ and preimage erasure $E_{\text{preimage}}$.
- When only a discrete stream is present: reports normalized conditional-entropy drop $(H_1 - h_{\text{cond}}^{(k_{\max})}) / \log_2 b$ alongside exact block entropy rates, noting no physical state-space contraction operator was supplied.

#### Complexity & Failure Modes
- **Complexity:** $O(T d^3 + k_{\max} N)$.
- **Failure modes:** Plug-in Shannon entropy underestimates true entropy when $b^k \sim N$ (mitigated by capping $b^{k_{\max}} \le N / 20$ and reporting Miller–Madow bias-corrected $H_k^{\text{MM}} = H_k + \frac{m_k - 1}{2 N \ln 2}$).

---

### Regime 3: Automaticity & Self-Similar Stammering (`automaticity`, symbol `tau`)

**Module:** `transcendgram/analyzers/automaticity.py`

All computations operate strictly on exact integer digit sequences $w = (d_0, \dots, d_{N-1}) \in \{0, \dots, b-1\}^N$ with zero floating-point arithmetic.

#### Metrics & Formulas
1. **Exact Subword / Factor Complexity $p(n)$** (`EXACT` integer counts $p(n)$ and exact `Fraction` ratios $p(n)/n$ in witnesses; float64 scalar summaries `NUMERICAL_FLOAT64`; asymptotic growth classification `ASYMPTOTIC`):
   $$p(n) = \left|\{ w[i : i+n] : 0 \le i \le N - n \}\right|, \qquad 1 \le n \le n_{\max}$$
   Measure unsaturated growth ratio $R_p = \max_{1 \le n \le n_{\text{unsat}}} \frac{p(n)}{n}$ where $n_{\text{unsat}} = \min(n_{\max}, \max(4, \lfloor \frac{3}{4} \lfloor \log_b N \rfloor_{\text{int}} \rfloor))$ computed via exact integer powers $b^k \le N$ (zero IEEE-754 log rounding).
   - For periodic rationals: $p(n)$ is bounded ($p(n) \le P$ for exact period $P$).
   - For Thue–Morse $\tau$: $p_\tau(n) / n \le 10/3 \approx 3.333$ for all $n \ge 1$ (Brlek 1989).
   - For algebraic irrationals ($\sqrt{2}, \phi$): $\liminf p(n)/n = \infty$ (Adamczewski–Bugeaud 2007), so $p(n)/n$ grows exponentially across the unsaturated window ($p(10)/10 \approx 80$–$102$ for $N = 4096$).
2. **Exact Eventual-Periodicity Check** (`EXACT` within search bound; explicitly discloses `period_search_capped` when `max_period=256` is reached):
   Checks whether there exist preperiod $r \ge 0$ and period $P \ge 1$ ($r + 3P \le N$, $P \le \min(256, N/4)$) such that $w[i] = w[i + P]$ for all $r \le i < N - P$. Distinguishes rational/periodic words from non-periodic automatic words (crucial because the Adamczewski–Bugeaud transcendence hypothesis explicitly excludes eventually periodic words!).
3. **Adamczewski–Bugeaud Prefix-Stammering Witness Detection** (`EXACT` integer/Fraction witnesses on finite prefix):
   For every period $v \in \{1, \dots, \lfloor N / w_{\min} \rfloor\}$, compute exact equality mask $e_v[i] = \mathbb{1}[w[i] = w[i + v]]$. Every maximal contiguous run of `True` starting at $u$ of length $m$ defines an **exact prefix-stammering triple** $(U, V, w_{\text{exp}})$ with:
   $$|U| = u, \qquad |V| = v, \qquad w_{\text{exp}} = 1 + \frac{m}{v} \in \mathbb{Q}_{>1}, \qquad \text{lead\_ratio} = \frac{u}{v} \in \mathbb{Q}_{\ge 0}$$
   such that $U V^{w_{\text{exp}}}$ is an **exact prefix** of $w$.
   Filter for bounded lead-in ratio $u/v \le C_{\max}$ (default $C_{\max} = 4$) and exponent $w_{\text{exp}} \ge w_{\min}$ (default $w_{\min} = 1.5$), grouping dyadic scales via exact `v.bit_length() - 1` and separating **statistically significant non-random stammering** (excess match $m = (w_{\text{exp}} - 1)v \ge \lceil \log_b N \rceil_{\text{int}} + 6$, computed strictly with integer powers). For Thue–Morse of length $N = 4096$, exact dyadic witnesses $(u, v, w) = (2^k, 2^k, 2)$ appear across all scales with `max_excess_match` $\ge 1024$.
4. **Exact $k$-Kernel & Minimal DFAO Collapse** (`EXACT` replay state count on finite prefix $[0, N)$; explicitly discloses `dfao_search_capped` when `max_states=32` is reached; infinite-sequence automaticity `ASYMPTOTIC`):
   Computes the finite-prefix $k$-kernel $\mathcal{K}_k(w) = \{ (w[k^e n + r]) : e \ge 0, 0 \le r < k^e \}$ (default $k = b$, plus optional search over small $k$) via BFS equivalence closure requiring overlap $\ge L_{\min}$ (default $L_{\min} = \min(32, \max(16, N // 64))$), then runs Moore/Hopcroft state minimization and **verifies 0 mismatches across all $N$ symbols** when replaying the LSD base-$k$ DFAO.
   - Thue–Morse $\tau$: exact 2-state minimal DFAO, 0/N mismatches.
   - $\sqrt{2}, \phi, C_2, \Omega$: fails closure (`dfao_collapsed = False`).

#### Axis Score
- Periodic rational sequences are explicitly separated from non-periodic automaticity (periodic sequences get moderate-low automaticity score or flagged `is_periodic = True` while non-periodic $k$-automatic sequences with DFAO collapse + multi-scale Adamczewski–Bugeaud stammering + linear $p(n)$ achieve $s_{\text{automaticity}} \in [0.85, 1.0]$).
- Superlinear non-automatic sequences ($\sqrt{2}, C_2, \Omega$) score near $0.0$.

#### Complexity & Failure Modes
- **Complexity:** $O(N^2)$ bitwise comparison (vectorized in C via NumPy, ~5 ms for $N=4096$) + $O(n_{\max} N)$ factor hashing + $O(S_{\max} N)$ kernel BFS.
- **Failure modes:** A finite prefix of length $N$ cannot mathematically prove infinite-length $k$-automaticity or infinitely many stammering triples (a sequence could deviate at index $N+1$); hence finite-prefix witnesses are `EXACT` on $[0, N)$ while infinite-sequence automaticity claims remain `ASYMPTOTIC`. Also, an automatic sequence in base $k \ne b$ (by Cobham's theorem, multiplicatively independent bases) will not collapse under base-$b$ kernel testing unless $k$ is included in the candidate kernel bases.

---

### Regime 4: Algebraic Carry & Diophantine Rigidity (`diophantine`, symbol `sqrt(2), phi`)

**Module:** `transcendgram/analyzers/diophantine.py`

#### Metrics & Formulas
1. **Lazy Adaptive Continued-Fraction Expansion with Möbius-Inverse Resumption** (`EXACT` for certified `ComputableReal` / `Fraction`; `ASYMPTOTIC` for bare uncertified `mpf`):
   - For exact `Fraction(p, q)`: exact terminating Euclidean continued fraction $[a_0; a_1, \dots, a_m]$ (`cf_terminates_rational = True`).
   - For a `ComputableReal` under `PrecisionBudget(initial_prec_bits, max_prec_bits, max_refinements)`: maintains exact integer convergents $(p_{k-2}, q_{k-2}), (p_{k-1}, q_{k-1})$ and interval remainder $r_k$. At step $k$, attempts exact dyadic `certified_floor(r_k)` and tests whether $r_k - a_k$ straddles $0$. On any boundary straddle, escalates precision to $\max(2 \cdot \text{cur\_bits},\; 2\,\text{bit\_length}(q_{k-1}) + 128)$ (clamped to `max_prec_bits`), fetches a fresh `x_iv`, and jumps directly to step $k$ via the exact Möbius inverse without replaying steps $0 \dots k-1$:
     $$r_k = \frac{q_{k-2}\, x_{\text{iv}} - p_{k-2}}{p_{k-1} - q_{k-1}\, x_{\text{iv}}}$$
   - Termination semantics: `cf_terminates_rational = True` **only** for exact `Fraction` or certified exact zero; `None` (undecidable) whenever precision fuel is exhausted (`cf_fuel_exhausted = True`) or only a bare uncertified `mpf` was supplied; `False` when all `max_terms` resolve with strictly nonzero certified remainders.
   - Convergent gaps $|x - p_k/q_k|$, Lagrange constants $L_k = q_k^2 |x - p_k/q_k|$, and structured $b^r(b^s - 1)$ repulsion are evaluated directly in `mpmath.iv`, recording certified `[lo, hi]` interval witnesses while tagging float64 scalar summaries `NUMERICAL_FLOAT64`.
2. **Best Rational Approximation Gaps, Lagrange Margin & Irrationality Measure Proxy** (certified `[lo, hi]` interval witnesses; float64 scalar summaries `NUMERICAL_FLOAT64`; asymptotic measure `ASYMPTOTIC`):
   - Approximation gap: $\varepsilon_k = |x - p_k / q_k|$ evaluated strictly in `mpmath.iv` (or exact `Fraction`).
   - Convergent effective exponent: $\mu_k = -\frac{\ln \varepsilon_k}{\ln q_k}$ ($q_k \ge 2$). Report $\mu_{\text{proxy}} = \max_{q_k \ge 2} \mu_k$ and median. (By Roth's theorem, algebraic irrationals satisfy $\limsup \mu_k = 2$.)
   - Lagrange/Markov approximation constant (filtered strictly over non-integer convergents $q_k \ge 2$):
     $$L_k = q_k^2 \left|x - \frac{p_k}{q_k}\right| = q_k |q_k x - p_k|$$
     Compare $\min_{q_k \ge 2} L_k$ against Hurwitz's supremum $L_\phi = 1 / \sqrt{5} \approx 0.4472136$:
     $$B_{\text{rigid}} = \min\!\left(1.0,\; \frac{\min_{q_k \ge 2} L_k}{1/\sqrt{5}}\right) \in [0, 1]$$
     For $\phi$: $B_{\text{rigid}} \approx 0.979$; for $\sqrt{2}$: $B_{\text{rigid}} \approx \sqrt{5}/(2\sqrt{2}) \approx 0.791$; for $\pi$: $B_{\text{rigid}} \approx 0.0076$ (due to $a_4 = 292$, $355/113$); for $C_2$: $B_{\text{rigid}} \to 0$; for rationals: $0.0$.
   - Khinchin geometric mean $K_M = \left(\prod_{k=1}^M a_k\right)^{1/M}$ (for comparison to Khinchin's constant $K_0 \approx 2.685452$).
3. **Structured $b^r(b^s - 1)$ Rational Repulsion** (certified `mpmath.iv` interval witness, refining if $q \cdot x_{\text{iv}}$ straddles a half-integer; float64 scalar summary `NUMERICAL_FLOAT64`):
   Measures $\min_{r, s} \left( q_{r,s}^2 \min_{p \in \mathbb{Z}} \left|x - \frac{p}{b^r(b^s - 1)}\right| \right)$ over bounded $(r, s)$ ($q_{r,s} = b^r(b^s - 1)$), quantifying resistance to low-state periodic rational approximations.
4. **Superlinear Factor-Complexity Evidence** (`NUMERICAL_FLOAT64` summary / `ASYMPTOTIC` divergence):
   Normalized superlinearity index from unsaturated $p(n)/n$: confirms non-automatic growth ($p(n)/n \gg C_{\text{auto}}$).
5. **Carry / Communication-Depth Proxy** (`EMPIRICAL_PROXY`):
   For the base-$b$ integer mantissa $M_K = \sum_{j=0}^{K-1} d_j b^{K-1-j}$ (with $K = \min(N, 512)$), computes exact carry-chain propagation statistics in base-$b$ squaring $M_K^2$ and low-to-high bit sensitivity (how many output positions change when toggling the least-significant mantissa digit, capturing global carry coupling across scales).

#### Axis Score
Combines superlinear complexity evidence (when digits are supplied), Diophantine badly-approximable rigidity $B_{\text{rigid}}$, bounded partial quotient indicator $\frac{1}{1 + \log_2(\max a_k)}$, and Roth proximity $\exp(-|\mu_{\text{proxy}} - 2|)$. Rationals score $0.0$; $\phi$ and $\sqrt{2}$ score high ($\gtrsim 0.75$–$0.95$); $\tau$ and $C_2$ score low.

#### Complexity & Failure Modes
- **Complexity:** $O(M \cdot \text{mul}(\text{dps}))$ for $M$ certified partial quotients + $O(K^2)$ integer carry depth.
- **Failure modes:** Numbers supplied only as IEEE-754 `float64` have at most ~15 decimal digits ($\sim 12$–$15$ reliable CF terms); always supply exact `Fraction`, `mpmath.mpf`, or `mpmath.iv.mpf` at high `dps` for reliable Diophantine diagnostics. Bounded partial quotients are observed only up to the certified prefix $M$.

---

### Regime 5: Normality vs. Algorithmic Compressibility (`decoy`, symbol `C_2`)

**Module:** `transcendgram/analyzers/decoy.py`

#### Metrics & Formulas
1. **Multi-Order Borel Normality Discrepancy** (`EXACT` finite frequencies; normality indicator `ASYMPTOTIC`):
   For orders $k = 1, \dots, k_{\max}$ where $k_{\max} = \min(6, \max(1, \lfloor \log_b(N / (10 k)) \rfloor))$:
   - Overlapping **Total Variation Distance**:
     $$\text{TV}_k = \frac{1}{2} \sum_{w \in \Sigma^k} \left| \hat{p}_{\text{slide}}(w) - b^{-k} \right| \in [0, 1]$$
   - Non-overlapping **Chi-Square Goodness-of-Fit** (independent blocks under i.i.d. uniform null):
     $$\chi^2_k = \sum_{w \in \Sigma^k} \frac{(O_w - E_k)^2}{E_k}, \qquad E_k = \frac{\lfloor N/k \rfloor}{b^k}, \qquad p_k = 1 - F_{\chi^2_{b^k - 1}}(\chi^2_k)$$
     *Note:* Champernowne $C_2$ is proven Borel normal ($\text{TV}_k(N) \to 0$), yet its prefix discrepancy decays at the slow logarithmic rate $\Theta(1 / \log N)$ (Schiffer 1986; Nakai–Shiokawa 1992). Therefore `borel_low_order_pass` evaluates low-order $\text{TV}_k$ uniformity separately from the stricter $O(N^{-1/2})$ i.i.d. `iid_chi2_low_order_pass` indicator.
   - Aggregate normality score: $S_{\text{norm}} = \max\!\left(0,\; 1 - \left(0.7 \max_{1 \le k \le k_{\max}} \text{TV}_k + 0.3 \overline{\text{TV}}\right)\right) \in [0, 1]$ (weighting $\max_k \text{TV}_k$ heavily because Borel normality requires uniformity across all orders $k$).
2. **Lempel–Ziv Complexity (LZ76 and LZ78)** (`EXACT` parsing counts; asymptotic rate `ASYMPTOTIC`):
   - **LZ76 exhaustive parsing count** $c_{\text{LZ76}}(w)$ and Kaspar–Schuster normalized complexity:
     $$C_{\text{LZ76}}(w) = \frac{c_{\text{LZ76}}(w) \cdot \log_b N}{N}$$
   - **LZ78 dictionary parsing count** $c_{\text{LZ78}}(w)$ and normalized complexity $C_{\text{LZ78}}(w) = \frac{c_{\text{LZ78}}(w) \cdot \log_b N}{N}$.
   - *Crucial theorem (Schnorr–Stimm 1972; Dai–Lathrop–Lutz–Mayordomo 2004):* Any Borel-normal sequence (including $C_2$) has finite-state (LZ78) compression rate $1.0$ asymptotically, and pure substring LZ76 on $C_2$ remains $\Theta(1)$ because every $\ell$-bit integer is distinct. Therefore, unmasking a normal decoy mathematically requires a **beyond-finite-state lossless MDL model**.
3. **Round-Trip-Verified Grammar & MDL Lossless Upper Bounds** (`EMPIRICAL_PROXY` upper bound on $K(w)$):
   - **Re-Pair Straight-Line Grammar (SLP)** (`repair_ratio`): iteratively replaces the most frequent digram until none repeats; counts exact prefix-free rule + residual encoding bits (round-trip verified). Collapses automatic/morphism streams like $\tau$.
   - **Piecewise Fixed-Width Delta / Arithmetic-Progression MDL** (`delta_mdl_ratio`): greedily encodes runs of $w$-digit chunks with constant modular delta $(v_j - v_{j-1}) \bmod b^w$ using Elias-gamma framed headers (round-trip verified). Collapses counter/concatenation normal decoys like $C_2$ to $O((\log N)^2 / N)$ ($\approx 0.037$ at $N = 8192$ bits) while leaving pseudorandom $\Omega$-proxies at $\ge 1.0$.
   - **General-purpose lossless codecs** (`zlib`, `bz2`, `lzma`): standard LZ77/BWT/range-coded baselines.
   - Best verified MDL ratio:
     $$r_{\text{MDL}} = \min\!\left(1.0,\; r_{\text{zlib}},\; r_{\text{bz2}},\; r_{\text{lzma}},\; r_{\text{repair}},\; r_{\text{delta\_mdl}}\right)$$
4. **Normality-vs-MDL Divergence (Decoy Witness)**:
   $$D_{\text{decoy}} = \max(0.0,\; S_{\text{norm}} - r_{\text{MDL}}) \in [0, 1]$$

#### Axis Score
$s_{\text{decoy}} = S_{\text{norm}} \cdot \max(0.0, 1.0 - r_{\text{MDL}})$ (or $D_{\text{decoy}}$ weighted by normality pass gate so non-normal compressible sequences like periodic rationals or $\tau$ score LOW, truly normal incompressible $\Omega$-proxies score near $0.0$, and normal compressible decoys like $C_2$ score HIGH $\gtrsim 0.85$!).

#### Complexity & Failure Modes
- **Complexity:** $O(N \log N)$ for normality & LZ78, $O(N \cdot w_{\max})$ for delta-MDL, $O(N \log N)$ for Re-Pair and LZMA.
- **Failure modes:** Cryptographically hard normal decoys (e.g., AES-CTR output, whose Kolmogorov complexity is $O(1)$ given the key!) cannot be compressed in polynomial time by any domain-agnostic compressor; such streams fall beyond the polynomial-time MDL horizon into Regime 8 (`EMPIRICAL_PROXY`).

---

### Regime 6: Continuous-to-Discrete Snag (`discretization`, symbol `gamma`)

**Module:** `transcendgram/analyzers/discretization.py`

#### Metrics & Formulas
1. **Euler–Maclaurin Discretization Remainder** (`NUMERICAL_FLOAT64` finite sum minus integral; `ASYMPTOTIC` expansion):
   Given discrete series $f_1, \dots, f_N$ and continuous integral $I_N = \int_1^N f(t)\,dt$ (exact when supplied, trapezoidal baseline otherwise):
   $$\Delta_N = \sum_{k=1}^N f_k - I_N, \qquad R_N^{\text{trap}} = \Delta_N - \frac{f_1 + f_N}{2}$$
   For the canonical harmonic series $f(k) = 1/k$ with $I_N = \ln N$:
   $$\Delta_N = H_N - \ln N = \gamma + \frac{1}{2N} - \frac{1}{12 N^2} + O(N^{-4})$$
   and the Euler–Maclaurin extrapolated constant $\hat{\gamma}_N = H_N - \ln N - \frac{1}{2N} + \frac{1}{12 N^2}$ matches $\gamma$ to $O(N^{-4})$.
2. **Continuous-vs-Quantized Residual Overhang** (`NUMERICAL_FLOAT64` complex/real L2 residual; `EXACT` prime-factor base-$b$ grid termination for exact `Fraction`):
   - For continuous sequence $(x_t)$ vs quantized $(\hat{x}_t)$ (preserving full complex phase error via $r_t = x_t - \hat{x}_t \in \mathbb{C}$, never $|x_t| - |\hat{x}_t|$):
     $$r_t = x_t - \hat{x}_t, \qquad \eta_{\text{rms}} = \frac{\sqrt{\frac{1}{N}\sum |r_t|^2}}{q / \sqrt{12}}, \qquad \eta_{\text{rel}} = \frac{\Vert x - \hat{x}\Vert_2}{\max(\Vert x\Vert_2, 10^{-30})}$$
   - For an exact `Fraction(p, q)`: exact prime-factor divisibility test dividing out $\gcd(q, b)$ until coprime certifies `terminates_on_base_grid` (`EXACT`) for arbitrary denominators (e.g. $2^{-65}$). For non-`Fraction` `ComputableReal`, mantissa overhang $b^k x - \lfloor b^k x \rfloor$ is evaluated in `mpmath.iv` and `terminates_on_base_grid` returns `None` (undecidable from finite scales).
3. **Threshold Boundary-Margin & Support-Flip Sensitivity** (`NUMERICAL_FLOAT64` on supplied sequence and thresholds $\Theta$):
   $$m_t = \min_{\theta \in \Theta} |x_t - \theta|, \qquad m_{\min} = \min_t m_t, \qquad S_{\text{flip}}(\epsilon) = \frac{1}{N} \left|\{ t : m_t \le \epsilon \}\right|$$
   Evaluated across perturbation radii $\epsilon \in \{10^{-6}, 10^{-4}, 10^{-2}, 10^{-1}\} \cdot \sigma_{\text{scale}}$.

#### Axis Score
Combines Euler–Maclaurin normalized overhang (when integral pair present), quantized residual overhang, and boundary-flip sensitivity $S_{\text{flip}}(\epsilon)$. Exact grid-aligned discrete signals with zero overhang and safe threshold margins score near $0.0$; continuous-to-discrete harmonic sums (`gamma`) and boundary-hugging quantized trajectories score high.

#### Complexity & Failure Modes
- **Complexity:** $O(N \log |\Theta|)$ or $O(N |\Theta|)$.
- **Failure modes:** Without a supplied continuous integral or quantization grid, default uniform quantization grid inference depends on dynamic range; always pass explicit `continuous_integral`, `quantized_values`, or `thresholds` for domain-exact Phase-2 snag measurements.

---

### Regime 7: Bifurcation & Chaos (`bifurcation`, symbol `delta`)

**Module:** `transcendgram/analyzers/bifurcation.py`

#### Metrics & Formulas
1. **Finite-Time Lyapunov Exponent (FTLE) Spectrum** (`ASYMPTOTIC` Lyapunov estimator via raw float64 Benettin QR without hidden zero-snapping; local expansion std `NUMERICAL_FLOAT64`):
   For per-step Jacobians $(J_t)_{t=0}^{T-1} \in \mathbb{R}^{d \times d}$ (or $\mathbb{C}^{d \times d}$), via Benettin QR decomposition $Q_{t+1} R_{t+1} = J_t Q_t$ with $Q_0 = I_d$, $R_{t+1, ii} \ge 0$:
   $$\lambda_i^{(T)} = \frac{1}{T} \sum_{t=0}^{T-1} \ln \max(R_{t+1, ii}, \varepsilon), \qquad i = 1, \dots, d$$
   For 1D maps ($d = 1$): $\lambda^{(T)} = \frac{1}{T} \sum_{t=0}^{T-1} \ln \max(|J_t|, \varepsilon)$.
   Fallback when Jacobians are absent: Rosenstein nearest-neighbor divergence estimator (`EMPIRICAL_PROXY`).
2. **Jacobian Spectral Radius & Period-Doubling Onset** (`NUMERICAL_FLOAT64` up to `max_exact_steps=2048`; `ASYMPTOTIC` with explicit `subsampled=True` and `sample_stride` disclosure when exceeded):
   $$\rho(J_t) = \max_j |\nu_j(J_t)|, \qquad d_{-1}(M) = \min_j |\nu_j(M) + 1|$$
   For a periodic orbit of detected period $p$, evaluate the cycle monodromy matrix $M_p = J_{p-1} \cdots J_0$ and its eigenvalue proximity to $-1$ (flip / period-doubling bifurcation criterion: $\nu = -1$).
3. **Parameterized Sweep & Feigenbaum Scaling Ratio Estimation** (`ASYMPTOTIC`):
   Given a parameterized family $(f_\mu, J_\mu, x_0, \{\mu_m\})$:
   - Detect attractor periods $p(\mu)$ and cycle multipliers $\Lambda_p(\mu)$ across the sweep.
   - Identify period-doubling crossings $p \to 2p$ where the real eigenvalue crosses $-1$, refine each bifurcation point $\mu_k$ via bracketed root-finding / period-doubling bisection, and compute:
     $$\hat{\delta}_k = \frac{\mu_k - \mu_{k-1}}{\mu_{k+1} - \mu_k}$$
   For the logistic map $f_\mu(x) = \mu x(1 - x)$, this detects $\mu_1 = 3.0$, $\mu_2 = 1 + \sqrt{6} \approx 3.44949$, $\mu_3 \approx 3.54409$, $\mu_4 \approx 3.56441$, $\mu_5 \approx 3.56876$, yielding $\hat{\delta}_4 \approx 4.668$ (within $0.03\%$ of $\delta \approx 4.6692016$).

#### Axis Score
Separates stable contractive orbits ($\lambda_{\max} < 0$, far from $-1$: near $0.0$) and neutral unitary rotations ($\lambda_{\max} = 0$, $\text{std}(\ln|J_t|) = 0$, away from $-1$: near $0.0$) from period-doubling bifurcation onset ($d_{-1} \to 0$: $\sim 0.5$–$0.75$) and sensitive chaos ($\lambda_{\max} > 0$: approaching $1.0$).

#### Complexity & Failure Modes
- **Complexity:** $O(T d^3)$ for QR FTLE + $O(M_{\text{sweep}} \cdot T_{\text{settle}})$ for parameter sweeps.
- **Failure modes:** Near bifurcation thresholds (critical slowing down), finite burn-in may slightly shift detected period transitions; refined root-finding on the periodic-orbit multiplier eliminates transient bias. Supercritical vs subcritical bifurcations in high-dimensional systems require careful initial-condition basins.

---

### Regime 8: Incompressibility / Oracle Horizon (`incompressibility`, symbol `Omega`)

**Module:** `transcendgram/analyzers/incompressibility.py`

> **Uncomputability Boundary:** Exact Kolmogorov complexity $K(x)$ and Chaitin's halting probability $\Omega$ are mathematically **uncomputable**. Every metric below is strictly tagged `EMPIRICAL_PROXY`.

#### Metrics & Formulas
1. **Multi-Compressor Minimum Description Ratio** (`EMPIRICAL_PROXY`):
   Evaluates five independent, lossless, round-trip-verified compressors on the exact symbol stream $w$ of length $N$ over alphabet size $b$:
   - `zlib` (DEFLATE, level 9)
   - `bz2` (Burrows–Wheeler + Huffman, level 9)
   - `lzma` (LZMA range coder)
   - `repair_grammar` (Re-Pair straight-line grammar)
   - `delta_mdl` (Adaptive piecewise fixed-width delta MDL)
   $$r_{\min} = \min_{c \in \mathcal{C}} \frac{L_c(w)}{N \log_2 b}, \qquad \tilde{r}_{\min} = \min(1.0, r_{\min})$$
   Because every codec in $\mathcal{C}$ defines a prefix-free lossless encoding (verified by exact decode), $L_c(w) + O(1)$ is a valid computable **upper bound** on $K(w)$.
2. **NIST SP 800-22 Statistical Randomness Battery** (`EMPIRICAL_PROXY`, on binary representation):
   - Monobit Frequency Test (NIST 2.1)
   - Block Frequency Test (NIST 2.2)
   - Runs Test (NIST 2.3)
   - Discrete Fourier Transform Spectral Test (NIST 2.6)
   - Approximate Entropy / 2-block Serial Test (NIST 2.11–2.12)
   - Cumulative Sums Forward/Backward Test (NIST 2.13)
   Reports per-test $p$-values and pass rate $P_{\text{NIST}} \in [0, 1]$ at significance level $\alpha = 0.01$.

#### Axis Score
$$s_{\text{incompressibility}} = \tilde{r}_{\min} \cdot (0.7 + 0.3 \cdot P_{\text{NIST}}) \in [0, 1]$$
Gating by $\tilde{r}_{\min}$ ensures statistical decoys like $C_2$ (high $P_{\text{NIST}}$, tiny $\tilde{r}_{\min}$) receive low incompressibility scores while $\Omega$-proxies (high $P_{\text{NIST}}$ and $\tilde{r}_{\min} \approx 1.0$) score near $1.0$.

#### Complexity & Failure Modes
- **Complexity:** $O(N \log N)$ across codecs and FFT/NIST tests.
- **Failure modes:** (1) Short streams ($N < 512$) incur compressor header overhead that inflates $r_{\min}$ toward $1.0$; use $N \ge 2048$ (default $4096$–$8192$) for clean separation. (2) Computable constants with algebraically/analytically simple generators ($\pi, e, \sqrt{2}$) appear empirically incompressible to general-purpose compressors; they are distinguished via Regimes 1, 4, and 6 rather than Regime 8.

---

## 4. Phase-2 Extension Architecture

Phase 1 exposes four domain-agnostic `@runtime_checkable` protocols in `transcendgram/adapters.py`:
- `BitStreamAdapter`
- `RealSequenceAdapter`
- `TrajectoryAdapter`
- `OperatorAdapter`

Downstream Phase-2 applications (e.g., neural layer telemetry, dynamical optimizers, symbolic transducers, financial/physical time series) implement these protocols and pass them to `transcendgram.profile(...)` without modifying any module inside `transcendgram/analyzers/`.
