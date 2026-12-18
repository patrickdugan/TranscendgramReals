# ATG-31: residual-checked Krylov damping with secant trace control

2026-12-15. Status: BROAD_SPECTRUM_BRACKETS_PARTIAL_PASS; DENSE_FALLBACK_QUALIFIED_ON_PANEL; MATRIX_FREE_COST_GATE_REJECTS_TESTED_SHAPES.

Parent e157508cb13931dac5180a4cf6465ad528e3a9a7 (ATG-30). Continued in TranscendgramReals draft PR #2. Destination AGENTS.md lookup returned 404. CPU-only public synthetic linear algebra. No model weights, actual training momentum, QPU, GPU/TPU job or production optimizer modification.

## 1. Residual-checked shifted solves

For represented real momentum X use G=X^T X/tr(X^T X), transposing first if needed. For lambda>0 set A=G+lambda I and F_lambda=G A^(-1). For a matrix Z of L Rademacher columns and any proposed solution Y to AY=Z, define

    v=2<Z,Y>-<Y,AY>,
    E=Z-AY.

Completing the square gives the exact identity

    tr(Z^T A^(-1) Z)=v+tr(E^T A^(-1) E).

As 0 <= A^(-1) <= lambda^(-1) I and ||Z||_F^2=nL,

    n-lambda v/L-||E||_F^2/L
       <= tr(Z^T F_lambda Z)/L
       <= n-lambda v/L.

The bound works for any proposed Y, including solutions from a numerically inaccurate Lanczos recurrence. No claim of computed Lanczos orthogonality, exact Gaussian quadrature, or a priori convergence is needed. A fixed batched scalar Lanczos proposal stores the basis and tridiagonal matrices for reuse at two damping endpoints. Direct Gram applications and the ATG-30 FP64 error ledger bound each endpoint's quadratic value and residual. This is separate from the sampling error of a trace estimate.

The code uses Fraction scalar bounds for dot-product errors, subtraction, Gram-application error and residual-square upper bounds. It inherits the ATG-30 model: ordinary FP64 round-to-nearest error bounds for finite operations, without harmful underflow/overflow; represented input is the mathematical input. BLAS/device implementations are not formally verified and these routines are not hardened for arbitrary extreme input. The Lanczos and small solve outputs are proposals; the residual is checked independently. Exact endpoints are serialized as rational strings; displayed float endpoints are diagnostics. This is a reference check, not a standalone replay certificate.

## 2. Secant control variate and probability ledger

For any certified upper bound c on the spectrum of G, put beta=1/(c+lambda). Then H=F_lambda-beta G satisfies 0<=H<=h I, where

    h=(1-sqrt(lambda/(c+lambda)))^2.

This follows by maximizing x/(x+lambda)-x/(c+lambda) on [0,c]. Because tr(G)=1 exactly, tr(F_lambda)=beta+tr(H). Reuse the validation Gram product to bound the sample contribution tr(Z^T G Z)/L; subtract it with beta and add back the exact trace. The code bounds h above using a downward-verified square root.

For the spectral cap, use 64 pilot signs and four fixed powers G^j, j=1,...,4. The ATG-30 lower-tail result with eta=3/4 gives, for each fixed power, failure probability at most exp(-6) for

    ||G^j Z||_F^2 >= L(1-eta) tr(G^(2j)).

Hence c_j <= 1 can be updated from an upper bound on ||G^j Z||_F and a checked upward 2j-th root, taking the minimum of valid caps. More precisely the candidate cap is min(1,(upper_norm^2/[L(1-eta)])^(1/(2j))); on the good event it is >= the largest eigenvalue. Propagate numerical power errors e_j <= e_application+c_(j-1)e_(j-1), using the preceding certified cap. The union bound over powers covers their shared probes and recursive error estimates, with probability of any invalid cap <=4 exp(-6).

Choose two endpoints with a separate numerical Lanczos pilot using the first 16 columns from this cap group. The proposal uses the trace-one control variate and root target r=n/4. Endpoints approximately .95 and 1.05 times the proposed root are fixed before drawing an independent set of 256 validation signs. Clip the upper endpoint at the deterministic upper bound 3/n. Check a/b >=361/400 and a>0 for the ATG-29 ideal direction-error guarantee. The resulting bracket need not be accepted.

For PSD K<=hI and a single sign vector z, the upper-tail moment generating function of z^T K z is bounded by that of a standard Gaussian quadratic form: introduce an independent Gaussian g to write exp(t z^T K z)=E_g exp(sqrt(2t) g^T K^(1/2)z), then use cosh(x)<=exp(x^2/2). For L independent signs this and the Gaussian determinant moment generating function give

    Pr[mean(z^T K z)-tr(K) >=
       2 sqrt(h tr(K) t/L)+2 h t/L] <= exp(-t),

using tr(K^2)<=h tr(K). To certify R(a)>=r, test the null tr(H)<r-beta using its known upper bound r-beta in the margin. To certify R(b)<=r, apply the same upper-tail result to hI-H under the null tr(H)>r-beta. Since sign norms are exactly n, the sample of the complement follows from the same sample. Deterministically trivial thresholds and the analytic trace-one upper endpoint can be resolved without a statistical test. The code uses t=4 and checks scalar inequalities with Fraction and outward square-root bounds. The two tests can share validation probes; they must not choose new endpoints based on their validation outcomes without a new confidence argument.

Conditional on the FP64 model and ideal independent signs, the probability of a false accepted bracket for one invocation is bounded by

    4 exp(-6)+2 exp(-4) = 0.046546... < .05.

On an accepted bracket the upper endpoint enforces the ideal norm target and relative Frobenius direction error <=5%. This guarantee is per invocation, not simultaneous across an optimizer trajectory or across the sensitivity panel. The plain trace comparator also uses the cap and the same two endpoints, but no secant control; it is diagnostic only, not an additional selection route under this failure budget. The experiment uses seeded PRNGs and does not establish empirical coverage.

## 3. A separately checked dense fallback

Form the FP64 matrix X^T X/t_hat, where t_hat is the computed trace normalization. Compute numerical eigenpairs and check their residual reconstruction and orthogonality defect as in ATG-30. Here bound the Gram-product and reconstruction errors for X^T X/t_hat first. The unknown true normalization multiplies all its eigenvalues by a positive factor in [1-g,1+g], g=gamma_(2mn+2). Keep this as a scalar interval rather than an additive eigenvalue error. This matters for a very small tail eigenvalue in a concentrated spectrum. Weyl and the polar correction to the computed eigenvector basis then give eigenvalue intervals, clipped to [0,1]. For each candidate damping endpoint sum the monotone scalar rank function with per-term dyadic outward rounding at 48 bits. Accept only if both endpoint checks and the direction-error ratio pass. Under the same finite-precision model the dense check is deterministic. The rank-deficient negative control fails the positive root gate.

This does not implement a certified numerical matrix inverse square root or a complete optimizer update. An unqualified dense result is a rejection, not permission to use it. The reference routing function uses a conservative nominal GEMM-work preflight. A matrix-free Gram product on L columns uses approximately 4mnL operations, versus 2mn^2 for forming Gram. With defaults, the worst-case number of Gram column applications is

    4*64 + 16*(16+256) + 2*256 = 5120.

The gate attempts Krylov only if 2*5120<=n, otherwise routes directly to dense. This simple count ignores dense eigensolve and validation overhead, bandwidth, memory and actual device performance. It is a conservative arithmetic cutoff, not a learned or optimal latency policy. The route is smoke-tested; large-shape costs below use the measured dense and selector components separately.

## 4. CPU panel

Three rectangular shapes 512x128, 2048x512, 4096x1024; five ATG-30 weighted-Hadamard spectra; one seed 3100; 64 cap probes, 16 pilot probes, 256 validation probes, 16 Krylov steps and target n/4. All 15 dense brackets qualified, and all eight accepted Krylov brackets enclosed the independent known-spectrum numerical root. No true momentum data. The reported oracle uses the fixture spectrum only for evaluation, not certification or endpoint choice.

| n | Profile | Secant Krylov | Plain trace | Checked dense | Krylov ms | Dense ms |
|---:|---|---|---|---|---:|---:|
|128|Flat|pass|pass|pass|66.47|3.93|
|128|Moderate|fail|fail|pass|44.30|7.74|
|128|Spike|fail|fail|pass|42.90|5.90|
|128|Twolevel|fail|fail|pass|44.15|5.78|
|128|Geometric|fail|fail|pass|40.48|6.56|
|512|Flat|pass|pass|pass|436.78|54.67|
|512|Moderate|pass|fail|pass|505.10|70.01|
|512|Spike|fail|fail|pass|688.51|93.52|
|512|Twolevel|fail|fail|pass|727.07|69.03|
|512|Geometric|pass|fail|pass|1010.84|178.02|
|1024|Flat|pass|pass|pass|3675.28|639.46|
|1024|Moderate|pass|pass|pass|3176.76|595.21|
|1024|Spike|fail|fail|pass|2214.19|444.54|
|1024|Twolevel|pass|pass|pass|1967.24|449.89|
|1024|Geometric|pass|fail|pass|2757.13|647.88|

In particular, the control variate turns the two larger broad geometric spectra into accepted brackets where the plain trace test and ATG-30 isotropic residual approach failed. In accepted nonflat cases the proposed interval implies an ideal direction-error ceiling of about 4.8811%. Flat cases use the analytic upper endpoint and imply about 2.5321%. This is a conditional scalar guarantee, not a measured learning result.

The initial dense implementation charged normalization error additively and failed the largest spike. Rechecking with the multiplicative normalization interval reduced the additive radius to about 7.076e-10 and qualified it at lambda_* about 4.488e-8. This was a development improvement on the same fixtures, not an independent holdout.

Single CPU timings, one BLAS/OMP thread, fixed order and no claim of repeated latency statistics. The selector includes cap, pilot, validation, basis storage, residual checks and rational arithmetic. The dense path includes eigensolver, reconstruction/defect checks and rational endpoint tests. Across all 15 cases the selector costs 17397.19 ms, dense 3272.15 ms, and a hypothetical attempt-first route with dense fallback after failures costs 18030.27 ms (5.51x the direct checked-dense cost). The nominal GEMM-work gate would send every tested shape directly to dense. This is useful negative evidence for full Krylov-based scalar selection at these sizes.

## 5. Sensitivity on 4096x1024 geometric spectrum

Separate single-run diagnostics, same root seed, nine combinations of validation probe count and Krylov depth. Cap and pilot count fixed, pilot and validation depth varied together. Changes in array shape change the PRNG draws, so these are not strictly nested probe samples.

| Probes | Steps | Qualified | Maximum residual-square term in rank enclosure | Selector ms |
|---:|---:|---|---:|---:|
|64|4|no|6.0636429|399.03|
|64|8|no|.0175149|658.83|
|64|16|no|.0000002|1125.91|
|128|4|no|5.9923155|654.09|
|128|8|no|.0173989|953.96|
|128|16|no|.0000002|1767.72|
|256|4|no|5.9870270|1019.78|
|256|8|yes|.0173561|1309.96|
|256|16|yes|.0000002|2134.22|

The residual term here is ||E||^2/L with outward numerical error. At 64 and 128 probes, increasing from 8 to 16 steps reduces the solve residual by orders of magnitude but does not resolve the confidence margin. At 256 probes, eight steps suffice on this fixture. The eight-step route still requires 2944 Gram column applications (5.75x nominal Gram formation work for n=1024). Neither accepted sensitivity setting passes the conservative preflight. No post-hoc choice among these nine trials is covered by the single-invocation failure budget.

## 6. Reproduction

From research/dg-atg-rl/atg13:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q quadrature31.py sketch30.py damping29.py spectral28.py
    python -m py_compile quadrature31.py
    for i in 0 1 2; do OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python quadrature31.py "$i"; done
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python quadrature31.py sensitivity

Actual local targeted combined run: 8 passed in 1.10 s (two new and six prior). Tests include exact rational resolvent checks for arbitrary and Krylov trial solutions, cap and secant inequality checks, dense/routing smoke tests and a rank-deficient rejection. All 15 panel rows and nine sensitivity cases executed and parsed. One combined invocation timed out after completing the main panel; sensitivity was rerun in three bounded groups. Final source adds exact endpoint strings, the cost gate and a sensitivity CLI after the timed experiments; numerical algorithms are unchanged and the final targeted tests passed. Generated JSON is local only. Git blob 48e3492723e50b029e9f1519846de8800837448f; SHA256 f826708e8b82a27d4a17e00f0bdaa0f47d2ef5bcb12f6437c632985019cdc359. Remote source commit 18ad524330c1e175f909b139552bfa97b8604d19 matched the local blob. Full archive checkout remains blocked by DNS (git ls-remote); Ruff is unavailable. No archive-wide test or CI claim. The sampling and finite-precision assumptions require separate native validation.

## 7. Next gate

Keep the fast ATG-30 structured-spectrum route separate. Rather than spend thousands of Gram column applications just to select one damping scalar, investigate reuse of the Gram and polynomial operations already paid for by the full Muon direction computation. Compare shared polynomial trace/direction approximation with certified dense and structured reference routes, charge complete optimizer-direction cost, and use a separate operator-approved real momentum replay. A small explicit quantum moment circuit and preparation/measurement ledger remain outstanding; the present classical results do not supply quantum advantage evidence. The ATG-27 moving-reference comparison also remains deferred. All conclusions here are elementary linear algebra and concentration, independent of Schanuel.
