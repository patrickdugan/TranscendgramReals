# ATG-28: spectral damping and the cost of quantum-accessible rank estimation

2026-12-15. Status: SPECTRAL_MOMENT_BOUNDS_PASS; IDEAL_SPECTRAL_ACCESS_DIAGNOSTIC_COMPLETE; NO_QUANTUM_ADVANTAGE_OR_OPTIMIZER_PROMOTION.

Parent: 29cfef4916dd915ba7fe945356ef2f0c5e0bc16e (ATG-27). Continuation in TranscendgramReals. No AGENTS.md at the destination branch root. CPU-only synthetic linear algebra. This addresses the quantum/tensor direction in the ATG-27 continuation gate. The scheduled moving-reference TV-control comparison is deferred.

## 1. A scalar control target for damped Muon

Let M be a nonzero gradient or momentum matrix and G=M^T M/||M||_F^2 on the smaller Gram dimension n (transpose M first if needed). G is positive semidefinite with trace one. Write its eigenvalues p_i>=0, sum p_i=1. For the regularized polar direction D=M(M^T M+epsilon^2 I)^(-1/2), set lambda=epsilon^2/||M||_F^2>0. Then

    ||D||_F^2 = R(lambda) = sum_i p_i/(p_i+lambda).

This is a scalar effective-rank budget for the damped direction. R is strictly decreasing for M nonzero, with limits rank(M) and zero at lambda=0+ and infinity respectively. Every target r strictly between zero and rank(M) admits a unique positive damping coefficient. This does not establish that such a norm target improves optimizer learning.

The normalized Gram defines a density operator. Its spectrum supplies a precise hypothetical quantum-accessible observable:

    |M> = sum_ij M_ij |i>|j>/||M||_F,
    reduced state on the column register = G (for real M),
    h_lambda(x)=lambda/(x+lambda),
    E_{J~p}[h_lambda(p_J)] = lambda R(lambda).

An ideal spectral measurement that returns eigenvalue p_J with probability p_J gives an unbiased scalar estimate of R by averaging h_lambda(p_J)/lambda. Alternatively, an ideal eigenvalue-controlled rotation with success probability h_lambda(p_J) gives a Bernoulli observation of mean mu=lambda R. These are stipulated access models, not implemented quantum circuits. Loading a classical dense gradient, coherent spectral access to the reduced state, precision costs, circuit depth, noise, reset, measurement and communication all require explicit accounting. A purification alone does not provide a free spectral oracle. The experiment below samples from an already known classical spectrum, so its synthetic shot counts cannot establish quantum wall-time or gate advantage. It only tests scalar damping selection; it does not output the full matrix D.

## 2. Cheap classical moment bounds

For purity P=tr(G^2)=sum p_i^2, Jensen under the size-biased spectral law gives

    R(lambda) = E_{J~p} [1/(p_J+lambda)] >= 1/(P+lambda).

Concavity of x/(x+lambda) under the uniform distribution over n indices gives

    R(lambda) <= n/(1+n lambda).

Consequently, for a target r in (0,rank M), its unique damping solution lies in

    max(0,1/r-P) <= lambda_* <= 1/r-1/n.

For an exactly flat spectrum both bounds coincide. For a known prefix of eigenvalues, let s be the remaining spectral mass, v the remaining sum of squared eigenvalues, and m the number of remaining indices. The residual contribution obeys

    s^2/(v+lambda s) <= R_tail <= m s/(s+m lambda),

with zero contribution when s=0. The lower bound is Jensen with weights p_i/s; the upper bound is ordinary concavity. Thus a small exact spectral prefix and two moments can replace full spectral resolution in favorable spectra. If all residual eigenvalues are equal, the residual bounds coincide. In practice any estimated prefix and moments would require outward error bounds; the CPU reference uses FP64 known-spectrum inputs and validates inequalities with tolerances. No interval-certified numerical eigensolver or low-rank production kernel was run.

## 3. Error and observation cost

Assume the ideal spectral sample comes from the true size-biased law and each returned eigenvalue x is approximated by a nonnegative x' with |x'-x|<=eta lambda, 0<=eta<1. Then

    h_lambda(x)/(1+eta) <= h_lambda(x') <= h_lambda(x)/(1-eta).

Averaging proves the same multiplicative bounds for the systematic estimate of R. This is an absolute spectral-precision demand proportional to lambda. At lambda=1/n, eta=.01 asks for absolute eigenvalue error at most .01/n. It does not cover state-preparation or sampling-law error. If the eigenvalue-label distribution differs in TV by tau, bounded h in [0,1] gives a separate additive bias <=tau/lambda for R (with the ideal observable). A physical access protocol must budget both biases and random measurement error.

For any observation X of mean mu>0, variance v and centered absolute bound B, the standard two-sided Bernstein estimate gives sufficient independent sample count

    N >= log(2/delta) * (2v+(2/3)B e mu)/(e mu)^2

for relative error e with failure probability <=delta. Here e=delta=.05. We compare:
- Classical Rademacher trace estimator z^T F z, F=G(G+lambda I)^(-1). It is unbiased for R; variance 2 sum_{i!=j} F_ij^2 for real symmetric F. Since 0<=F<=I, 0<=z^T F z<=n, so B=n is valid. Each batch requires a Gram, factorization and solves.
- Ideal spectral observation h_lambda(p_J), mean lambda R, variance sum p_i(h_i-mu)^2, B=1.
- Ideal Bernoulli ancilla, mean lambda R, variance mu(1-mu), B=1.

The exact spectral or trace mean and variances are used to compute diagnostic sufficient counts. These are oracle-parameter Bernstein bounds, not measured sample complexity, minimum shot counts or a deployable stopping rule. A constant spectral observation can need far fewer samples than the conservative generic range bound. The Rademacher variance in the code is evaluated via dense F using the known spectrum (with a zero clamp for tiny cancellation errors); this oracle calculation is excluded from trace timing and would not be available for free in practice.

## 4. Executed CPU panel

27 constructed square matrices, n in {32,128,256}, three spectral families and three public seeds 2810-2812 per configuration. Spectra: flat, geometric decay with endpoint ratio 1e-4, or one eigenvalue .8 with the rest sharing .2. Random real orthogonal basis from QR. Each spectrum is repeated across the three basis seeds; these are not 27 independent spectral families. Lambda=1/n. Test a target r=n/4 in the exact-spectrum damping inversion. Compare the moment-only enclosure and a known top-eight eigenvalue plus residual-moment enclosure. Each reference estimator takes 128 observations. The spectral samplers use the already known eigenvalues and therefore do not benchmark an eigenvalue access implementation.

Relative enclosure width = (upper-lower)/R; values in percent. FP64 roundoff within 1.6e-14 percentage points of zero displayed as zero.

| n | Spectrum | R | Moment width % | Top-8 width % | Classical sufficient count | Ideal spectral sufficient count | Ancilla sufficient count |
|---:|---|---:|---:|---:|---:|---:|---:|
|32|flat|16.000|0|0|99|99|3050|
|32|geometric|7.925|131.30|7.30|458|1827|9165|
|32|spike|6.267|231.57|0|336|7959|12369|
|128|flat|64.000|0|0|99|99|3050|
|128|geometric|32.126|128.57|77.66|262|1797|9003|
|128|spike|22.296|280.13|0|291|10813|14274|
|256|flat|128.000|0|0|99|99|3050|
|256|geometric|64.403|128.06|101.20|229|1791|8975|
|256|spike|43.634|289.79|0|291|11430|14652|

Classical sufficient count uses the median over basis seeds. Ideal counts are spectrum-dependent and identical across those seeds. Top-eight bounds solve the flat and spike residuals exactly in real arithmetic, but their value diminishes for a growing geometric spectrum. At n=256, the moment-only damping bracket for both nonflat spectra is [0,.01171875]; actual lambda_* is .003969887 for geometric and .002390139 for spike. This demonstrates why a moment-only rule may require further refinement before enforcing a target norm.

Observed absolute relative error <=5% after 128 samples: Rademacher 27/27, ideal eigenvalue observations 18/27, ideal ancilla observations 5/27. These counts are descriptive, not estimates of the guarantee's coverage. In the spiked case, the size-biased observation often samples the large eigenvalue, whose h is very small; the tail produces a large part of the useful effective rank. At n=256 the ancilla count bound is 14,652 versus the median classical 291 trace probes. The comparison charges observations, not equal operations or physical shots: a classical probe involves matrix arithmetic, while a hypothetical spectral sample requires preparation and spectral access.

### Classical timing

Single CPU host, FP64, one BLAS/OMP thread. At n=256 across profiles, the median Gram construction takes .399-.558 ms, dense eigvalsh takes 1.900-2.605 ms, and Cholesky plus generating and applying 128 trace probes takes 2.834-3.341 ms. Gram cost is separate and common to these timed paths. Random QR fixture construction and the oracle variance computation are outside the timings. Dense eigensolve is already faster than the tested trace implementation in these small matrices; its maximum relative effective-rank error against the known spectrum is 1.28e-15. No optimized iterative, sketched or accelerator baseline tested. No timings are reported for the synthetic spectral access models because their essential oracle costs are omitted.

## 5. Reproduce and qualify

From research/dg-atg-rl/atg13 with NumPy, SciPy and pytest installed:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q spectral28.py
    python -m py_compile spectral28.py
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python spectral28.py

Actual local result: 2 tests passed in 0.25 s; complete 27-row panel executed and parsed; py_compile passed. Tests check moment and tail inequalities on 60 randomized spectra at three damping values and three prefix sizes; damping inversion; zero-mass tail; ideal spectral identity; eigenvalue perturbation bounds; and one full smoke case. Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0. Source blob 8fd62b8e30b7f1bbf922eb15ceb8f4b00e3f206a and SHA256 9dcef366870e0526862d09435a7e7e85b6d75dd8d0aa40ccfb34556a51a10c90 match the connector readback at 1bee1b3b9c37b9e0744e361fe8980ca00c2f0d9c. Full archive checkout unavailable because git ls-remote could not resolve github.com. Ruff unavailable (No module named ruff). No full archive replay. Generated JSON stays local; no model, QPU, GPU or TPU run. Spectrum profiles, rank target, dimensions, sample count and relative tolerance are author-selected exploratory settings.

## 6. Next gate

Prioritize a classical certified moment-and-sketch damping selector, propagating moment and residual errors into a bracket on lambda and direction error. A genuine quantum comparison needs an explicit circuit/access model (including fresh state preparation and precision-dependent spectral processing), then small classical circuit simulation with an independent measurement oracle. The ideal shot ledger is an obstacle diagnostic, not a quantum advantage result. Investigate amortization only if the same already-prepared state supports repeated useful measurements with accounted disturbance and preparation costs. Keep full matrix update costs separate from the scalar damping decision. The conditional prime-log equality primitive of ATG-20 is unchanged; all results here use elementary spectral algebra and concentration.
