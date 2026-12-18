# ATG-32: a shared Chebyshev basis for damping and full-direction certificates

Status: FUSED_DIRECTION_REFERENCE_PASS; BROAD_SPECTRUM_POSITIVE; FULL_PANEL_THROUGHPUT_UNQUALIFIED.

Parent 8fe2e9c5bcbe38dce221bb4e8d7fab4b8921ace2 (ATG-31). Destination AGENTS.md lookups at root, research, research/dg-atg-rl and atg13 returned 404. Public CPU reference on the consolidation branch. No live model, accelerator, quantum circuit or production optimizer changes.

## 1. Reuse the polynomial matrices

For nonzero represented real momentum X (transpose first to the smaller Gram dimension n), let t0=||X||F^2, G=X^T X/t0, and choose a certified spectral cap c>0 with G<=cI. Set T=2G/c-I. The spectrum of T is in [-1,1]. Let C_j=T_j(T) denote Chebyshev matrix polynomials, with C_0=I and C_1=T.

For any positive integer d, compute C_2,...,C_d using d-1 square matrix multiplications. The product identity gives

    tr(C_(d+k)) = 2 tr(C_d C_k) - tr(C_(d-k)),  1<=k<=d.

Consequently the degree-d matrix basis contains enough information to enclose all trace moments through degree 2d without another square GEMM. Each additional trace is a matrix inner product and a scalar subtraction. The first two moments are exactly n and 2/c-n. This is a deterministic exact-real identity, not a stochastic trace approximation. A degree-d basis needs (d+1)n^2 stored entries, plus working arrays. At n=1024 and d=16 the basis alone is 136 MiB in FP64. The reference implementation retains its arrays; no bounded-memory blocked schedule is claimed.

Parameterize damping with a rational q in (0,1):

    lambda=c(1-q)^2/(4q).
    x+lambda = c/(4q) (1+2q z+q^2),  z=2x/c-1.

The Poisson kernel series (or multiplication of the two geometric series on the unit circle) gives

    R(lambda)=n-(1-q)/(1+q) [n+2 sum_(j>=1) (-q)^j tr(C_j)].

After degree h the absolute trace error is at most 2n q^(h+1)/(1+q), using |tr(C_j)|<=n. Intersect with the ATG-28 moment bounds. Enclose the numerical moments outward on a 40-bit dyadic grid and perform two bounded 24-step rational searches in q. Check lower and upper trace inequalities separately; an approximate envelope need not be monotone for the accepted endpoints to be valid. If both interior endpoints exist in order, their transformed positive damping values a,b bracket the unique root lambda_* for R(lambda_*)=r. A positive lower endpoint proves existence for the requested r. Use b for a safe ideal update norm.

## 2. The same basis emits the direction

For z=cos(theta), consider the two conjugate factors (1+q exp(i theta))^(-1/2) and (1+q exp(-i theta))^(-1/2). Truncate both binomial series after degree d. With a_j=(-q)^j binom(2j,j)/4^j, their product is the real polynomial

    P_d(z)=sum_(j=0)^d a_j^2
          +2 sum_(l=1)^d [sum_(j=0)^(d-l) a_j a_(j+l)] T_l(z).

All its coefficients are rational. The omitted binomial coefficients are bounded using monotonicity of binom(2j,j)/4^j, so the factor tail has magnitude <=q^(d+1)/sqrt(1-q). The exact factor's magnitude is at least 1/sqrt(1+q). Thus the relative factor error is at most

    e=q^(d+1) sqrt((1+q)/(1-q)),

and the product relative error is at most delta=2e+e^2. This is a uniform analytic polynomial certificate on the complete spectral interval [0,c]. It can be conservative near q=1. Evaluate the matrix direction

    D_poly=sqrt(4q/(c t0)) X P_d(T)

by linearly combining the stored C_j, followed by one rectangular GEMM. Since q corresponds to b, the uniform polynomial bound gives ||D_poly-D(b)||F <= delta ||D(b)||F. The root target implies ||D(b)||F<=sqrt(r). ATG-29 gives ||D(b)-D(lambda_*)||F/sqrt(r) <= 1-sqrt(a/b). The reference then charges numerical error and any explicit norm correction against the same sqrt(r) denominator. Accepted outputs meet both the total relative 5% error gate and the represented squared Frobenius norm ceiling r, conditional on the numerical model below.

This construction targets the damped-polar family. It does not reproduce Prime v0.12 or vanilla Muon and has no optimizer convergence guarantee.

## 3. Finite-precision accounting

Use the ATG-30 FP64 assumptions and exact rational scalar error arithmetic, with no harmful underflow or overflow and ordinary rounded BLAS/reduction operations. The represented FP64 input defines X; these assumptions are not established for arbitrary compiler flags, subnormal intermediates, external input formats or devices. This is a conditional certificate, not an independently formalized hardware proof. Source imports gamma, norm and sqrt_up from sketch30.py.

The rounded Gram has Frobenius error bounded by propagating the dot product, division and trace-sum relative errors. Symmetrize it and account for addition rounding. Choose c as the minimum of the trace-one cap and the Frobenius/maximum absolute row-sum upper caps enlarged by the Gram error. Compute a lower spectral floor by bounding the centered Gram's distance from I/n. All measured array norms are upper bounded using gamma factors and upward checked square roots.

For the computed Chebyshev sequence, let E_j be its error relative to the exact sequence and F_j the local forcing term in the recurrence

    E_j=2T E_(j-1)-E_(j-2)+F_j.

The forcing bound includes the error of the represented T, matrix multiplication rounding, and subtraction rounding. Instead of iterating a growing scalar norm recurrence, solve the forced recurrence with the second-kind Chebyshev polynomials. Since ||U_l(T)||op<=l+1,

    ||E_j||F <= j ||E_1||F + sum_(i=2)^j (j-i+1)||F_i||F.

This avoids an artificial exponential growth from triangle inequalities across consecutive recurrence steps. Direct moment errors include sqrt(n)||E_j||F and summation rounding. The trace product identity uses a bound on both factor errors and the rounded Frobenius inner product. All trace intervals are intersected with [-n,n].

For the emitted direction, bound coefficient representation errors, every scalar multiplication and addition in the polynomial combination, the final rectangular matrix product, and the normalization factor using the outward interval for t0. Use a direct upper bound on the represented output norm; if it exceeds the target, multiply by a downward rounded factor and charge the change in direction to the total error. Recheck the final represented norm. The initial 1024-dimensional run exposed a failed post-correction norm check because a second conservative norm estimate can exceed its first upper bound. The final code reserves an extra 4 gamma_(2N+2) in the shrink factor and rejects a candidate on a failed final check. All final panels below were run with this correction.

No random probes are used in the certificate itself, so there is no sampling failure budget. A caller must still enforce the stated numerical domain. The implementation checks several invalid input and norm cases; it is not a hardened arbitrary-input validator or independently replayable numerical proof receipt.

## 4. Specialization and preflight

For near-isotropic G, an even cheaper candidate is D0=sqrt(r/t0) X. If a>0 and b are the moment-only damping bracket and l,c bound the smallest and largest eigenvalues, its relative error to D(lambda_*) is at most

    max(1-sqrt(r(l+a)), sqrt(r(c+b))-1).

This follows by dividing each nonzero singular value of D0 by the corresponding ideal singular value. Check the bound and the rounded normalization and represented norm. Degree zero needs no square basis products.

For a polynomial candidate to pass the combined 5% gate, it must have b<=lambda_* /(1-.05)^2 <= (1/r-1/n)/(1-.05)^2. This implies a lower bound on q. The uniform polynomial-error formula increases with q and decreases with degree. If even degree 16 at a certified lower q has analytic error bound above .05, the present polynomial gate cannot accept. Reject before computing the basis ladder. This rules out qualification by this particular sufficient bound, not every polynomial approximation or a better spectrum-specific certificate. The experimental degree ladder is 4,8,12,16; the isotropic check precedes preflight.

## 5. Executed structured CPU panel

15 weighted-Hadamard fixtures at 512x128, 2048x512 and 4096x1024, using the ATG-30 five spectral profiles. Target r=n/4. The known fixture spectrum yields an independent full-direction numerical oracle. Compare the complete fused route without preflight, the same route with preflight, and a dense FP64 numerical eigensolve plus inverse-square-root direction. The two fused versions agree on qualification and produce bit-identical accepted outputs. The dense comparator is a numerical reference, not a certified complete fallback. The earlier ATG-31 dense scalar certificate does not establish numerical accuracy of the full matrix direction.

| n | Profile | Fused outcome | Error ceiling % | Actual error % | Ungated ms | Gated ms | Dense ms |
|---:|---|---|---:|---:|---:|---:|---:|
|128|Flat|degree 0|0.000000035|0.0000000065|8.65|2.78|3.71|
|128|Moderate|reject| | |61.50|58.31|2.68|
|128|Spike|reject| | |69.57|62.71|2.40|
|128|Twolevel|reject| | |63.69|60.18|3.07|
|128|Geometric|degree 8|0.423539|0.034974|20.86|23.35|2.66|
|512|Flat|degree 0|0.000001742|0.000000105|94.84|40.39|74.23|
|512|Moderate|preflight reject| | |254.80|29.08|57.20|
|512|Spike|preflight reject| | |229.09|21.14|78.21|
|512|Twolevel|preflight reject| | |239.44|28.53|72.31|
|512|Geometric|degree 8|0.438212|0.036237|171.39|160.03|85.94|
|1024|Flat|degree 0|0.000013147|0.000000419|406.41|246.49|529.04|
|1024|Moderate|preflight reject| | |1437.33|178.61|832.74|
|1024|Spike|preflight reject| | |1706.96|156.58|632.34|
|1024|Twolevel|preflight reject| | |1720.54|171.18|707.33|
|1024|Geometric|degree 8|0.442088|0.036392|1808.68|1084.59|558.05|

6/15 qualify, with every geometric case accepted at degree 8. All nine concentrated cases reject under the bounded certificate ladder. They are better candidates for the separate ATG-29/30 structured-spectrum research, which still lacks a fully qualified direction kernel. The minimum observed squared norm/target ratio of accepted structured outputs is 0.9999999916180937; all pass the represented norm gate. The numerical dense comparator's maximum error against the known-spectrum oracle is 9.15e-10 relative.

These single-run timings include normalized Gram formation, basis and trace construction, numerical error calculations, rational searches and output emission for accepted cases. Fixed order ungated then gated then dense can favor warm calls; no latency statistics or isolated preflight microbenchmark. Input construction and oracle evaluation are outside the timings. Charging the dense numerical comparator on rejected cases gives hypothetical aggregate route costs of 10682.02 ms without preflight and 4712.24 ms with preflight versus 3641.92 ms for direct dense. The preflight cuts this observed attempt-first cost, but the gated route remains 29.39% slower than direct dense. At n=1024 the flat case shows 2.15x descriptive gated speedup (1.30x using ungated time); geometric remains slower. These are full synthetic direction costs rather than the previous scalar-selection-only timings. No device or production speedup claim, and no permission to deploy the uncertified fallback.

## 6. Fresh randomized numerical checks

12 additional cases, m/n=4, n=32 or 64, roots 3200-3202. IID Gaussian matrices and randomly rotated geometric singular spectra with ratio 16:1. The latter reuse a spectrum per dimension but vary the bases. Independent thin SVD evaluation. All twelve qualified and their represented norm checks passed.

| n | Family | Pass | Degree | Max bound % | Max observed error % |
|---:|---|---:|---:|---:|---:|
|32|IID|3/3|4|0.174019|0.025690|
|32|Broad|3/3|8|0.171280|0.015523|
|64|IID|3/3|4|0.290971|0.043044|
|64|Broad|3/3|8|0.547354|0.048064|

Across all 18 accepted outputs the largest certificate is 0.547354%, largest observed relative error 0.048064%. The extra panel tests non-Hadamard inputs; it is not a real-gradient prevalence or learning study. No separate latency measurement for this panel.

## 7. Reproduce and integrity

From research/dg-atg-rl/atg13, existing NumPy, SciPy, SymPy and pytest:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q fused32.py quadrature31.py sketch30.py damping29.py spectral28.py
    python -m py_compile fused32.py
    for i in 0 1 2; do OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python fused32.py "$i"; done
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python fused32.py random

Actual local targeted run: 11 tests passed in 1.47 s (three new and eight prior). The prior sources were in their separate local study directories; PYTHONPATH was set accordingly. Full final structured panel and random panel completed and parsed; py_compile passed. New tests compare doubled trace moments and rank bounds against exact rational matrix powers and inverses, cross-check polynomial error on a dense scalar grid, test tall and wide output, geometric qualification, spike rejection and a rank-deficient nonexistence case, and execute the randomized SVD cross-checks. Numerical checks supplement the mathematical bounds; they do not prove the FP64 model. Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0, SymPy 1.14.0, pytest 9.0.2. Single BLAS/OMP thread. Tested local Git blob fused32.py 9d268918b2f653a283bb714a8d0c90b077d6dbd6, SHA256 414f58f365ae9c897254eb6a40e53019683d69dbc8b354919003836341e7e803. Remote readback at 12a10af0e06b9d8cc7d7ea0811d3c452d4a542de matched. Local imported dependency blobs match the previous reports. Full archive checkout remains blocked (git ls-remote: Could not resolve host: github.com). Ruff unavailable (No module named ruff). No generated benchmark JSON committed. All targets, degree limits, fixtures, precision and routing choices are author-selected exploratory settings.

## 8. Continuation

ATG-33: investigate a short polynomial on a tighter residual spectral interval plus a low-rank correction for concentrated spectra. Charge formation of the full direction, validate residual coupling and numerical precision, and compare against a checked full dense direction and matched native Muon kernels. Another route is a blocked polynomial basis that recovers moments through low-cost products and avoids storing all powers. Use operator-approved resource caps for actual momentum replay or accelerator execution. The small explicit quantum moment circuit and state-preparation ledger, as well as the deferred moving-reference comparison, remain open. All mathematics here is independent of Schanuel.
