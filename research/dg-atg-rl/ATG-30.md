# ATG-30: matrix-free damping selection with probabilistic residual certificates

2026-12-15. Status: MATRIX_FREE_REFERENCE_PASS; CONDITIONAL_FP64_AND_SAMPLING_BOUNDS; STRUCTURED_SPECTRA_QUALIFIED; BROAD_SPECTRUM_FALLBACK_REQUIRED.

Parent 6bfdac15fdd78c9b4068f49625dedd6677a61c33 (ATG-29). Destination root AGENTS.md lookup returned 404. This is a CPU-only synthetic study on the TranscendgramReals consolidation branch. The quantum circuit experiment, moving-reference controls, and broad-spectrum quadrature are separate continuation gates. No real momentum, device job, or production optimizer change.

## 1. Replace the dense exact Gram summary

Let X be the represented FP64 momentum matrix, transposed if necessary so its smaller dimension is n. Define the exact-real normalized Gram G=X^T X/tr(X^T X), with X interpreted as its represented entries. For a rank-k orthogonal projector P=QQ^T, use the ATG-29 block decomposition into A=Q^T GQ, coupling C, residual block B, and alpha=tr(B)/(n-k).

The ATG-29 isotropic-complement approximation H preserves trace and gives the upper bound U(lambda)=tr(H(H+lambda I)^(-1)). Its gap satisfies

    0 <= U(lambda)-R_G(lambda)
      <= tr((A+lambda I)^(-2) C^T C)
           + (||C||_F^2+||B-alpha I||_F^2)/(alpha+lambda)^2.

The useful matrix-free identity is

    ||(G-alpha I)(I-P)||_F^2 = ||C||_F^2+||B-alpha I||_F^2.

It is enough to upper-bound this one residual norm, the coupling norm, and enclose the small projected eigenvalues and alpha. No full Gram or dense eigenvalue decomposition enters the selector. The dense reference in the panel is separate.

The implementation uses two matrix applications per normalized Gram product: X^T(XZ)/t_hat, where t_hat is a rounded sum of squares. The candidate basis uses two Gram applications to eight random sign columns followed by QR. Its nested prefix ranks are fixed in advance at 0,1,2,4,8. All validation uses an independent matrix of 128 Rademacher columns. Reuse the one cached G*Omega product across the entire ladder. In particular, the candidate residual samples are obtained using the identity

    (G-alpha I)(I-P)Omega
       = G Omega - G P Omega - alpha (Omega-P Omega).

The implementation bounds the errors when replacing P by a computed VV^T and evaluating these products. It requires additional Gram products on at most k basis columns per nonzero candidate. The code constructs the entire eight-column proposal basis only if the rank-zero gate fails.

## 2. One-sided residual certificate

For a fixed real matrix E and independent Rademacher column z, let Y=||Ez||^2 and mu=||E||_F^2. Then E[Y]=mu and E[Y^2]<=3 mu^2, by the second-moment formula for a PSD quadratic form. For mu>0 and t>=0, e^(-tY/mu)<=1-tY/mu+t^2(Y/mu)^2/2. Taking expectations and using 1+x<=exp(x) gives

    E[exp(-tY/mu)] <= exp(-t+3t^2/2).

Chernoff's inequality with t=eta/3 therefore yields

    Pr[(1/L) sum_j ||Ez_j||^2 < (1-eta)||E||_F^2]
      <= exp(-L eta^2/6).

The zero matrix case is trivial. With L=128 and eta=3/4, this is e^-12. Conditional on the proposal basis and input, the five fixed-rank residual operators use the same independent validation signs. The union bound allows shared probes and early stopping:

    failure probability <= 5 exp(-12) = 3.0721062e-5.

This is a per-input bound for ideal independent signs, not an episode-wide guarantee, a claim about cryptographic randomness, or a measured empirical coverage level. Using a deterministic seed is for reproducibility only. The validation signs cannot be used to construct or choose new candidate subspaces beyond the fixed ladder without a fresh confidence argument.

If an approximate residual sample matrix has a Frobenius error ceiling e, then the certified residual-square upper estimate on the good sampling event is

    (||R_hat||_F+e)^2/[L(1-eta)].

There is no dependence on the damping coefficient in this event; the later bisection can query any positive lambda on the same event.

## 3. Explicit numerical error ledger

The implementation assumes the standard FP64 round-to-nearest relative-error model with unit roundoff u=2^-53, finite operations and no harmful underflow or overflow, including the BLAS dot products and reductions. The represented FP64 input is the mathematical input. The code checks several failure conditions (nonfinite input/norms, zero norm and excessive orthogonality defect), but does not establish this model for arbitrary devices, extreme inputs, subnormal intermediate values, compiler modes or accelerator kernels. This is a conditional numerical certificate and reference implementation, not an unconditional hardware-level formal proof.

Use gamma_j=ju/(1-ju). For a matrix product with inner dimension d, bound its absolute Frobenius error by gamma_(2d+2) ||A||_F ||B||_F. The dimension factor is conservative for ordinary sums of rounded products. Bound the exact norm of an array from the computed sum of squares using gamma_(2N+2) for N entries. All scalar bounds thereafter are Fraction arithmetic; the square-root upper proposal is checked by exact rational squaring and increased to the next float if needed. For subtraction, use u(||A||_F+||B||_F). These estimates account for accumulated numerical errors, rather than treating a numerical residual as exact.

For X with m rows and n columns, let N=mn and g=gamma_(2N+2). The error of a normalized Gram application is bounded by

    ||fl(X^T(XZ)/t_hat)-GZ||_F
      <= [(1+gamma_(2n+2))(1+gamma_(2m+2))(1+u)/(1-g)-1] ||Z||_F.

This follows by propagating the two product errors, the division error and the relative trace error. It is a global Frobenius bound, potentially conservative for concentrated gradients or very small lambda.

The computed basis V need not be exactly orthogonal. Bound delta>=||V^T V-I||_F from the measured defect and product/subtraction errors. Reject delta>=1/2. Conceptually define Q=V(V^T V)^(-1/2), without computing it. Then ||V-Q||_F<=delta, ||VV^T-QQ^T||_op<=delta, and ||V||_op<=2. These bounds justify correcting projected products, coupling and residual samples using measured error plus delta terms. The small projected matrix is symmetrized; the error relative to Q^T GQ includes Gram application error, product error, symmetrization error and 3 delta. The numerical eigenpairs are themselves proposals: verify a decomposition residual and eigenvector orthogonality defect, bound its difference from an exactly orthogonally diagonalized matrix, and use Weyl to enclose the ordered eigenvalues of A. This requires no assumption that the QR or eigensolver's own backward-error guarantee is implemented correctly, provided the subsequent checked operations satisfy the stated numerical model.

For eigenvalue intervals [a_i^-,a_i^+], derive alpha intervals from trace one. For upper bounds c2 on ||C||_F^2 and e2 on the tail residual square above, obtain

    purity <= min(1,sum_i (a_i^+)^2+c2+e2+(n-k)(alpha^+)^2).

The lower trace estimate uses a_i^- and alpha^- in U, subtracts c2/(min_i a_i^-+lambda)^2 (absent for k=0) and e2/(alpha^-+lambda)^2, then takes the maximum with zero and the moment lower bound. The upper estimate uses the upper eigenvalues and alpha, intersected with n/(1+n lambda). This loosens the exact ATG-29 weighted coupling trace so only its Frobenius bound is needed. The formula stays valid on the common good event with the numerical assumptions above.

Start at the ATG-29 moment bracket and use exact rational endpoint comparisons to narrow it. A lower-bound search need not assume the lower envelope is monotone: every promoted endpoint has independently passed its inequality. Intersect brackets across the ladder. Choosing b certifies the ideal norm ceiling. If a>0, the positive-root existence argument applies, and a >= (19/20)^2 b certifies relative ideal direction error <=5%. If a=0 or the ratio test fails, the selector does not qualify the damping solution at that accuracy. An arbitrary rank-deficient input may not have the requested positive-root solution; no lower endpoint of zero certifies existence. The panel's matrices all have full rank.

These bounds refer to the exact ideal damped polar update at the chosen scalar damping. Numerical inverse-square-root execution, full update formation, and the dense fallback's own error certificate remain separate tasks.

## 4. Executed rectangular CPU panel

Three shapes with m=4n: 512x128, 2048x512, 4096x1024. Five structured spectra, one public probe root 3000 per case. Construct X by repeating a weighted Hadamard block, so exact ideal eigenvalues are proportional to the squared row weights. Profiles are flat, moderate (first weight 2 sqrt(n-1)), spike (first weight 8n), twolevel (first two weights n), and geometric (weights geometrically spaced 64 to 1). Remaining weights in the concentrated profiles equal one. These are synthetic transformer-scale rectangular dimensions, not real checkpoint momentum distributions. Input construction and known-spectrum evaluation are excluded from timing. Target R=n/4. Confidence and direction tolerances and the sketch/probe schedule were author-selected.

All 15 scalar brackets enclosed the known-spectrum numerical root and the observed ideal direction errors obeyed the predicted bounds. Twelve qualified without full Gram formation. Every geometric spectrum required fallback. The largest qualified error ceiling is .2945022%, and the minimum qualified safe-direction norm-squared ratio relative to target is .9998977264. The geometric error ceilings are 100% because the lower endpoint remains zero.

| Shape | Spectrum | Last k | Certified error % | Observed error % | Selector ms | Dense reference ms |
|---|---|---:|---:|---:|---:|---:|
|512x128|Flat|0|0|0|2.94|1.45|
|512x128|Moderate|1|.00214742|.00000232|13.73|1.17|
|512x128|Spike|1|.00018480|.00007510|11.41|1.05|
|512x128|Twolevel|4|.00001122|.00000360|36.35|1.33|
|512x128|Geometric|8|100|17.29991|69.13|1.21|
|2048x512|Flat|0|<1e-10|0|17.38|28.71|
|2048x512|Moderate|1|.00007096|.00000013|35.23|20.64|
|2048x512|Spike|1|.00302799|.00083883|29.66|24.15|
|2048x512|Twolevel|2|.00015270|.00005724|44.29|21.75|
|2048x512|Geometric|8|100|21.05377|96.78|24.40|
|4096x1024|Flat|0|<1e-10|0|71.22|182.06|
|4096x1024|Moderate|1|.00026929|.00000042|128.76|170.52|
|4096x1024|Spike|1|.29450214|.00512383|134.86|186.62|
|4096x1024|Twolevel|2|.00139635|.00041811|139.05|170.72|
|4096x1024|Geometric|8|100|21.63038|263.88|193.20|

Times are single-run CPU measurements in fixed order, including normalization, probe generation, all tried ranks, and scalar rational bounds for the selector. Dense baseline includes normalized Gram formation, FP64 eigvalsh and 60-step scalar inversion. It is a numerical reference, not an independently certified numerical fallback. Charging the dense reference after every unqualified selector run gives a hypothetical route cost (full fallback certificate still outstanding). At 4096x1024 the four qualified structured profiles show 1.23x to 2.56x scalar-selection speedup. Geometric incurs 2.37x the standalone dense-reference cost. Across all 15 cases the dense baseline totals 1028.99 ms and the charged route totals 1313.48 ms, so the route is about 27.6% slower overall. No full matrix update or accelerator speedup is claimed. These are exploratory timings on an Intel Xeon Platinum 8573C host, one BLAS/OMP thread, not repeated statistics or a workload prevalence estimate.

## 5. Tests and reproducibility

From research/dg-atg-rl/atg13:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q sketch30.py damping29.py spectral28.py
    python -m py_compile sketch30.py
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python sketch30.py

Actual local combined targeted run: 6 tests passed in .93 s, two new and four previously recorded. Prior sources were available as local files in the preceding study directories. The new tests compare exact rational inverse traces on a small integer momentum matrix to the FP64/probabilistic envelopes at three sketch ranks and three damping values; check root endpoints against exact inverse traces; run four small structured cases; and reject a rank-defective basis. The complete 15-case panel executed and parsed. The tests are diagnostics of the implementation and do not themselves prove numerical error assumptions or the sampling theorem. Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0, SymPy 1.14.0, pytest 9.0.2. Local sketch30.py Git blob 6bc9fe3d25b22b5194e0be565a27c4541ca4db01, SHA256 32336972b2409b2ae9ecebd8e3ea62bdd06c7c7508643ed278e64237c77e8435, matches connector readback at cf42d3b1bdc458c66ee364c139bcc9e6d1422fd0. No generated panel data committed. Full archive checkout unavailable (git ls-remote: Could not resolve host: github.com); Ruff unavailable (No module named ruff). No archive-wide test/CI claim.

## 6. Continuation

ATG-31 should study broad residual spectral quadrature or block Lanczos with a valid enclosure, a priori fallback routing, and a separately qualified numerical dense reference. Compare total cost including rejected attempts, reuse of Gram products, and sensitivity to the rank-target and error budget. A resource-capped real-momentum replay, native accelerator work, and an explicit quantum moment circuit with a complete preparation/measurement ledger remain separate gates. These results use elementary matrix algebra and concentration; Schanuel-dependent synthesis remains the distinct ATG-20 conditional primitive.
