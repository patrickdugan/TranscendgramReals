# ATG-33: weighted residual certificates for low-rank corrected optimizer directions

2026-12-15. Verdict: LOW_RANK_FULL_DIRECTION_QUALIFIED_ON_STRUCTURED_AND_MILD_TAIL_FIXTURES; CHECKED_SVD_FALLBACK_PASS; AGGREGATE_SPEED_VS_NUMERICAL_GRAM_UNQUALIFIED.

Parent c40f609d0699e682c9f49779b0c1de3c0e09f4e7 (ATG-32). Continued in TranscendgramReals draft PR #2. Destination AGENTS.md checks at the root, research, research/dg-atg-rl and atg13 returned 404. Standalone synthetic CPU reference only. No real model, device allocation, production optimizer change, or quantum circuit.

## 1. A single weighted residual for both damping and direction

Let X be a nonzero represented real momentum matrix (transpose first to the smaller Gram dimension n). For a positive scaling t, define N=X/sqrt(t), G=N^T N. Let Q have orthonormal columns q_i, P=QQ^T, d_i=q_i^T G q_i, m=n-k>0 and alpha=tr((I-P)G)/m. Construct the PSD model

    H=Q diag(d_i) Q^T + alpha (I-P).

This model preserves trace, and E=G-H has zero projected diagonal and zero residual trace. Define S=G+lambda I, T=H+lambda I, J=T^(-1), and R_lambda(G)=tr(G(G+lambda I)^(-1)). Both shifts are positive definite. The ATG-29 resolvent identity and tr(J E J)=0 give

    0 <= R_lambda(H)-R_lambda(G)
      = lambda tr(J E S^(-1) E J)
      <= ||E J||_F^2.

This remains valid when the projected Gram is not diagonal: only its diagonal enters H, and the unmodeled projected couplings belong to E.

The new full-direction result is

    ||N (T^(-1/2)-S^(-1/2))||_F <= ||E J||_F.

Proof: set K=(S^(1/2)-T^(1/2)) T^(-1/2). The Sylvester identity is

    S^(1/2) K + K T^(1/2) = E T^(-1/2).

In the left eigenbasis of S and right eigenbasis of T, each entry of K is the corresponding entry of E divided by (sqrt(s_i)+sqrt(t_j))*sqrt(t_j), where s_i,t_j>0 are shifted eigenvalues. This denominator is >=t_j, so ||K||_F<=||E T^(-1)||_F. Finally N S^(-1/2) is an operator-norm contraction and N(T^(-1/2)-S^(-1/2))=N S^(-1/2) K. No commutation or invariant-subspace assumption is needed.

The same residual therefore bounds both the scalar rank gap and the squared absolute error of the ideal block-model direction. Write

    A_head=||E Q||_F^2,
    A_tail=||(G-alpha I)(I-P)||_F^2.

Then

    ||E J||_F^2
       <= A_head/(min_i d_i+lambda)^2 + A_tail/(alpha+lambda)^2,

with the first term absent at k=0. The result uses elementary matrix algebra. It is not contingent on Schanuel or a quantum primitive.

The direction using H is a degree-zero tail polynomial plus a rank-k correction:

    D_H = (1/sqrt(t)) X [beta I + Q diag((d_i+lambda)^(-1/2)-beta) Q^T],
    beta=(alpha+lambda)^(-1/2).

It needs no dense inverse square root and only skinny matrix products plus array operations. A rough or broad tail can defeat this constant approximation.

## 2. Stable scaling and finite-precision reference

In the implementation t is the positive represented FP64 sum of squares, treated as a fixed rational number. The mathematical Gram is G=X^T X/t, which is not assumed to have exact trace one. Enclose tau=tr(G) using the trace-reduction relative error. Use the trace and purity moment bounds

    tau^2/(tr(G^2)+lambda*tau) <= R_lambda(G) <= n*tau/(tau+n*lambda).

The root for R_lambda(G)=r determines the same target direction as normalized-Gram damping, with the normalized damping equal to lambda/tau. All reported internal damping values in the low-rank route are in the represented-scale coordinates.

Keeping t fixed in the matrix applications avoids charging the trace-normalization error as a fresh additive operator error in every near-canceling residual. In addition to estimating alpha by trace subtraction, compute the stable rectangular residual X(I-P) using the numerical basis V; its exact squared norm divided by t*m is alpha. Intersect both outward enclosures. This is consequential on the extreme-spike fixtures, whose tail eigenvalues are very small. The earlier trace-one implementation passed 11 of 15 structured cases and failed the largest spike; the final fixed-scale/stable-tail version passes 12 of 15. This was a development comparison on the same fixtures, not an independent holdout.

The numerical arithmetic contract is the ATG-30 ordinary finite FP64 round-to-nearest relative-error model, with no harmful underflow/overflow, applied to BLAS dot products and reductions. The represented X defines the input. The code uses exact Fraction scalar bounds, gamma_j=j*u/(1-j*u), outward checked square roots, matrix-product Frobenius bounds gamma_(2d+2)||A||_F||B||_F for inner dimension d, and a measured orthogonality defect. It does not prove these assumptions for arbitrary devices, compiler flags or subnormal inputs. It is not an adversarial-input parser or a formally verified numerical kernel.

For a computed V with defect delta>=||V^T V-I||_F<1/2, conceptually use Q=V(V^T V)^(-1/2). Then ||Q-V||_F<=delta, ||P-VV^T||_op<=delta, ||V||_op<=2. The reference propagates these corrections and arithmetic bounds through the projected diagonal, head residual, rectangular tail-mass residual and cached validation products. It uses a proposal basis from two Gram applications to eight Gaussian columns, QR and a small rotated Ritz basis. The fixed ladder of prefix ranks is 0,1,2,4,8. Basis construction does not use validation signs.

For each fixed rank, A_tail is estimated by 128 independent Rademacher probes of (G-alpha I)(I-P), using one cached Gram application to the validation matrix. The same probes are reused across the prespecified ladder. With the ATG-30 lower-tail bound for squared probe norms and eta=3/4, the upper residual-square bound is (norm(sample)+arithmetic_error)^2/[128*(1-eta)]. Its failure probability is at most exp(-12) per fixed residual operator, so the union bound is <=5 exp(-12)=3.0721062e-5 per input under ideal independent probes. The head norm bound is deterministic under the arithmetic model. This probability is not an episode-wide guarantee; a deterministic PRNG seed does not prove a sampling assumption.

The trace bounds combine R_lambda(H) minus the weighted residual ceiling, R_lambda(H), and the outward trace/purity moment bounds. Use bounded rational endpoint searches. A positive lower endpoint a with lower rank bound >=r proves positive-root existence, and the upper endpoint b with upper rank bound <=r certifies safe ideal damping. If either endpoint cannot be established, reject. Nonmonotonicity of a lower estimate does not undermine independently verified endpoints. The combined error budget against the ideal direction at the root is

    1-sqrt(a/b) + sqrt(weighted_residual_bound(b)/r)
      + numerical_output_error/sqrt(r) + norm_correction_error/sqrt(r).

The numerical output certificate includes the rectangular rank-k products, basis defect and scalar arithmetic. Coefficient error is weighted by the actual projected/tail masses: for errors e_i,e_tail in coefficients including the 1/sqrt(t) factor, its squared contribution is at most t*(sum d_i e_i^2+m*alpha*e_tail^2). This avoids charging a huge tail coefficient error against the dominant projected mass. Output shrinkage, if needed, is downward rounded with an extra reduction reserve; its error is charged and the represented output norm is rechecked. Accept only total relative error <=5% and squared norm <=r. These bounds concern the full output, conditional on the stated arithmetic and sampling assumptions.

## 3. Checked full dense comparator

A separately checked thin-SVD path proposes U,s,V, measures both basis defects and the reconstruction residual, and encloses ||X-U_c diag(s) V_c^T||_F for exactly orthonormal polar-corrected factors U_c,V_c. Weyl gives singular-value intervals. Divide their squares by the outward norm-square interval to enclose the true normalized spectrum. A numerical damping proposal is checked at two rational endpoints (approximately +/-0.5%, capped by the analytic upper bound). Rank sums are rounded outward on a 48-bit grid.

At fixed physical damping epsilon>0 the rectangular damped-polar map is Frobenius-Lipschitz with constant 1/epsilon: use the self-adjoint dilation and scalar function f(x)=x/sqrt(x^2+epsilon^2), whose derivative is bounded by 1/epsilon. For self-adjoint A,B, the entrywise divided-difference identity in their respective eigenbases gives the Frobenius Lipschitz result; taking the off-diagonal block of the two dilations cancels the common sqrt(2). Thus the SVD reconstruction residual divided by the lower physical damping sqrt(b*t_lo) controls the error of its ideal direction. Enclose the scalar coefficients s_i/sqrt(s_i^2+b*t_true), charge basis correction and multiplication rounding, apply the same norm guard and add the scalar-root error. The dense reference has no random validation step. It rejects the rank-deficient negative control where the requested norm is unattainable.

This is a conditionally checked full dense SVD, not an optimized Gram-eigen fallback. Include a faster same-direction numerical Gram/eigen comparator separately; that comparator has no full error or norm certificate. Neither baseline is the different Prime v0.12 Muon direction. No BF16/FP32 or device qualification.

## 4. Executed structured panel

15 weighted-Hadamard matrices, shape 512x128, 2048x512, 4096x1024; five inherited ATG-30/32 spectral profiles, one public probe seed 3300 per case, target r=n/4. The known fixture spectrum provides the independent full-direction numerical oracle. The final code used separate fixed-scale error accounting, stable tail mass, and a checked full SVD. All accepted outputs obey the numerical reference error and represented norm checks. The three rejected geometric cases are candidates for the complementary ATG-32 polynomial route, which is not rerun or combined here.

| n | Profile | Low-rank result | Rank | Error ceiling % | Actual error % | Low-rank ms | Checked SVD ms | Numerical Gram ms |
|---:|---|---|---:|---:|---:|---:|---:|---:|
|128|Flat|pass|0|0.0000000109|0.0000000065|11.50|22.87|2.62|
|128|Moderate|pass|1|0.079718|0.003351|20.10|16.14|2.30|
|128|Spike|pass|1|0.00006343|0.0000000637|17.56|14.98|2.16|
|128|Twolevel|pass|2|0.004897|0.00003892|32.93|16.60|1.86|
|128|Geometric|reject|8| | |80.04|16.96|2.77|
|512|Flat|pass|0|0.000000175|0.000000105|73.08|392.30|73.39|
|512|Moderate|pass|1|0.019601|0.000411|62.64|358.06|76.14|
|512|Spike|pass|1|0.001564|0.000000234|60.03|333.11|76.12|
|512|Twolevel|pass|2|0.000259|0.000000396|71.11|300.32|72.82|
|512|Geometric|reject|8| | |126.58|350.16|79.87|
|1024|Flat|pass|0|0.000000699|0.000000419|107.98|2735.93|582.69|
|1024|Moderate|pass|1|0.010031|0.00013189|239.06|1996.24|506.17|
|1024|Spike|pass|1|0.012410|0.000000589|224.13|1885.61|496.03|
|1024|Twolevel|pass|2|0.000532|0.0000000673|393.20|2134.81|543.11|
|1024|Geometric|reject|8| | |510.22|2699.27|541.28|

All 15 checked SVD outputs qualify. On the 12 accepted low-rank structured cases the maximum error ceiling is 0.0797177% and the maximum observed relative error is 0.0033510%. The low-rank route costs 2030.17 ms total including rejections. Charging the checked SVD after each rejection yields 5096.56 ms versus 13273.37 ms for direct checked SVD (2.60x descriptive speedup), but 3059.35 ms for direct numerical Gram (the charged route is 66.6% slower). On n=1024 accepted cases the low-rank route is 1.38x to 5.40x faster than the numerical Gram reference in these single-run observations. The relative error target, algorithmic semantics, validation overhead, and shape distribution matter; these are not statistically stable latency estimates or speedups over a trained/native Muon optimizer.

Single CPU, AMD EPYC 9V74 80-Core host, one BLAS/OMP thread. Fixed order low-rank, checked SVD, numerical Gram. Timings include full output formation and checks as applicable. Input construction and oracle evaluation excluded. Fixed-order warming and OS noise remain potential confounders. No matched-memory, device or wall-clock training claim.

## 5. Random rotated stress panel

18 further matrices, n=32 or 64, m=4n, public matrix roots 3311-3313 and distinct selector seeds root+100000. Mild and rough tail cases have one weight 2*sqrt(n-1), remaining weights uniform in [1-amplitude,1+amplitude], with amplitudes .02 and .20 respectively; random QR rotations on both sides. IID Gaussian controls. Separate PRNG streams for input and selector; ideal independence still an assumption. Thin SVD numeric evaluation.

| n | Profile | Low-rank qualified | Max error ceiling % among accepted | Max observed error % |
|---:|---|---:|---:|---:|
|32|Mild tail|3/3|2.228091|0.260273|
|32|Rough tail|0/3| | |
|32|IID|0/3| | |
|64|Mild tail|3/3|2.308996|0.277385|
|64|Rough tail|0/3| | |
|64|IID|0/3| | |

All six mild-tail successes use rank one. All 18 checked SVD outputs pass. Across all 33 checked dense outputs the maximum certified relative error is .4988182% and the maximum observed relative error is .1867908%. Across the 18 accepted low-rank outputs (structured and random) the largest ceiling is 2.308996% and largest actual error .277385%; no represented norm violations were observed. The 15 low-rank failures are retained. No aggregate throughput result for the random panel. The chosen fixture families are not an estimate of real momentum spectra.

## 6. Verification and reproduction

From research/dg-atg-rl/atg13 with NumPy, SciPy, SymPy and pytest:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q lowrank33.py
    python -m py_compile lowrank33.py
    for i in 0 1 2; do OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python lowrank33.py "$i"; done
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python lowrank33.py random

Actual local run in /mnt/data/atg33: 3 tests passed in 2.16 s on final source, py_compile passed. The final structured panel completed before the random-panel-only seed separation edit; the final random panel and tests were rerun after that edit. Tests exercise 120 randomized real-algebra theorem cross-checks (40 noninvariant projections at three damping values), exact rational resolvent checks of the numerical summary, independent SVD cross-checks on all randomized fixtures, tall/wide equivalence, structured smoke and rank-deficient rejection. Tests are diagnostics rather than a proof of FP64 or sampling assumptions. Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0, SymPy 1.14.0, pytest 9.0.2.

Local tested source Git blob 2441d92226dac516ce0d91a09a021bbf01291e0d, SHA256 0bf27acc0e504780fa7056c8319634f6a81e714bcc3663c33660126ed88a640a. Remote readback at 900463160e30a648a871810bfe92db1c0bc66e2f matched. Full archive checkout blocked: git ls-remote returned Could not resolve host: github.com. Ruff unavailable (No module named ruff). No full archive test/CI claim. Generated JSON stays local. The proof fixtures, roots, tolerances, confidence budget, rank ladder and timing protocol were author-selected.

## 7. Continuation and limits

Astra should independently audit the weighted residual theorem and finite-precision ledger, then target rough-tail coverage with a short residual polynomial or rational correction that shares expensive products with direction formation. Compare a checked low-rank / fused-polynomial / dense cascade at matched output target, numerical error budget and full cost. Add fresh non-Hadamard profiles and actual momentum only with explicit operator resource caps. An efficient checked Gram-eigen alternative to the slow thin-SVD fallback, native Prime performance comparison, bounded-memory Chebyshev schedule, actual accelerator qualification and learning improvement remain open. The separate quantum-moment experiment must implement a genuine preparation/measurement circuit and resource ledger before making any speedup claim. The conditional prime-log equality primitive remains the actual Schanuel-dependent result of this archive; ATG-33 itself uses elementary linear algebra and concentration. No production promotion.
