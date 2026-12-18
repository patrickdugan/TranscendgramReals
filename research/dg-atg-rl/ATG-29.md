# ATG-29: deterministic projection-shift certificates for damped polar control

2026-12-15. Verdict: EXACT_RATIONAL_DAMPING_BRACKET_PASS; STRUCTURED_SKETCH_POSITIVE; BROAD_SPECTRUM_UNQUALIFIED; NO_PRODUCTION_PROMOTION.

Parent c0b06643436ea74ed535e01486bb227e1fae99b5. Continued in TranscendgramReals draft PR #2. Destination root AGENTS.md lookup returned 404. Public CPU mathematical reference only. This implements the classical certificate part of the ATG-28 continuation. No physical quantum access, model training, accelerator job, or full update kernel measured.

## 1. A projection-shift identity with a one-sided trace bound

Let G=M^T M/||M||_F^2 for nonzero real M, transposing M first if needed to use the smaller Gram dimension n. Thus G is PSD, trace one. Let P be an orthogonal projector of rank k<n, with orthonormal basis Q for its range, and express G in an orthonormal basis adapted to P as

    G = [ A  C^T ]
        [ C   B  ].

Set m=n-k, alpha=tr(B)/m and H=diag(A,alpha I_m). H is PSD and preserves trace. Define E=G-H and F_lambda(X)=tr(X(X+lambda I)^(-1)) for lambda>0.

The exact resolvent identity, with J=(H+lambda I)^(-1), is

    (G+lambda I)^(-1) = J-J E J+J E (G+lambda I)^(-1) E J.

In the adapted basis the upper-left block of E is zero and its lower-right block B-alpha I has trace zero. Hence tr(J E J)=0. Using F_lambda(X)=n-lambda tr((X+lambda I)^(-1)),

    F_lambda(H)-F_lambda(G)
      = lambda tr(J E (G+lambda I)^(-1) E J)
      >= 0.

Since G is PSD, lambda(G+lambda I)^(-1) <= I in Loewner order. Consequently

    F_lambda(H)-F_lambda(G) <= ||E J||_F^2
      = tr((A+lambda I)^(-2) C^T C)
        + (||C||_F^2+||B-alpha I||_F^2)/(alpha+lambda)^2.

This yields an exact upper estimate U=F_lambda(H) and lower estimate U-gap. It accounts for both off-subspace coupling and residual spectral anisotropy; no invariance or exact leading eigenvector assumption is needed. Combine these with the ATG-28 moment bounds:

    max(0, 1/(purity+lambda), U-gap) <= F_lambda(G)
      <= min(U,n/(1+n lambda)).

For an invariant subspace and isotropic residual, E=0 and the projected expression is exact. The correction is second order in E, with separate scaling for the projected and residual blocks. The upper estimator stays valid even for a poor sketch. The lower bound can become vacuous at small damping or on a broad residual spectrum.

## 2. Rational nonorthogonal sketch coordinates

No exact square roots or QR are required for the proof. Choose a rational full-column-rank sketch Z (n by k). K=Z^T Z is positive definite. In the basis Z, the operators on its span have coordinate matrices

    A_z=K^(-1) Z^T G Z,
    T_z=K^(-1) (G Z)^T (G Z)-A_z^2.

These are simultaneously similar to A and C^T C in an orthonormal basis. In particular all traces and inverse products in the bound are invariant under a nonsingular change of basis of Z.

Compute purity=tr(G^2) from the exact rational Gram, alpha=(1-tr(A_z))/m, and

    residual = purity-tr(A_z^2)-tr(T_z)-m alpha^2
             = ||C||_F^2+||B-alpha I||_F^2.

Then

    U=k-lambda tr((A_z+lambda I)^(-1))
       + m alpha/(alpha+lambda),
    gap=tr((A_z+lambda I)^(-2) T_z)+residual/(alpha+lambda)^2.

The k=0 case uses no inverse. The implementation forms G from an exact rational M, constructs Z by two rational Gram applications to a small integer random sketch, and evaluates the summaries with SymPy rational arithmetic. The summary routine assumes its Gram comes from that PSD construction; checking symmetry and trace is not a general PSD validator. Singular sketch matrices are skipped in the panel. The trusted reference does not verify arbitrary serialized summaries, cap input bit lengths or provide a hardened parser.

## 3. Damping bracket and direction error

Let r be the requested squared Frobenius norm of the ideal damped polar direction, 0<r<rank(M). Strict monotonicity gives a unique lambda_* with F_lambda_*(G)=r. Begin with the analytic interval

    a0=max(0,1/r-purity), b0=1/r-1/n.

The FP64 proposal routine searches the projected upper and lower estimates inside this interval. Round proposed endpoints outward to dyadics and check their inequalities in exact rational arithmetic. If an endpoint fails, use the analytic endpoint instead. A floating proposal error falls back to the analytic interval. Lower-estimate search is only a proposal heuristic; no monotonicity of that estimate is assumed for certification. Intersect valid brackets from successive sketches. The upper endpoint b certifies F_b(G)<=r. A positive lower endpoint a with F_a(G)>=r also proves existence of the positive root; a=0 alone does not establish existence when rank(M)<=r. The test includes a rank-deficient case for that limitation.

For the ideal direction D(lambda)=M(M^T M+lambda ||M||_F^2 I)^(-1/2), singular values are sqrt(p_i/(p_i+lambda)). Choosing the upper endpoint gives a safe norm and the relative Frobenius error bound

    ||D(b)-D(lambda_*)||_F / ||D(lambda_*)||_F <= 1-sqrt(a/b).

Indeed the ratio of the individual nonzero singular values is sqrt((p_i+lambda_*)/(p_i+b)), which is at least sqrt(a/b). A 5% relative direction-error guarantee therefore requires only the rational check a>0 and a >= (19/20)^2 b. This result certifies the effect of scalar damping error on the exact direction, not numerical inverse-square-root rounding or the entire implemented update. A failed tolerance gate calls for a stronger bracket or a separately qualified fallback. No such full fallback kernel is executed here.

## 4. Executed reference panel

20 cases: n=16 and 32, five exactly constructed integer momentum spectra, public sketch roots 2900 and 2901. The integer momentum M=diag(w) Hadamard has eigenvalues p_i proportional to w_i^2. Flat w=1; moderate w_0=round(2 sqrt(n-1)), remaining weights 1; extreme spike w_0=8n, others 1; two-level first two weights n, others 1; geometric integer rounded weights descending geometrically from 64 to 1. All matrices have full rank. These structured Hadamard fixtures and repeated spectra are diagnostics, not a distribution of learned gradients. The target is r=n/4. Start with k=0 and try nested sketches k=1,2,4 if needed. No exact eigenbasis is supplied to the certificate. The known spectrum is used only for the FP64 evaluator and fixtures.

All 20 brackets contained the numerical oracle root. 16/20 met the exact 5% direction-error gate. Maxima over the two sketch roots in each dimension/profile are below. Errors and guarantees are percentages.

| n | Profile | Qualified | Last k | Max certified relative error | Max observed relative error |
|---:|---|---:|---:|---:|---:|
|16|Flat|2/2|0|0|0|
|16|Moderate|2/2|1|0.219854|0.009357|
|16|Extreme spike|2/2|1|0.000143|0.000054|
|16|Two-level|2/2|2|0.008328|0.000117|
|16|Geometric|0/2|4|100|4.557302|
|32|Flat|2/2|0|0|0|
|32|Moderate|2/2|1|0.014715|0.000303|
|32|Extreme spike|2/2|1|0.000668|0.000249|
|32|Two-level|2/2|2|0.001248|0.000008|
|32|Geometric|0/2|4|100|13.878769|

In qualified cases the upper-endpoint ideal norm-squared ratio F_b(G)/r is at least .999832879 (numerical diagnostic). In geometric cases it falls to .769267896. All geometric cases remain unqualified under the exact error gate, including the two n=16 examples with observed errors below 5%. This is appropriate conservatism. Even an oracle-accurate upper candidate cannot be promoted if the lower bracket is insufficient.

Mean total time including rational Gram, initial moments and all attempted sketches, per dimension/profile cell, ranges from 3.42 to 135.85 ms. The Gram time is allocated in full to each of the two sketch trials. This prototype forms a dense Gram and repeatedly computes exact rational summary matrices; it does not establish a speedup over dense floating eigensolvers. The upper endpoint controls an ideal direction whose full matrix computation is still required. The next practical path needs an outward-certified numerical summary or deterministic/probabilistic residual bound with accounted error and cost. No physical quantum circuit, quantum observation cost reduction, optimizer reward or accelerator benchmark.

## 5. Verification

Actual local commands:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q damping29.py /mnt/data/atg28/spectral28.py
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python damping29.py
    python -m py_compile damping29.py

Four targeted test functions passed in .67 s, two new and two ATG-28. For a fresh checkout run the same pytest command with spectral28.py in place of the local absolute path. New checks compare exact trace inequalities to full rational inverses for noninvariant subspaces, verify basis-change invariance, flat and invariant-tail equality and the rank-deficiency limitation. Full 20-row panel executed and parsed. Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0, SymPy 1.14.0, CPU, single BLAS/OMP thread. Tested source blob f67d53711c304dd412575e24d8d4825be5ac662f, SHA256 de604bb8b290f13a1c7786abdb15c1f46711ebc4f47eb607dff4a89a3fb0fd02; remote readback at 9b59a6e5ca26d0f8c007c86f3f7c10b56d7a2a5e matches. The entire archive is unavailable locally because git ls-remote could not resolve github.com; python -m ruff check . failed with No module named ruff. No full archive suite or CI claim. No generated runs committed. The profile construction, roots, target, tolerance, sketch ladder and dyadic precision were selected for this exploratory study.

## 6. Continuation

ATG-30: a numerical residual/purity enclosure with explicit finite-precision accounting, tested at realistic rectangular matrix shapes. Compare sketch and full fallback total cost. For broad residual spectra investigate block or moment quadrature approximations of the resolvent instead of a single isotropic residual, and charge any additional Gram applications. Carry the exact direction-error gate into a separate, resource-capped real-momentum replay only with operator approval. Separately, implement a small explicit quantum circuit estimator for a chosen spectral moment, recording state preparation and shot cost before making any advantage claim. The prior moving-reference control comparison is still deferred. This theorem uses elementary matrix algebra, independently of Schanuel.
