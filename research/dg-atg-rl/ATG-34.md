# ATG-34: Certified adaptive tensor Muon (CPU qualification)

2026-12-15. Starting commit 83fea0ff06bd48965f88cc72e15db8c2c53f43f6; existing draft PR #2, branch research/atg-consolidation. The pinned recursive tree contains no AGENTS.md. No model training, accelerator jobs, paid compute, production changes or physical QPU runs. Verdict: **DETERMINISTIC_HYBRID_CPU_REFERENCE_PASS; LIMITED_CHECKED_COST_WIN; NATIVE_AND_LEARNING_UNQUALIFIED.**

## A. Mathematical audit

Write N=X/sqrt(t), where t is the represented positive FP64 sum of squares, and G=N^T N. Keep t fixed as an exact rational; trace(G) need not be exactly one. For PSD G,H, positive lambda, S=G+lambda I, T=H+lambda I, J=T^-1, E=G-H, R(G)=tr(G S^-1). The exact identity S^-1=J-J E J+J E S^-1 E J yields

    R(H)-R(G) = -lambda tr(J E J)+lambda tr(J E S^-1 E J).

The second term lies in [0,||E J||_F^2]. The linear term is generally nonzero; trace(G)=trace(H) alone is insufficient. ATG-33's diagonal-head/constant-tail model makes tr(J E J)=0 by zero projected diagonal and zero tail trace. For general PSD H, the signed linear term must be included in scalar certificates. Independently, K=(S^1/2-T^1/2)T^-1/2 satisfies S^1/2 K+K T^1/2=E T^-1/2. In left and right eigenbases, each entry of K equals E_ij /[(sqrt(s_i)+sqrt(t_j))*sqrt(t_j)]. This denominator is at least t_j. Thus ||K||_F<=||E J||_F. Since ||N S^-1/2||op<=1, ||N(T^-1/2-S^-1/2)||F<=||E J||F. This direction inequality requires no trace cancellation or commutation.

For nonzero G, R is strictly decreasing from rank(G) to zero. A unique positive root exists iff 0<r<rank(G). Independently checked positive endpoints a,b with R(a)>=r>=R(b) prove existence, bracket the root and imply ideal norm squared at b <=r. Comparing singular responses at b and the root yields relative error <=1-sqrt(a/b). With tau=tr(G), Jensen gives R<=n*tau/(tau+n*lambda); the upper bound tau_hi*(1/r-1/n) is valid for b. A lower endpoint from an approximate, nonmonotone search remains valid only if checked independently. The new code rejects when it cannot establish these endpoints.

ATG-33 probe reuse: for fixed A and independent Rademacher z, Y=||Az||^2, E Y=mu=||A||F^2 and E Y^2<=3 mu^2 (expand quadratic forms). e^-sY<=1-sY+s^2 Y^2/2; Chernoff with s=eta/(3mu) gives P(mean Y<(1-eta)mu)<=exp(-L eta^2/6) for mu>0. For L=128, eta=3/4 this is exp(-12). A fixed ladder of five operators independent of the validation signs can reuse signs and take the union bound 5 exp(-12). Selecting a rank from that ladder is safe on the simultaneous event; adapting candidate subspaces to the same validation signs, repeatedly sampling until passing, or claiming an episode-wide probability without a conditional union budget is unjustified. This code avoids stochastic certificates entirely: its random basis is a proposal and all residuals are deterministic checks. The fixed PRNG seed is not a statistical proof.

ATG-32 identity follows from T_d(z)T_k(z)=(T_(d+k)(z)+T_(d-k)(z))/2 and spectral functional calculus. Its Poisson trace tail bound follows by summing |tr T_j|<=n. The binomial factors for (1+2qz+q^2)^-1/2 give the autocorrelation polynomial; the coefficient sequence C(2j,j)/4^j decreases, so its factor tail is <=q^(d+1)/sqrt(1-q) and relative factor error <=q^(d+1)sqrt((1+q)/(1-q)); product error <=2e+e^2. These are exact-real results. The inherited FP64 ledger uses a polar-corrected witness and finite normal arithmetic assumptions; the source's midpoint cancellation in head correction is charged by the represented sum beta+c and coefficient intervals. No formal device or full legacy source/CI replay was completed. Earlier ATG-05--12 and ATG-19--21/28--31 were inspected through report excerpts; ATG-32/33 reports and key implementation sections were examined, not every historical implementation. No material theorem defect established in those portions.

## B. Noncommuting block model and weighted polynomial tail

For exactly orthonormal Q with k columns, P=QQ^T, W=I-P, d_i=q_i^T G q_i, B=W G W, set H=Q diag(d) Q^T+B. H is PSD; E has zero head diagonal and zero tail block. J is block diagonal, hence tr(J E J)=0 even for rough tail spectra and noninvariant Q. Let h=||GQ-Q diag(d)||F^2. The tail part ||E W||F^2=||Q^T G W||F^2<=h, and if ell is a certified lower bound for B restricted to W, then

    ||E J||F^2 <= h/(min(d)+lambda)^2 + h/(ell+lambda)^2.

Omit the head term for k=0 and the tail term for k=n. This bound drops all within-tail anisotropy from the ATG-33 residual. We check a dense Gram in this prototype. A thin proposal uses four powers and QR, a Ritz rotation and deterministic residual checks. Form B through skinny products using GQ, rather than dense projector multiplications. The exact full Gram eigen route is k=n; it checks the proposal through Rayleigh intervals, basis defect and the same residual theorem. No thin SVD is required by that route.

Use a certified tail interval [ell,u] from the centered Frobenius norm and optionally sqrt(||centered_B^2||F), intersect with PSD/trace bounds, and recenter to c0=(ell+u)/2, rho=(u-ell)/2. A positive radius floor only enlarges the interval. Z=(B-c0 W)/rho, ||Z||op<=1, Z^0=W. For lambda>0, let c=c0+lambda and q=rho/c<1. Tail inverse is c^-1 sum_{j>=0}(-q)^j Z^j. With moments m_j=tr(Z^j), storing powers to d yields m_(d+j)=tr(Z^d Z^j) for 1<=j<=d. The omitted rank-trace tail is bounded by (lambda/c) m_(2d) q^(2d+1)/(1-q), since |z|^(2d+1)<=|z|^(2d). With d=0 the reference instead directly encloses moments to 2 and uses m_2 for the remainder. This avoids a full eigendecomposition of B.

The degree-d inverse-square-root tail polynomial is c^-1/2 sum_{j=0}^d b_j(-q)^j Z^j, b_j=C(2j,j)/4^j. Its pointwise error is at most c^-1/2 b_(d+1) q^(d+1)|z|^(d+1)/(1-q). Weight by actual tail Gram in the emitted direction: the squared error is <= (u/c) m_(2d) [b_(d+1) q^(d+1)/(1-q)]^2. For d=0 replace m_0 by m_2, valid directly. This is a deterministic weighted RMS certificate, often sharper than uniform approximation over a rough interval. The total relative certificate adds scalar damping, weighted block residual, polynomial tail, arithmetic emission and explicit represented norm shrinkage, dividing absolute terms by sqrt(r). No training evidence follows.

## C. Numerical contract and checked dense route

All inputs are represented FP64 values. Assume normal finite round-to-nearest products, sums and division, no harmful underflow/overflow, dot/reduction errors bounded by gamma_j=j*u/(1-j*u), u=2^-53. Matrix witnesses carry an outward rational Frobenius error e and exact operator norm ceiling; product propagation is gamma_(2d+2)||Ahat||F||Bhat||F + e_A||B||op + (||A||op+e_A)e_B. Scalar conversion and cancellation, trace and norm reductions, and output scaling are charged. If ||V^T V-I||F<=delta<1/2, polar correction Q exists and ||Q-V||F<=delta; for square or rectangular V this follows singular-value-wise from |s-1|<=|s^2-1|. Exact witnesses allow us to use ||Q||op=||W||op=1 and ||Z||op<=1. Check projected Rayleigh coefficients by explicit dot-product enclosures. Numerical root proposals are heuristic; both endpoints are checked in rational arithmetic. Final output norm uses an outward reduction bound; shrink if necessary and charge adjustment. The code assumes arithmetic conditions, and does not prove them on arbitrary BLAS, subnormal data, mixed precision or devices.

The independent checked-SVD comparator in probe34.py uses two polar-corrected bases, a Frobenius reconstruction residual, Weyl singular intervals and the same fixed-scale damping target. The rectangular damped-polar map is Frobenius Lipschitz 1/sqrt(t*b) by self-adjoint dilation and divided differences of f(s)=s/sqrt(s^2+t*b). The comparison charges reconstruction and coefficient errors and checks the norm. The Gram model instead can amplify conditioning errors as lambda shrinks; on extreme spikes its certificate is looser. A numerically rank-one rotated matrix may have tiny nonzero represented singular values; the code rejects it for an unprovable/budget-exhausted positive root, not on a claim of exact rank one. An exact rank-one negative control is also tested. No unchecked dense rescue.

## D/E. Executed CPU benchmark

The cascade shares one Gram. A cheap heuristic uses n*||Ghat||F^2: <1.01 selects isotropic degree 0, then degree 4; >2.5 selects rank-one constant, then degree 8 hybrid; other cases select broad degree 4 then 8. All ladders end with checked Gram eigen. Failed attempts, residual checks, root checks, array allocation and full direction formation are included in timing. The router thresholds/rank ladder were author-selected, not learned. It is not a matrix-free cascade; high dimensions and repeated proposal work can dominate. The constant comparator is a new checked degree-zero tail approximation, not a reproduction of ATG-33's stochastic selector.

18 development fixtures: m=4n, n=32/64/128; flat, rough-spike tail with singular factors uniform [.8,1.2], geomspace(3,1), extreme spike, IID, rotated rank-one; fresh independent seed per shape, randomized execution order and three repetitions. Numerical SVD reference computed outside timing. Accepted outputs compared to ideal at r=n/4. The following sums are sums of per-case median wall times including negative controls (not independent latency samples).

| Route | Qualified / 15 positive cases | Max certified error | Max observed error | Sum median ms (18) |
|---|---:|---:|---:|---:|
| Constant tail rank one | 6 | 0.1000% | 0.03748% | 54.89 |
| Broad degree 8 | 9 | 0.1012% | 0.03748% | 92.63 |
| Hybrid rank one degree 8 | 15 | 4.4353% | 0.93064% | 131.59 |
| Checked Gram | 15 | 0.2052% | 0.03748% | 176.79 |
| Cascade | 15 | 0.2623% | 0.06426% | 112.77 |

All three rotated rank-one controls rejected by every route. Cascade never used dense fallback on positive cases, did try it on three controls. Hybrid covers all three rough tails where new constant comparator rejected, as well as all IID/geometric positives. ATG-33 historical random rough cases rejected 6/6; this is a cross-fixture comparison only. Same-seed historical ATG-33/32 source runs were not performed, so do not call this a matched win over those implementations. Aggregate cascade speed vs checked Gram 1.57x. Raw receipt records per-case timings, error components, norms, rejections, route histories and explicit GEMM call counts (eigensolver/QR internals excluded).

Additional physical-shape qualification, isolated processes, one BLAS thread, three repeated runs per arm, randomized arm order. Target r=128. RSS is process high-water including interpreter and fixture creation, sampled before reference evaluation; it is not incremental kernel memory. Same-direction references use the same damping target. Raw gradient, vanilla and Prime v0.12 FP64 schedules, and fixed lambda=3/n use different update semantics; no native BF16 claim. Fixed damping happens to match flat-spectrum target but is not matched in general. Norms and complete timing are in large.json.

| Physical shape / profile | Cascade ms / RSS KiB | Gram ms / RSS KiB | Checked SVD ms / RSS KiB | Cascade error bound |
|---|---:|---:|---:|---:|
| 512x2048 rough | 182.98 / 195612 | 239.08 / 157116 | 520.21 / 165264 | 0.09995% |
| 2048x512 IID | 99.35 / 162564 | 285.35 / 148992 | 561.02 / 165160 | 0.28905% |

Cascade speed 2.84x / 5.65x versus independently checked SVD, 1.31x / 2.87x versus checked Gram. The rough route pays 40 explicit GEMMs vs Gram's 5 (skinny vs square costs differ); IID uses 6. SVD explicit GEMMs exclude decomposition. Peak process RSS on rough is worse than Gram and SVD. Prime median 178.39/188.45 ms, vanilla 199.81/195.22 ms, raw 0.95/3.05 ms; these are descriptive FP64 reference timings, no direction-matched or training superiority claim. The 2048x2048 campaign timed out before any receipt for that shape; other ATG-09 physical classes (including 8960x2048) remain untested. Neither CUDA nor TPU execution is qualified. The checked Gram route's max accepted extreme-spike error ceiling rises with n on the small panel (0.1000, 0.1028, 0.2052 percent); no blanket stability guarantee. No fresh-seed holdout large enough for a statistical generalization claim.

## F. Computable reals: a concrete rational synthesis certificate

For rational q in (0,1), seek rational degree-d p with p>=0 and (1-delta)^2 <= (1+qz)p(z)^2 <= (1+delta)^2 on [-1,1]. This is a quantified real-algebraic feasibility problem, including coefficient rounding intervals and rational spectral domains. Polynomial/resolvent schedules can include finite discrete hardware costs and semialgebraic arithmetic bounds. Exact rational Bernstein or Sturm proofs check a proposed schedule offline. Example q=1/4, p=1-z/8+3z^2/128, delta=1/100: after z=2t-1, the three constraint polynomials have strictly positive minimum Bernstein coefficients 115/128, 371979/40960000, 455171/40960000. Executed exact SymPy test certifies a uniform 1% relative inverse-square-root error. No exponential-field oracle is needed. ATG-19--21 policy synthesis with arbitrary exponentials/log odds can require real exponential-field reasoning; their conditional Schanuel prime-log equality test helps isolate exact equality branches, with no demonstrated runtime advantage. Close Schanuel-dependent optimizer-coefficient synthesis unless an actual exponential objective or boundary condition requires it.

## G. Quantum access diagnostic

For real X, prepare |psi>=sum X_ij |i>|j>/||X||F. The reduced column register is G/trace(G). Use two independently prepared copies, H on an ancilla, controlled-SWAP of corresponding column qubits only, H then measure ancilla. P(0)=(1+tr(rho^2))/2. Exact statevector simulation on X=[[1,2],[3,-1]] uses two row and two column qubits plus one ancilla: P(0)=0.7822222222222222, purity=0.5644444444444444, matches independent Gram computation. General register sizes ceil(log2 m),ceil(log2 n), total 2*(logceil m+logceil n)+1 qubits; two arbitrary amplitude preparations per shot with O(mn) generic gate/data cost absent structured access, logceil n controlled swaps (each Fredkin decomposable into three-qubit/two-qubit gates), two H and a measurement. Hoeffding for additive purity epsilon, failure delta gives shots >=2 log(2/delta)/epsilon^2, 10,596,635 shots for epsilon=0.001, delta=.01; near-flat n=2048 with 10% relative purity precision needs 4,444,550,745 shots. Each shot consumes two state preparations; even tensor structure/amortization must account for independent copies, reload, precision and circuit coherence. A purity scalar cannot emit a full classical optimizer direction. ATG-28's negative sampling baseline survives. Close this access model for native optimizer routing; no advantage claim.

## H. Reproduction and gate

From research/dg-atg-rl/atg13 (Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0, SymPy and pytest):

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q hybrid34.py probe34.py
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python hybrid34.py > receipt.json
    python probe34.py > misc.json
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python probe34.py 512 2048 rough cascade
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python probe34.py 2048 512 iid gram

Actual test run: 5 passed in 0.81 s; 90 noncommuting theorem checks, exact rational moment/rank checks, oracle comparisons, transpose tests, rank-deficient rejects, checked SVD checks, rational synthesis and quantum statevector check. Synthetic seeds, degree/rank/threshold choices and timings are author-selected. Source hashes in SHA256SUMS. Local full repo checkout unavailable (`git ls-remote` failed: Could not resolve host: github.com); connector can read/write files but does not supply a native checkout. Full archive replay, Ruff, CI, formal machine proofs and native arithmetic qualification remain open. Source snippets and partial audit are distinguished from independent experiments.

| Qualification | Verdict |
|---|---|
| Mathematical | exact-real block/residual/moment bounds pass analytical audit; no full legacy proof audit |
| Numerical | conditional FP64 tested reference pass; extreme/dynamic-range and mixed precision open |
| Computational | limited checked CPU win at two physical orientations; peak RSS and larger shapes open |
| Learning | untested; keep incumbent Prime |
| Quantum | exact small diagnostic pass; access-model cost negative |
| Schanuel | no demonstrated contribution to matrix optimizer synthesis |

Smallest next accelerator experiment, only after operator authorization: RTX 3050 or 5080, no training, capture synthetic 512x2048 and 2048x512 matrices for 4 fresh seeds/profile, compare native Prime, checked Gram and candidate (FP64 reference, FP32/BF16 proposal + FP64/FP32 checked ledger). Charge device sync, casts, memory, all attempts and output. Require same target r, <=5% full direction error, norm ceiling, no false accept and aggregate checked latency below Gram; stop if certificate work or memory erases savings. Then qualify 2048 square and 8960x2048 only if first stage passes. No optimizer promotion or training until separate matched learning gate.
