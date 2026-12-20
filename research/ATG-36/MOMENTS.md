# A scalar shortcut for ATG-34

## Exact-real certificate

Let $X$ be nonzero, $n$ its smaller dimension and $G=X^*X$ after transposing to put the smaller dimension on the right. Let $x_i$ be its eigenvalues, $t=\sum_i x_i$, $p=\sum_i x_i^2/t^2$, and $0<r<n$. Use the target from [ATG-34](../dg-atg-rl/ATG-34.md). A rescaling of $X$ simply rescales the damping parameter. The ideal direction is $Y_*=X(G+\lambda I)^{-1/2}$ at the positive solution of

$$ R(\lambda)=\sum_i\frac{x_i}{x_i+\lambda}=r. $$

**Claim.** If $rp<1$ then this solution exists, and the single rescaling $Y_0=\sqrt{r/t}\,X$ obeys

$$\frac{\|Y_0-Y_*\|_F}{\sqrt r}
\le\frac{\sqrt{r(p-1/n)}}{1+\sqrt{1-rp}}.$$

This bound costs two scalar moments. Its use here was prompted by comparing a lower and upper estimate on one quantity in the symmetric-powers manuscript. The proof uses elementary inequalities.

### Derivation

Give each positive eigenvalue probability $x_i/t$, and write $E$ for expectation under this law. Then $E x=tp$. Cauchy–Schwarz gives $\operatorname{rank}G\ge1/p>r$. The strictly decreasing $R$ starts above the target and tends to zero. Jensen applied to the reciprocal under this law, and to the concave function $x/(x+\lambda)$ under the uniform law on all $n$ coordinates, yields

$$ t(1/r-p)\le\lambda\le t(1/r-1/n). $$

Put $f_i=\sqrt{t/[r(x_i+\lambda)]}$. In this probability space $E f^2=1$. The squared relative error is $E(f-1)^2$. The reciprocal has $E f^{-2}=r(p+\lambda/t)\le1+r(p-1/n)$. Hence

$$ E(f-f^{-1})^2\le r(p-1/n). $$

As $f\le(1-rp)^{-1/2}$, multiply the integrand by $(f/(1+f))^2$ to get the claimed estimate. Any upper bound on $p$ works by monotonicity within the indicated domain. When $rp\ge1$, the rank test is inconclusive. A full-rank matrix with one overwhelming singular value exhibits this case. Tiny scalar discrepancies do not certify singular vectors or operator norm.

### Implementation and trust

`moments.py` imports the unmodified [ATG-34 implementation](https://github.com/patrickdugan/TranscendgramReals/blob/6cb1be8aea40753de4fce61f719badb4e25fd581/research/dg-atg-rl/atg13/hybrid34.py). `integer_certificate` computes the two traces exactly on integer data and makes outward square-root comparisons using rational checks. Its conclusion concerns the ideal scalar direction. The floating implementation uses the original represented Gram, its Frobenius norm bound and error budget.

For the positive sum of squares $\hat t$, use the inherited $\gamma=\gamma_{2|X|+2}$ bound, so $t$ is between $\hat t/(1+\gamma)$ and $\hat t/(1-\gamma)$. The original preparation bounds the norm of $X^*X/\hat t$ by `prep.g.n + prep.g.e`. Multiplication by $1+\gamma$ and squaring therefore upper-bounds purity. Cap it at one by positivity. Take a downward dyadic scale $s\le(1-4\gamma)\sqrt{r/t_{\rm hi}}$. The loss from scaling is at most $1-s\sqrt{t_{\rm lo}/r}$. A single normal binary64 multiplication adds relative error at most $2^{-53}$ in the output norm units. The wrapper independently checks the represented squared Frobenius norm against $r$, with the ATG-34 upper bound, and adds the two losses to the theorem bound before applying $1/20$.

The contract assumes finite normal BLAS operations under the original arithmetic model. Subnormal scalar results are rejected. The full BLAS implementation and its floating assumptions have no formal audit here. On regular inputs that miss the gate, the reference tries the same stages with the prepared Gram. The harness uses a separate SVD oracle for every accepted output. Timings include the checks. For an invalid preparation the wrapper refuses the input. It never overwrites the original implementation.

## Experimental decision

The upstream panel uses `fixture(4*n,n,kind,34010+n)` across three widths and six spectra. The diagnostic panel rotates eight equally spaced singular-value ranges $[1-s,1+s]$ with three seed choices at each width. All tests use $r=n/4$. The 72 diagnostic examples concentrate on the transition region by design. They do not estimate its prevalence in training.

| Panel | Scalar route | Fallback success | Rejected | Counted matrix products before / after |
|---|---:|---:|---:|---:|
| Original 18 | 3 | 12 | 3 | 336 / 333 |
| Varying spread, 72 | 45 | 27 | 0 | 324 / 207 |

The three rejections are the original rank-one controls. Every fallback success reproduced the original array exactly on this machine. The largest observed relative error on the scalar route was about 0.022112. Its largest certificate was at most 0.047659. The diagnostic grid accepted through $s=0.15$ and fell back from $0.18$. These are sampled endpoints. Counts refer to instrumented matrix multiplications of varying shapes.

The [CPU samples](timing.json) used Python 3.12.10, NumPy 2.5.4, one requested OpenBLAS and OMP thread, two warmups and 11 shuffled pairs at $256\times64$. On the flat input, medians were 4.932 and 1.131 ms. At spread 0.12 they were 5.880 and 0.724 ms. At 0.18 the fallback cost 6.122 ms against 5.748 ms. The rank-one control was omitted from timing. Fluctuations also occurred between equivalent fallback computations. This small single-host run supports using the shortcut as an experimental branch. Keep the incumbent for training. Qualification would require measured coverage on saved layer gradients and matched-quality optimization against the [later GPU branch](https://github.com/patrickdugan/TranscendgramReals/tree/77de4aa02e5312161dd02d629c6694dc98d068c9) on its own hardware.

## Failure of direct rank amplification

For $A=\operatorname{diag}(4096,0,\ldots,0)$ of dimension eight, $A^{\otimes j}$ has rank fraction $8^{-j}$ and norm $4096^j$. A fixed rank fraction leaves singular magnitudes arbitrary. Conversely, a numerically tiny full-rank residual has rank fraction one. Raising a signal with a nonzero defect to tensor powers also compounds the defect. If a target keeps fraction $1-\eta$ while each of $M$ rivals keeps at most $\rho<1$, a sufficient test with error budgets $a,b$ needs $(1-\eta)^j\ge1-a$ and $M\rho^j\le b$ simultaneously. With $\eta>0$ the two requirements can have disjoint integer ranges. Repeated use of the same idempotent leaves its rank unchanged. No literal tensor power is materialized in this optimizer.
