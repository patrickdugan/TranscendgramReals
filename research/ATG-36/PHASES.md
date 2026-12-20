# Exact phase robustness and the limits of packing

## A direct test on the archived models

The inputs are all eight learned quantized weight matrices from [TGR-CREAL-INTERPRETER-01](https://github.com/patrickdugan/TranscendgramReals/blob/6cb1be8aea40753de4fce61f719badb4e25fd581/research/TGR-CREAL-INTERPRETER-01/REPORT.md). The original model clips $Ws-1/2+d(u)$ coordinatewise into $[0,1]$, where weights have denominator 1024 and $d=(\tanh u-\tanh(u+1/32))/2$. Its nuisance update preserves $[-1,1]$. The derivative bound gives $-1/64\le d\le0$. Add an arbitrary perturbation in $[-\delta,\delta]$ to each preactivation at every step. The recorded permutation $g$ is a proposal checked against the actual weights.

In phase $j$ use a box with its distinguished coordinate in $[1-e_j,1]$ and all others in $[0,e_j]$. Allow $1/8\le e_j\le1/4$ so every original input is covered with separated labels. For output $i$ write $v=W_i$ for an off coordinate and $v=-W_i$ when $i=g(j)$. Before clipping, maximize the output for an off coordinate or one minus the output for a target. The exact maximum on the relaxed box is

$$ a_{ji}+b_{ji} e_j+\delta,\qquad
b_{ji}=\max(0,-v_j)+\sum_{k\ne j}\max(0,v_k), $$

with $a_{ji}=v_j-1/2$ off target and $a_{ji}=v_j+3/2+1/64$ on target. The clipped box condition is precisely that each maximum is at most $e_{g(j)}$. Optimize $\delta$ over this linear program. A shared nuisance value creates no issue because every inequality is universal. Allowing the whole interval for $d$ relaxes the actual attention law. The optimum refers to these box widths and this interval.

SciPy proposes an active set. Rational elimination reconstructs primal $x$ and nonnegative dual $y$, with $Ax\le b$, $A^Ty$ the objective and $b^Ty=\delta$. The verifier rebuilds the inequalities from the inputs and checks those identities using fractions. A second check enumerates 14,144 coordinate extrema on all box vertices for the four smaller models. Arbitrary long trajectories follow by induction, including adversarial changes in disturbance. This covers the declared clipped core and its phase observable.

| Seed | Fixed width 1/8 | Optimized guarantee |
|---:|---:|---:|
| 20261715 | 0.422607 | 0.427445 |
| 20261716 | 0.421997 | 0.426324 |
| 20261915 | 0.413208 | 0.420505 |
| 20261916 | 0.406250 | 0.412600 |
| 20262315 | 0.394775 | 0.398599 |
| 20262316 | 0.379517 | 0.387246 |
| 20262515 | 0.367310 | 0.376371 |
| 20262516 | 0.378296 | 0.381860 |

Decimals are rounded for reporting. Use the fractions in [receipt.json](receipt.json) to set a gate, or the common conservative value $3/8$. The optimality certificates apply separately to each model. They do not exclude stronger invariant shapes or better analysis of the attention term.

## Finite counterparts of rank, leading coefficient and trace tests

For a permutation matrix $P$ with cycle lengths $d_i$ the exact identity

$$ \det(I-zP)=\prod_i(1-z^{d_i}) $$

shows that the order at one equals both the cycle count and $\dim\ker(I-P)$ over the reals. The leading coefficient in $1-z$ is $\prod_i d_i$. Each cycle contributes one constant vector, and all eigenvalues are roots of unity. The fixed point trace $t_j=\sum_{d\mid j}d c_d$ recovers the cycle counts $c_d$ recursively by divisibility. The code checks both ways on all 873 permutations of sizes one through six and all eight learned maps. Each learned map is one cycle. For a one-cycle label of length 13 the order is one and the leading coefficient is 13.

A triangular trace average gives an exact finite-window remainder. Let $n$ be the state count, $T\ge1$ and $r_i=T\bmod d_i$. Then

$$
\frac nT+\frac{2}{T^2}\sum_{j=1}^{T-1}(T-j)t_j
=\#\{\text{cycles}\}+\sum_i\frac{r_i(d_i-r_i)}{T^2}.
$$

Count pairs of indices in $[0,T)$ that agree modulo each $d_i$. Their residue bins differ by at most one, giving the stated correction. It is bounded by $\sum_i d_i^2/(4T^2)$. This licenses a floor operation when that bound is strictly below one and the average is exact. For uncertain traces use the weighted sum of their error intervals and intersect the corrected interval with the integers.

An arbitrary deterministic map adds only transient zero eigenvalues after ordering by distance to the cyclic part. The determinant and order persist. Transients add their count divided by $T$ to the average. General real matrices need semisimplicity at one. A two-dimensional Jordan block there gives order two but kernel dimension one. Over fields of characteristic dividing a cycle length even the permutation multiplicity can change. A total relation needs the [reversible factor](../TGR-RELATION-SIEVE-01/REPORT.md) and its reachability checks before this calculation can replace recurrence. A periodic label does not determine the internal continuous state.

## Why the flag packing shortcut fails

The [finiteness manuscript](https://github.com/openai/math/blob/25d68c071b4859f800ddbe07a3d51f37830104d2/preprints/Finiteness-of-Tate-Shafarevich-groups-of-abelian-varieties-over-number-fields-December-19-2026/build/main.tex) requires an exponential moment bound on a join across independent registers. Its sharp flag theorem, `thermal:exact`, and its paragraph comparing Gaussian maxima motivate the following **classical iid** calculation. The proof here is independent of the arithmetic conclusions.

Let $Y_i$ be bounded, centered, variance-one scores in a common probability space. Make iid copies indexed by $j$. Set $S_i=\sum_j w_jY_i^{(j)}$ with nonnegative weights and $B=\sum_j w_j^2$. Ask for the smallest $H$ with

$$ \log E\max_i \exp S_i\le B/2+H $$

at all scales. Here logarithms are natural. If any individual $Y_i$ violates $E\exp(wY_i)\le\exp(w^2/2)$ at one positive weight, independent repetition multiplies that excess, forcing infinite $H$. Otherwise the union bound gives $H\le\log M$, where $M$ counts distinct scores up to almost-sure equality. For the reverse bound use $k$ equal weights $\sqrt{B/k}$ at fixed $B$. Bound the maximum below by the sum over distinct scores minus the sum of pairwise geometric means. Taylor expansion of each bounded random variable gives the Gaussian moment limit as $k\to\infty$. Writing $d_{ij}^2=E(Y_i-Y_j)^2$, we obtain

$$ e^H\ge M-\sum_{i<j}e^{-B d_{ij}^2/8}. $$

Letting $B$ increase gives equality $H=\log M$ in the finite case. For a finite cap on $B$ the displayed inequality still applies at any allowed $B$ provided arbitrarily many iid copies are permitted. This argument depends on a common classical law. Pairwise classicality in a lattice does not provide that law.

**Application.** Choose a column uniformly from each archived matrix, center each row and divide by its own standard deviation. Audit the resulting joint row scores, with zero root and independent column draws per register. All 72 rows have standardized third moment at least one by integer comparison. At weight $1/2$, the cubic Taylor lower bound for the exponential gives

$$ e^{-1/8}E e^{Y/2}\ge(7/8)(1+1/8+1/48)=385/384>1. $$

The all-scale requirement fails in every model. All 328 within-model pairs have negative centered dot product, so $d_{ij}^2>2$. At $B=32$, the finite bound gives $e^H\ge M-\binom M2/256$. This rules out treating the observed row collection as a cheap source of coincident endpoints. Other register constructions must establish their own common law and scale bounds.
