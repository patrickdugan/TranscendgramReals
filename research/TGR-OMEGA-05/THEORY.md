# TGR-OMEGA-05 · Bounds for equivalent programs

## 1. Changes of language with multiplicity

Fix a finite set of semantic classes. Every program terminates and passes the same verifier. Programs are binary prefix words, and the weight of class $i$ is the **sum** of $2^{-\ell}$ over its implementations. Write $m$ and $x$ for the old and new raw class masses. All classes retain at least one implementation. Curricula, record costs, the table evaluator and the 100 test tasks stay fixed.

**General translation bound.** Suppose every old program maps to an equivalent new one with at most $b$ extra bits and at most $f$ old programs per image. Suppose a reverse translation costs at most $a$ extra bits with at most $g$ new programs per image. Then

$$
L m_i\le x_i\le U m_i,\qquad
L=2^{-b}/f,\quad U=g\,2^a,\quad \kappa=U/L=fg\,2^{a+b}.
$$

Indeed each old weight is at most $2^b$ times its image weight. Summing over a class counts each new weight at most $f$ times. The reverse argument gives the upper bound. Either translation alone only supplies its own inequality. Both constants are sharp. One class can collapse groups of $f$ equally long programs into one longer word, while a second class expands each program into $g$ shorter words. Common padding ensures Kraft feasibility.

**Exact equal-length interval.** Let class $i$ originally contain $n_i$ programs of length $\ell_i$. After edits it has $l_i\le k_i\le u_i$ programs with lengths in $[\ell_i-a,\ell_i+b]$, independently for every final program. The precise coordinate limits before Kraft are

$$
L_i=\frac{l_i}{n_i}2^{-b},\qquad
U_i=\frac{u_i}{n_i}2^a,\qquad
L_i m_i\le x_i\le U_i m_i.
$$

This follows term by term and improves the translation bound when a count ratio is nonintegral. For common counts $n,l,u$ use $\kappa=(u/l)2^{a+b}$. Adding and deleting can occur in different classes. If $l=0$, an entire class can disappear and the finite ratio guarantee no longer applies. A model that changes the available dataset records would require a new selection problem.

**Unequal lengths.** Count ratios alone can be misleading. Order a class's original weights $w_1\ge\cdots\ge w_n>0$, allow at most $d<n$ removals and at most $h$ additions of reference weight at most $w_1$, then apply the length budgets. The sharp coordinate bounds, whenever the extremal words fit, are

$$
2^{-b}\sum_{j=d+1}^n w_j \le x_i
\le 2^a\left(\sum_{j=1}^n w_j+h w_1\right).
$$

Delete the heaviest $d$ to minimize. Retain all and add $h$ heaviest allowed equivalents to maximize. If only the spread $w_1/w_n\le D$ is known, the lower and upper multipliers can be replaced by

$$
2^{-b}\frac{n-d}{n-d+dD},\qquad
2^a\left(1+\frac{hD}{D+n-1}\right).
$$

For the first extremum take $d$ heaviest and $n-d$ lightest at the spread limit. For the second take one heaviest and $n-1$ lightest. With binary lengths, round a non-dyadic spread cap down to the largest allowed power of two for sharpness. Deleting just one of two implementations can destroy almost all class mass as $D$ grows.

## 2. Selection and total variation

Let $C_A$ be the classes directly witnessed by curriculum $A$. For $E=C_A\setminus C_B$ and $F=C_B\setminus C_A$, cancel shared terms first. Then

$$
x(C_A)-x(C_B)\ge\sum_{i\in E}L_i m_i-\sum_{i\in F}U_i m_i.
$$

Swapping $A,B$ gives the other endpoint. With uniform factors, $m(E)>\kappa m(F)$ certifies strict preference. Necessity holds if the adverse corner fits. To test whether $A$ can **ever** win, increase every class in $C_A$ to its upper bound and lower the others. This simultaneously maximizes its margin against all alternatives. Failure at this corner excludes $A$ unconditionally. A passing corner over capacity needs a separate feasible witness. The checker demands one for every retained choice.

Normalize to $p=m/\sum m_i$ and $p'=x/\sum x_i$. Take $L=\min_i L_i>0$, $U=\max_i U_i$ and $\kappa=U/L$. Any event of original mass $t$ has new mass at most $\kappa t/(1+(\kappa-1)t)$. Subtract $t$ and maximize at $t=1/(1+\sqrt{\kappa})$ to obtain

$$
\operatorname{TV}(p,p')\le\frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1}.
$$

For $\kappa=1$ the distributions agree. The bound is attained for $\kappa=16$ in both main grammars. One macro and two primitives together carry $1/5$ of the original probability. Give them maximal weights and the rest minimal weights. Their new probability is $4/5$. More generally one can approximate the maximizing event by dyadic counts and use common padding. The constant is therefore sharp over finite grammars.

**Exact finite correction.** In the experiment one mass unit is $2^{-\max_i \ell_i-b}$, with capacity $C$ units. Let $S_i$ be the attainable integer masses of class $i$ over its counts and length assignments. For an event $E$, put $z=\sum_{i\notin E}\min S_i$. Compute the largest attainable sum $y$ inside $E$ that fits $C-z$. Its maximal new probability is exactly $y/(y+z)$, since lowering exterior weights always helps. Iterated set addition computes $y$. Maximize $y/(y+z)-p(E)$ over events. By symmetry only the numbers of included primitives and macros matter, giving 66 event types. The implementation reconstructs the winning code. Distinct mass vectors are counted by retaining the number of ways to attain each partial total, counting a class weight once irrespective of spelling.

The continuation kernel is unchanged. Each task identifies its starting class, so the task blocks have disjoint support and the TV distance is exactly the class distance. An additional shift of radius $\rho$ gives a distance from the original law at most the sum of both distances, capped at one. This distance estimate on its own cannot bound changes of the optimizing curriculum.

## 3. Coupled transfer and a sharp phase boundary

Let $\lambda$ be the original macro-to-primitive mass ratio. In the common-count model put

$$
r=\frac{\lambda}{\kappa}=\lambda\,\frac{l}{u}\,2^{-(a+b)}.
$$

Deployment draws a starting class by normalized mass, then follows the [OMEGA-03 continuation law](../TGR-OMEGA-03/THEORY.md) at $s=3/4$. Under coupled evaluation the same edited code determines selection and deployment. Let $G$ denote the minimum success gap of an Ω optimum over a primitive optimum, over all allowed edits and ties, before further shift.

**Theorem.** Assume the code with $u$ shortest implementations per primitive and $l$ longest per macro fits, $r\le16$, and the displayed expression is nonnegative. In the indicated phases the exact gap is

$$
G=\frac{1}{20(2+r)}
\begin{cases}
9r-\max(12,4+2r)&\text{individual},\quad r>1,\\
19r/2-6&\text{ring},\quad 1/2<r\le2,\\
59r/4-6&\text{ring},\quad r>2 .
\end{cases}
$$

*Proof.* Scale by the maximal primitive mass. All primitive weights are at most one and every macro weight is at least $r$. The [OMEGA-04 lower bound](../TGR-OMEGA-04/THEORY.md#5-closed-phase-boundary-for-the-two-layouts) uses only these inequalities, the optimizer constraints and the conditional success rates. It therefore holds over the entire enlarged language family. In brief, for target gap $G$ raise all primitive masses to one in the centered payoff. With four selected macros reduce their masses to that of the lightest, omitted one. Their centered coefficients are nonnegative. The homogeneous task counts imply a nonnegative sum of all five centered macro coefficients, so reduce their common weight to $r$. With five selected macros all five coefficients are nonnegative and may be reduced directly. The hypothesized endpoint realizes this bound and the tie-minimizing choices. A negative homogeneous expression already disproves strict dominance even if further nonuniform edits do worse.

For a given pair let $d_j\in\{-1,0,1\}$ be its success difference and $P$ its nominal law. The sharp lower expectation over all complete-task laws within TV $\rho$ is

$$
\max_{t\in\{d_j\}}\left[\sum_j P_j\min(d_j,t)-\rho(t-\min_j d_j)\right].
$$

Clipping at $t$ proves each lower bound. Transfer probability from highest-payoff tasks first to one minimum-payoff task until the budget is exhausted or the minimum saturates. The last active level certifies equality. Minimize this value jointly over languages and allowed pairs. If $G>0$ and the minimizing pair has a loss task, moving $G/2$ winning mass to losses attains zero. The range bound $G-2\rho$ proves that no earlier reversal is possible. Thus **strict dominance holds exactly for $G>2\rho$** in our positive cases. When $G\le0$ the center already defeats strict dominance. At larger shifts the worst language may change.

At TV zero the separated-phase cutoffs are $r>4/3$ on individual records and $r>12/19$ on the ring. At TV $1/64$ they rise to $r>106/67$ and $r>58/71$, from solving the first and second branches. The higher branches pass automatically within the theorem's range. Equality permits a tie.

## 4. Exact budgets on the number of edits

For the individual layout define $e=\sum_i|k_i-2|$. This counts added or removed programs across the grammar. Recoding is budgeted separately. Exchanging equal-length implementations without changing counts cannot improve the adversary's options. There is one record per class, so an Ω choice $A$ consists of four heaviest classes.

**Discrete optimization.** For each curriculum pair, let $c_i$ denote the conditional expected difference given class $i$. A cutoff $t$ requires $x_i\ge t$ on $A$ and $x_i\le t$ elsewhere. Replace the latter by $x_i<t$ to require a unique Ω winner. Enumerating the possible class weights as cutoffs is exact since the least selected weight is one of them.

For a proposed margin $v$ and class count $k$, let $S_i(k,t)$ be the attainable masses obeying the cutoff. Discard empty sets. For an exact cost $e$, use

$$
D_i(e)=\min_k\left[
D_{i-1}(e-|k-2|)+\min_{x\in S_i(k,t)} (c_i-v)x\right].
$$

Initialize only $D_0(0)=0$ as finite. The inner minimum uses the smallest attainable mass for a nonnegative coefficient and the largest otherwise. Take the minimum over costs up to the budget, cutoffs and all pairs. Start at $v=1$. If the result is negative, replace $v$ by the returned witness ratio $\sum c_ix_i/\sum x_i$. Each such step strictly decreases the ratio through a finite set. At zero, all feasible gaps are at least $v$. The dynamic program relaxes Kraft, then requires the minimizing witness to fit, so the certified value is exact whenever it returns.

Of the 286,650 pairs, 603 distinct sorted lists of (selected status, class type, conditional payoff) suffice. These lists preserve the feasible mass and edit choices as well as the objective. The verifier maps the minimizing list back to actual records, builds the code, and checks all optimality and payoff claims. The independent test enumerates count profiles directly at the last safe budgets. It checks that no primitive can enter the winning four, then enumerates omitted macro weights and compares table payoffs against all 210 primitive optima.

For the per-class experiments without a global edit limit the [OMEGA-04 region solver](../TGR-OMEGA-04/THEORY.md#6-finite-verification-beyond-the-closed-form) supplies lower bounds for fixed, coupled and frozen evaluations. All attainable mass levels for the left and hub classes are included in the ring constraints. Common lower counts make the lower mass vector proportional to the original source, as the fixed and frozen paths require. Every nominal minimum and shifted sample has a matching realizable witness. A failure to close a bound aborts the computation.

## 5. Literal deletions in the original scratch grammar

Here only macro implementations can be removed while keeping every class. In units of $2^{-10}$ each primitive has weight 32 and each macro starts at 64. Removing at most 63 programs leaves at least four macros strictly above 32. Otherwise at least two macros each lost 32 programs. Thus Ω still chooses four macros.

Write $S$ for the total remaining macro count. The four heaviest sum to at least $\lceil4S/5\rceil$, attained by balancing the five counts. Each selected start succeeds with conditional probability $9/16$. A primitive optimum's best unnormalized score is 96. Indeed four left primitives attain 96 and no macro weight has increased, so the original homogeneous upper bound still holds. The sharp coupled margin over all removals up to 63 is

$$
\min_{257\le S\le320,\ S\in\mathbb Z}
\frac{(9/16)\lceil4S/5\rceil-96}{320+S}
=\frac{159}{4616}.
$$

The minimizing counts are $52,52,51,51,51$. At 64 deletions, counts $64,64,64,32,32$ admit a tied Ω selection of one primitive and the first three macros. Its coupled gap against four left primitives is $-5/144$. Conversely one length-5 insertion for $L_0$ doubles its weight and gives a coupled gap $-11/168$ for that selection. All other bit strings remain unchanged. These failures use adversarial tie resolution.

## 6. Which redundancies are harmless?

Splitting a word into a complete subtree of equivalent implementations preserves its raw class mass because the relative leaf masses sum to one. Merging the complete subtree reverses this operation. Uniform multiplication of all class masses by a common factor also preserves the normalized law and all rankings.

For equal reference lengths within each class, consider the control $\widetilde x_i=n_i x_i/k_i$. Each of the $k_i$ terms has the same reference weight, so the mean lies in the pure length-change interval, independently of $k_i$. Thus $2^{-b}m_i\le\widetilde x_i\le2^a m_i$ and only $2^{a+b}$ remains in the distortion. The primary cases attain both bounds simultaneously on the adverse classes. This control changes the scoring rule and, in the coupled comparison, the deployment prior. It is generally not a prefix probability. Unequal reference lengths or selectively adding unusually short programs can change the mean.
