# Direct scheduling under shared calibrated uncertainty

## 1. The feasible set and the game

Use the [Ω-19 game](../TGR-OMEGA-19/THEORY.md) on one fixed evaluation fold. Replace its finite menu by **all** feasible item assignments. Let $x_{it}$ be a binary inclusion for item $i$ in wave $t=1,\ldots,4$. For every wave, charged task costs sum to 307,200 and replay costs to 204,800. Each of the 15 skill totals meets its inherited floor. For each item,

$$
x_{i1}+x_{i2}\le1,\qquad x_{i3}+x_{i4}\le1,\qquad \sum_t x_{it}\ge1 .
$$

The first exposure duration is $d_i(x)=5-\min\{t:x_{it}=1\}$. It counts cumulative checkpoints at which the item has appeared. The feasible set $\mathcal X$ does not require any priority ranking. The constructed solutions additionally keep the replay assignments fixed and use no more prompt tokens than either reference.

Each task item belongs to one root $r$ and one class $c$. A label vector $z$ gives a set $J_r$ of positive items on each evaluation root. The nonempty uncertainty set $C$ consists of all binary vectors satisfying

$$
l_c\le\sum_r {\bf1}\{J_r\text{ contains class }c\}\le h_c .
$$

The bounds are the calibrated integer counts from the opposite fold. A root may hit several classes. Its exposure counts just once at each checkpoint. Write $E_x(z)=\sum_r\max_{i\in J_r} d_i(x)$, with empty maxima zero. For $b$ in the reference set $\{Z,L\}$ use the same definition with ζ or linear durations. With one schedule drawn privately from $p$ after nature commits to the common flags, the objective is

$$
V=\max_{p\in\Delta(\mathcal X)}\min_{z\in C,b}
\left[\mathbb E_p E_x(z)-E_b(z)\right].
$$

Minimizing over the two references compares against whichever is better on that same completion. Credit on the evaluation fold is masked during construction. Knowing the identity of the roots being scored is a material assumption.

## 2. A sharp ceiling and the exact loss from capacity

Let $E_*(z)=4\sum_r{\bf1}\{J_r\ne\varnothing\}$, the exposure if every credited root were reached at the first checkpoint. Define $s_b(z)=E_*(z)-E_b(z)$ and $U_b=\min_{z\in C}s_b(z)$. Put $U=\min_b U_b$. This ideal exposure may be infeasible.

**Theorem.** Every randomized schedule satisfies $V\le U$. More precisely, let $D_x(z)=E_*(z)-E_x(z)$. Then

$$
U-V=\min_p\max_{z,b}\left[\mathbb E_p D_x(z)-(s_b(z)-U)\right]\ge0 .
$$

This follows by substitution and by taking any column attaining $U$, where $D_x\ge0$. A target margin $m$ is attainable iff there exists a feasible lottery with $\mathbb E_p D_x(z)\le s_b(z)-m$ on every column. In particular, attaining $U$ forces **every** positive-probability schedule to hit every positive root at checkpoint one on **every** minimizing column. These tight columns alone need not suffice. The remaining columns permit a bounded delay given by their excess slack. This characterizes the exact shortfall for arbitrary finite instances and includes $m=0$.

A feasible deterministic assignment attaining $U_b$ for both references therefore solves the entire randomized problem. It also solves the deterministic problem and the version in which the adversary observes the realized schedule before fixing labels. Any extra constraints retaining this assignment inherit the same value.

## 3. Turning the ceiling into deadlines

Call a class isolated if every root carrying it has only that class, possibly with several items. All other classes form the shared part, including their single-class roots. These two parts have disjoint roots and disjoint count constraints. For an isolated class and a fixed reference define

$$
g_i=4-d_{bi},\qquad g_r=\min_{i\in I_r}g_i,\qquad
q_c=\begin{cases}g_{(l_c)}& l_c>0,\\0&l_c=0,\end{cases}
$$

where the order statistic is increasing across its roots. Its exact contribution to $U_b$ is $\sum_{j=1}^{l_c}g_{(j)}$. Indeed, a hit costs at least $g_r$, and marking one earliest reference item in each of the cheapest $l_c$ roots attains the sum. No additional hits are required.

Require the following duration on **each** item in this class,

$$
d_i(x)\ \ge\ \min\{4,d_{bi}+q_c\}.
$$

On a positive root take a positive item $i$ maximizing the reference duration. Candidate exposure is at least its duration, so the gain on that root is at least $\min(g_i,q_c)\ge\min(g_r,q_c)$. Summing over any admissible set of hits pays at least the cheapest $l_c$ **truncated** gaps. Their sum equals the original cheapest sum by the choice of $q_c$. The argument allows ties and multiple positives per root. It also explains why putting every item of a class with a positive lower count in wave one would be unnecessarily restrictive.

For the shared part use $q_c=0$. Itemwise dominance then gives nonnegative gain on every shared root. A zero ideal contribution is possible **iff** the class counts can be met using positives only on roots where each nonempty positive set includes a reference first-wave item. This follows because each root contributes a nonnegative gap and contributes zero exactly in that case or when empty. Here the witness marks every item on shared roots carrying some positive-lower-bound class and some wave-one reference item, leaving the other shared roots empty. All count bounds are rechecked on this assignment. This construction can fail elsewhere, in which case the code rejects the certificate and the closed-form claim does not apply.

Take the maximum of the two required durations item by item. Requiring $d_i\ge w_i$ is the linear deadline constraint $\sum_{t\le 5-w_i} x_{it}\ge1$ for $w_i>0$. Items outside the evaluation set have only the original rotation requirement. If the resulting packing succeeds, the comparison against each reference attains its individual universal ceiling, even if the two worst completions differ. The deadlines are sufficient. The general exact condition is in §2.

**When capacity matters.** Consider four unit jobs on four singleton roots, one slot per wave, free flags and reference durations $(4,3,2,1)$ and $(3,4,2,1)$. Here $U=0$. The first two jobs would both have to appear first to guarantee a tie. The best deterministic margin is $-1$. An equal lottery between references achieves $-1/2$, and equal weight on the two singleton attacks caps every schedule there because the first two durations sum to at most seven. Thus dropping the packing check would be unsound.

## 4. Verification independent of the ideal bound

The [constructor](../../experiments/tgr20_schedule.py) packs mandatory items, tops up skill floors and reserves capacity for the partner wave. Extra task items are chosen in priority order with an exact integer subset-sum tail. Repeats use increasing prompt cost per supervised token. Every result goes through a complete budget, floor, rotation, no-repeat and deadline audit. This packing procedure is incomplete on general instances. A failed attempt carries no impossibility certificate.

For a fixed candidate the [separate evaluator](../../experiments/tgr20_bounds.py) computes both true minima by count dynamic programming as in [Ω-19](../TGR-OMEGA-19/THEORY.md#3-exact-separation-and-a-criterion-for-zero). For each root retain all possible class-hit masks and duration maxima. A mask contributes the smallest attainable candidate minus reference duration at that root. Combine masks by adding hits and costs, dropping states over an upper bound. When an upper bound equals the total number of remaining eligible roots in that component before processing, store the count capped at its lower limit. Higher counts cannot affect any future feasibility decision in that dimension. Otherwise keep the exact count. Retain minimizing paths and extend them on inactive roots. Rescoring the full hit sets verifies feasibility and the objective. Independent exhaustive tests cover mixed classes, repeated classes, inactive roots and binding upper limits.

## 5. Charging the rest of the support

Let $R'$ be the other fold. For a fixed schedule and comparator, with no assumptions on flags there, the exact additional worst margin is

$$
B_b=\sum_{r\in R'}\min\{0,\min_{i\in I_r}(d_i-d_{bi})\}.
$$

For a nonempty set, take a positive item attaining the reference maximum to prove the lower bound. The empty set or a singleton attains it independently on each root. Holding the chosen policies and calibrated box fixed, the enlarged product uncertainty set therefore gives the sharp full-support margin $\min_b(G_b+B_b)$, where $G_b$ is the candidate's sharp evaluation-fold margin. This is a stress test of a fixed decision. It does not refit calibration or the references as the other labels change, and does not optimize the full-support objective.

After locking the plans, paired missing-join ranges fix recorded flags and allow arbitrary subsets of unknown items. At a root an upper endpoint needs at most one added item attaining the candidate maximum, since dropping other additions cannot increase the reference maximum. The reverse argument gives the lower endpoint. Summing is sharp for each fixed comparison. These are exposure intervals under a distinct post-selection uncertainty set.
