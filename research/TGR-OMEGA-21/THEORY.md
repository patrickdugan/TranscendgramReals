# A single schedule under ledger-wide class uncertainty

## 1. What is fixed

Take the four-wave feasible set from [Ω-20](../TGR-OMEGA-20/THEORY.md#1-the-feasible-set-and-the-game). The selector must output the same complete item lists without access to evaluation folds, joins or calibrated scores. Let $a_i\in\{1,2,3,4\}$ be the number of cumulative checkpoints at which task item $i$ has appeared. For a reference schedule write $b_i$ analogously. Each task item belongs to one root and one class. For a positive item subset $J_r$ on root $r$ put

$$
D_b(J)=\sum_r\left(\max_{i\in J_r}a_i-\max_{i\in J_r}b_i\right)
$$

with empty maxima zero. Replay consumes tokens but earns no task credit. One completion applies to the candidate and every comparator. The reference set $B$ contains four whole schedules, the two fitted ζ schedules and the two fitted linear schedules. We score each on **all** roots.

If $C$ is any nonempty set of completions, the sharp margin of this plan against the best reference is

$$
G(C)=\min_{J\in C}\min_{b\in B} D_b(J)=\min_{b\in B}\min_{J\in C}D_b(J).
$$

The minima commute. It is sufficient to exhibit a worst completion for a minimizing comparator, since the other references cannot raise the minimum. Choosing a different comparator root by root would define a stronger adversary.

The counts $n_c(J)$ measure how many roots have at least one positive item in class $c$. We use three interpretations of the inherited simultaneous calibration intervals.

* **Separate.** Treat the class and split side as the count key. Both calibrated vectors must hold. Roots are disjoint across sides, so for fixed $b$ the two minimum margins add.
* **Pooled.** Forget the side of each root and add its class's two lower and two upper bounds, using zero on a side with no support. This relaxes the separate model. It admits moving positives between sides even though the schedule is unchanged.
* **One side unrestricted.** Retain the intervals on only one side and allow any flags on the other. Take the worse choice of which side remains calibrated. For fixed $b$ each free root contributes $\min(0,\min_{i\in I_r}(a_i-b_i))$. This follows from the singleton argument below.

The intervals and reference schedules remain fixed in these sensitivity analyses. The pooled and one-side models need not contain each other. All models contain the observed flags on this ledger. Original design coverage for both count vectors implies coverage for their sums. Pooling does not produce a new independent calibration sample.

## 2. Exact loss as count bounds weaken

For a count box $[l,h]$, define integer distance

$$
\rho(J)=\sum_c \big[(l_c-n_c(J))_++(n_c(J)-h_c)_+\big].
$$

One unit means one class-root count outside its interval. It need not be one item edit or one distinct root. For a nonnegative integer $t$, let $G_b(t)=\min_{\rho(J)\le t}D_b(J)$.

**Root lemma.** Among nonempty choices on a root, the minimum contribution is $\delta_r=\min_{i\in I_r}(a_i-b_i)$. For any nonempty set choose an item attaining the reference maximum. The candidate maximum is at least its duration. Conversely, the minimizing singleton realizes the bound. Allowing the empty set yields $\min(0,\delta_r)$.

**Isolated classes.** Call a class isolated when every root containing it has that class only. Multiple items of the same class on one root are allowed. Sort its $\delta_r$ increasingly as $x_1,\ldots,x_m$. With exactly $k$ positive roots the optimum is $F(k)=\sum_{i=1}^k x_i$ by the root lemma. Its discrete slopes are nondecreasing. If $j$ entries are strictly negative, choose $k_0=\min(h,\max(l,j))$. The calibrated optimum is $F(k_0)$.

Allowing one extra unit of count distance buys the following successive reductions, retaining strictly positive entries only.

* If $j>h$, add roots in order, giving $-x_{h+1},\ldots,-x_j$.
* If $j<l$, remove expensive hits in order, giving $x_l,x_{l-1},\ldots,x_{j+1}$.
* Otherwise no improvement is possible.

These lists are nonincreasing. Items with zero marginal value cannot hide a later positive saving.

**Shared classes.** Put all remaining classes and all their roots in a second group. This includes single-class roots of classes that also occur on a shared root. Enumerate each root's subsets and try to meet its unconstrained minimum simultaneously with the class counts, preferring more classes with positive lower bounds on ties. If the combined assignment satisfies the box, this group already attains its unconstrained lower bound at zero distance. No budget can improve it. The implementation checks the counts and stops if the witness fails. A feasible witness is sufficient. This greedy tie choice need not find one on arbitrary inputs. The [Ω-20 count dynamic program](../../experiments/tgr20_bounds.py) provides a separate exact check at radius zero.

**Sharp formula.** Under this verified shared-class condition, sort all isolated savings together as $s_1\ge\ldots\ge s_N>0$, preserving within-class order on ties. Then

$$
\boxed{G_b(t)=G_b(0)-\sum_{j=1}^{\min(t,N)}s_j,\qquad
G(t)=\min_{b\in B}G_b(t).}
$$

Any allocation can buy at most the sum of the largest $t$ savings. Those savings form a feasible prefix in each class, so changing the corresponding singleton flags realizes equality. The receipt includes marginal multiplicities, initial witnesses, the last positive and first nonpositive witnesses for each comparator, and unrestricted endpoints. For a union of uncertainty models take the lower envelope over models as well.

For example, the pooled linear schedule fitted for direction 1 gives

$$
G_{1L}(t)=2707-2\min(t,1149)-\min((t-1149)_+,1056).
$$

The first loss of strict positivity over all four pooled comparisons occurs at $t=1558$. At $t=1557$ the minimum is one. The one-side stress test first loses strict positivity at $t=503$ with the other side already unconstrained. No radius here is a probability or a statistical confidence level.

## 3. What is optimal

In the implemented family an integer priority bonus $q\ge0$ advances one skill selected by a rule using only the neutral schedule. Unseen items sort by decreasing neutral duration plus the bonus, then cost and a stable tie key. Other choices are fixed. At $q\ge4$ all items of that skill outrank all other unseen items since durations lie between one and four. Within-skill orders are unchanged. Induction on the deterministic waves shows that checking $0,1,2,3,4$ exhausts this one-parameter family. The last three give identical schedules on the ledger. Thus the achieved pooled margin is optimal in this deterministic family.

For unrestricted feasible schedules, including lotteries drawn before evaluation with no label access, a **separate upper bound** follows from a single feasible adversarial completion. Let $P$ count positive roots in that completion and $U=4P-E_b(J)$ be its ideal margin. If at most $K$ of those roots can be reached in wave one, then every schedule has margin at most

$$
U-(P-K).
$$

Each missed root loses at least one checkpoint. The same cap holds for an expectation. We compute $K$ as an upper bound on first-wave coverage by relaxing the packing problem. Within each skill $s$, sort the cheapest positive item cost of each positive root increasingly. The attack verifies every positive root belongs to one skill. Write $C_s(k)$ for the first $k$ costs, summed, and $f_s$ for the floor. Reaching $k_s$ roots must consume at least $\max(f_s,C_s(k_s))$ tokens in that skill. Start with all floors charged. The incremental costs of this maximum are nondecreasing within each skill. Taking the cheapest increments that fit the task budget solves this relaxation exactly by the prefix argument. It allows arbitrary filler and ignores later waves, so it cannot understate what a feasible assignment can reach.

The attack first marks the required earliest isolated roots, breaking ties toward expensive items, and adds as many first-wave roots as permitted without increasing ideal slack. Shared roots use the checked zero-slack construction from Ω-20. Each assignment is rescored and checked against every count bound. For the pooled game, a ζ attack has $P=7630$, $K=6264$ and $U=5449$, hence an upper bound of $4083$. This leaves the unrestricted optimum in $[2707,4083]$. The fixed-plan results and count-distance curves are exact. The upper relaxation does not establish a global maximizing schedule.

## 4. Evaluation scope

After freezing the lists, the [paired replay](../TGR-OMEGA-20/THEORY.md#5-charging-the-rest-of-the-support) keeps recorded labels fixed and varies unjoined flags jointly. It uses all roots once per comparison. Its intervals have a different interpretation from calibrated minimax bounds. All schedules eventually expose all supported items, so the comparison measures the timing of credit only.
