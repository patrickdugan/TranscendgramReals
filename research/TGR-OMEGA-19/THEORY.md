# Sharp margins for private curriculum draws

## 1. One common completion

Fix a calibration sample, public task metadata, a nonempty finite menu $A$ of feasible four-wave curricula, and the ζ and linear references $Z,L$. Each draw selects a **whole schedule**. For an item $i$, $d_{ai}$ counts the cumulative checkpoints at which schedule $a$ has already exposed it. Each non-replay item belongs to one class $c(i)$ and one root $r(i)$. The Ω-18 uncertainty set $C$ consists of all binary item flags satisfying

$$
l_c \le \sum_r {\bf1}\{\exists i\in I_r: c(i)=c,\ z_i=1\}\le h_c .
$$

Here $I_r$ lists items on root $r$. We assume feasible counts. Exposure is $E_a(z)=\sum_r\max_{i\in I_r}d_{ai}z_i$. Put $M_a(z,b)=E_a(z)-E_b(z)$ for $b\in\{Z,L\}$. Every profile, including both references, faces the **same** $z$. The selector announces a distribution $p$. Nature can condition on $p$ but must fix $z$ without conditioning on the realized schedule. For a given $z$ it is always optimal to compare with the higher scoring reference. Thus the guaranteed expected margin is

$$
g(p)=\min_{z\in C}\left[\sum_a p_a E_a(z)-\max_b E_b(z)\right]
=\min_{z,b}\sum_a p_a M_a(z,b).
$$

Expectations are over the draw alone. This does not guarantee a particular realized schedule's margin. Drawing weights and then optimizing their mean through a nonlinear planner would be a different experiment.

**Sharp certificate.** Write $V=\max_{p\in\Delta(A)}g(p)$. The exact dual is

$$
V=\min_{q\in\Delta(C\times\{Z,L\})}\max_{a\in A}\sum_{z,b}q_{zb}M_a(z,b).
$$

Indeed the primal maximizes a free scalar $t$ subject to $p$ in the simplex and $\sum_a p_aM_a(z,b)\ge t$ for every column. Its column multipliers must sum to one, and maximizing the resulting weighted payoff over $p$ picks the best pure row. Finite LP duality gives equality. Direct verification needs only a lower bound from minimizing at $p$ and an equal upper bound from maximizing at $q$. A negative dual cap rules out every lottery. Equivalently, a nonnegative guarantee exists iff every distribution of attacks admits some pure schedule with nonnegative average payoff. A dual with support at most $|A|$ suffices by taking a basic optimal solution (one normalization, at most $|A|$ active row inequalities, one free cap variable).

We solve a restricted game over a growing set of columns with rational simplex, initially taking an attack on a best pure row. At each optimum we separate both comparators exactly. An attack below the master value gives a new column since all old constraints hold. Otherwise the master dual and separated primal coincide. Termination follows from finiteness. Positive scaling by $4$ times the number of evaluation roots keeps payoffs in $[-1,1]$ during the solve.

## 2. Timing, sharp comparisons and strict examples

Write $G_{ab}=\min_z M_a(z,b)$. There is a useful ordering

$$
\underbrace{\max_a\min_b G_{ab}}_{D}
\le \underbrace{\max_p\min_b\sum_a p_aG_{ab}}_{S}
\le V\le \min_z\left[\max_a E_a(z)-\max_b E_b(z)\right].
$$

If nature sees the draw before setting labels, the lottery's guarantee becomes $\sum_a p_a\min_b G_{ab}$ and its optimum is $D$. Revealing the draw after irrevocably fixing $z$ has no such effect. The intermediate game $S$ lets nature choose one reference first and then use different labels per row. The first inequality follows from pure rows, the second from summing separate minima, the last by bounding an average by its largest term. For fixed $p,b$, the separate minima equal the shared minimum iff a common minimizer exists on the positive support, by nonnegativity of each deviation from its minimum. Equality of the optimized values can also be certified by feasible shared columns capping all rows at $S$.

**Two references alone.** Let $a=\max_z(E_Z-E_L)$ and $b=\max_z(E_L-E_Z)$. With probability $x$ on $Z$, the sharp margin is $\min\{-(1-x)a,-xb\}$. For positive $a,b$ the unique optimum is $x=a/(a+b)$ with value $-ab/(a+b)$. Otherwise one reference weakly dominates and obtains zero. If both rows are available this gives a lower bound on $V$. Two single-item roots with duration vectors $(2,1)$ and $(1,2)$ and free labels attain $D=-1$ and $S=V=-1/2$. Thus the first inequality can be strict.

**Sharing can matter even for a fixed reference.** Take a single root, two items, free labels, both references $(2,2)$, and menu $(3,1),(1,3)$. Each schedule loses one on its bad singleton, giving $D=S=-1$. Their equal mixture ties both singletons, gains one when both items are positive and ties the empty set. Hence $V=0$. Replacing the expected maximum by the maximum of expected durations would miss the gain on the double positive. Conversely, forcing at least one positive on two singleton roots, with both references $(1,1)$ and an available $(2,2)$, gives $V=1$ when these are the only rows. Zero is not a universal upper bound.

## 3. Exact separation and a criterion for zero

Call a root active if any of its item durations varies across the union of schedules and references. An inactive root contributes zero to all margins for all labels. If class $c$ occupies $N_c$ roots, of which $n_c$ are active, project its bounds to

$$
[\max(0,l_c-(N_c-n_c)),\ \min(n_c,h_c)].
$$

This projection is exact simultaneously for all classes. Necessity follows from the number of removed roots. Conversely extend any admissible active assignment to each lower count by marking one item of that class on each of sufficiently many inactive roots. Different classes can do so independently even on a common root since items have only one class.

For a fixed comparison enumerate each subset of positives on a root. Track its mask of hit classes with binding projected limits, and its vector $v$ of maximum positive durations over schedules and references, defaulting to zero. Keeping one witness for each identical state is exact because adding a positive takes a bitwise union and componentwise maximum. Minimize $\sum_a p_a v_a-v_b$ within each mask. Combine roots by a minimum-cost dynamic program whose state counts hits by class. Add each mask as a binary vector, dropping states above upper limits. Every admissible assignment traces such a path and every retained path has a witnessing assignment. Taking the least final cost within bounds proves exactness. Independent components add. With one binding class select a feasible number of the cheapest hit-minus-miss differences. With no binding classes minimize independently on each root. Full witnesses are rescored on every evaluation root.

**Zero criterion.** Suppose every projected interval is $[0,n_c]$. Then $V\le0$ by marking no active items. A lottery attains zero iff

$$
\forall i\ \text{on active roots},\qquad
\sum_a p_a d_{ai}\ \ge\ t_i:=\max(d_{Zi},d_{Li}).
$$

For necessity, activate just item $i$ and extend on inactive roots. For sufficiency, on each nonempty positive subset $J$ of a root,

$$
\sum_a p_a\max_{i\in J}d_{ai}
\ge \max_{i\in J}\sum_a p_a d_{ai}
\ge \max_{i\in J}t_i .
$$

Summing dominates even a per-root choice of comparator. Thus a small linear feasibility test decides the sign under this hypothesis. For general count constraints sufficiency remains, while singleton attacks may be infeasible.

When $t_i=\max_{a\in A}d_{ai}$, attaining it in expectation requires support entirely on maximizing rows. Two such items with disjoint maximizing sets suffice to refute zero. More quantitatively, if the smallest losses outside the maximizing sets are $\delta_1,\delta_2>0$, mix the singleton attacks with masses proportional to $1/\delta_j$. Every row loses at least $1/(1/\delta_1+1/\delta_2)$ on average. This bound is attained by the crossed two-root example. The full Distillfall certificates strengthen the sign test considerably.

## 4. Matching two-column bounds on Distillfall

Each cell below lists the two margins against the **same two fixed attacks** for both support rows, in ζ-attack then linear-attack order. Attacks may differ across menus. The exact bitsets in the [receipt](receipt.json) extend the active labels to all required class counts. In each column the designated reference is best. The last column is the dual probability of the ζ attack.

| Fold | Menu | First row | Second row | First row probability | ζ attack probability |
|---|---|---|---|---:|---:|
| 0 | All | ZLZL (−17, −5) | ZZZZ (0, −24) | 2/3 | 19/36 |
| 1 | All | LLLL (−20, 0) | LLLZ (−9, −12) | 3/23 | 12/23 |
| 0 | Alternatives | ZLZL (−17, −5) | ZLZZ (−5, −19) | 7/13 | 7/13 |
| 1 | Alternatives | LLLZ (−9, −12) | LZLL (−19, −4) | 5/6 | 4/9 |
| 0 | Band required | LBLZ (−11, −18) | ZBZL (−20, −10) | 10/17 | 8/17 |
| 1 | Band required | ZBLL (−20, −12) | ZBLZ (−9, −22) | 13/21 | 10/21 |

For example, fold 0 on the full menu has two lines $-17x$ and $-24+19x$ intersecting at $x=2/3$. Their common value is $-34/3$. Weighting the attacks by $19/36,17/36$ caps both rows at this value. The [certificate tests](../../experiments/test_tgr19.py) verify strict slack for **every** other row and opposite nonzero slopes on the two tight rows in all six games. Hence every optimum must use only those two rows, and the intersection fixes its unique probabilities. Exact separation verifies the lower bound against all other completions. In all six cases $S=V$ despite the strict general counterexample above.

## 5. Evaluation after locking the lotteries

For each root keep all recorded positives, hold recorded negatives fixed, and allow any subset of its unjoined items to be positive. For each fixed comparator compute the minimum and maximum of the same expected difference over these subsets. Roots can be completed independently in this evaluation model, so summing either endpoint is sharp, including across the disjoint evaluation folds. The maximizing subset may require multiple unknown positives. Endpoints reported against distinct references can have different witnesses. These paired ranges concern missing joins after selection. They are separate from the pre-selection calibration game and from sampling uncertainty about neural transfer.
