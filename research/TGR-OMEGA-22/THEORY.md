# Exact global optimality of the pooled Distillfall curriculum

## 1. Formulation and relaxation hierarchy

Take the four-wave feasible set, reference list $B=\{0\text{L},0\text{Z},1\text{L},1\text{Z}\}$, and ledger-wide pooled class count intervals $[l_c,h_c]$ from [Ω-21](../TGR-OMEGA-21/THEORY.md). A candidate deterministic schedule assigns every task item $i$ to one wave in $\{1,2,3,4\}$, giving cumulative exposure duration $a_i\in\{1,2,3,4\}$, subject to:

- fixed replay assignments (204,800 replay tokens per wave),
- exact task-token equality per wave ($C=307{,}200$, hence $w_1+w_2=2C=614{,}400$),
- all 15 skill floors rounded up to each skill's item-cost greatest common divisor,
- full rotation (every supported item appears once), and
- prompt cost at most $10{,}533{,}267$ (cheapest reference).

We drop the prompt cap to form a pure upper-bound relaxation; the feasible witness already stays 322,227 tokens below the cap. Equal roots are grouped into canonical types with integer cumulative counters $x_t\in\{0,\ldots,n\}$ satisfying $0\le x_0\le x_1\le x_2\le n$.

In the deterministic model (`tgr22_lp.py`), each isolated class $k$ and reference $a\in\{0,1,2,3\}$ uses integer order-statistic thresholds $y_{a,k,t}\in\{0,1\}$ (monotone in $t$) with hinge penalties $z\ge x_{4-h}-n y_t$ (or $n-x_{4-h}$ when $t$ is fixed). Mixed roots with co-occurring classes use dual penalty variables $z$, upper-cap prices, and forced-component padding variables. Strengthening (`strengthen`) adds exact layer variables $e_{a,t}$ for multi-item roots in `agonist_budget` and `hs2_pairwise_swap`. The strengthened formulation has **20,846 integer variables** and **22,453 linear inequalities** (`n_base_cons = 17,497`).

Because the adversary minimizes over references $b\in B$ and completions $J$ in the pooled count box, maximizing the deterministic guaranteed margin $G$ reduces to maximizing $v$ subject to four linear score rows $v - \mathrm{sc}_a(x) \le \text{offset}_a$ with offsets $(-20{,}905, -20{,}904, -20{,}907, -20{,}905)$ and three wave-capacity equalities $w_t(x)=C$ for $t\in\{1,2,3\}$.

### Separate lottery bound

A randomized schedule drawn before evaluation (with no label access) replaces integer thresholds with continuous nonnegative dual variables `plus`/`minus` in `model(data, "lottery")`. Its expected minimax score is bounded above by a single weak-duality certificate (`lottery.json.gz`):

$$
\mathrm{OPT}_{\text{lottery}}\le \frac{1{,}839{,}205{,}184{,}314{,}017}{500{,}000{,}000{,}000} \approx 3{,}678.4104.
$$

Because an expectation need not be an integer, deterministic integer rounding ($v<3{,}664\implies v\le 3{,}663$) does **not** apply to $\mathrm{OPT}_{\text{lottery}}$. That bound remains strictly separate.

## 2. Exact 13-skill Lagrangian decomposition

Removing the 10 global coupling rows (indices `17,487..17,496`: 6 wave-capacity inequalities $\pm C$ and 4 score rows) partitions every remaining variable and every remaining constraint into **13 skill-independent integer programs** (zero cross-skill groups, zero cross-skill classes, zero shared local rows).

For any nonnegative rational multipliers $\mu=M/d_M$ with $\sum_{a=0}^3 M_a=d_M$ and $\lambda=L/d_L$ with $L_t\ge 0$, weak Lagrangian duality bounds every feasible deterministic schedule $(x,v)$ by

$$
d_M d_L\, v \;\le\; d_M \sum_{t=1}^3 L_t C + d_L \sum_{a=0}^3 M_a\,\text{offset}_a + \sum_{s=1}^{13}\phi_s(M,L;B),
$$

where $\phi_s$ maximizes the exact integer numerator

$$
\mathrm{obj}_s(x_s)=\sum_{a=0}^3 d_L M_a\,\mathrm{sc}_{s,a}(x_s) - \sum_{t=1}^3 d_M L_t\, w_{s,t}(x_s)
$$

over skill $s$'s integer variables, local constraints, and any box restriction $B$.

A 12-leaf binary partition over 7 binary threshold variables (two in `lmcb_rule_switching`, two in `uncertainty_bench`, one in `tool_error_recovery`, two in `terminal_bash`) splits the global feasible set into 12 disjoint exhaustive boxes:

- **10 pure-Lagrangian boxes** (`00`, `010`, `01110`, `10`, `1100`, `1101`, `11100`, `111010`, `111011`, `1111`): certified strictly below `3,664` directly from the sum of verified per-skill integer upper bounds. Five of them share the exact rational price vector below.
- **2 knapsack boxes** (`0110`, `01111`): evaluated at the exact rational multipliers

$$
M^*=(60,21,104,59),\quad d_M=244,\qquad
L^*=(464,61,0),\quad d_L=24{,}583,
$$

which satisfy $\lambda^*=(\tfrac{1}{61}+\tfrac{1}{403},\;\tfrac{1}{403},\;0)$ and common denominator $D=d_M d_L=5{,}998{,}252$.

## 3. Exact $w_{12}$-interval knapsack gap theorem

At $(M^*,L^*)$ note that $\lambda_1^* w_1 + \lambda_2^* w_2 = \tfrac{1}{61} w_1 + \tfrac{1}{403} w_{12}$, where $w_{12}=w_1+w_2$. Define the no-$w_2$ numerator

$$
\mathrm{obj}^{\mathrm{nw}}_s(x_s) = \sum_{a=0}^3 d_L M_a^*\,\mathrm{sc}_{s,a}(x_s) - 403\,d_M\, w_{s,1}(x_s).
$$

On every skill block we have the exact integer identity

$$
\mathrm{obj}_s(x_s) = \mathrm{obj}^{\mathrm{nw}}_s(x_s) - \alpha\, w_{s,12}(x_s), \qquad \alpha = 244\cdot 61 = 14{,}884.
$$

Suppose a box $B$ has verified per-skill upper bounds $\hat\phi_s$ yielding total numerator $T_B$ with slack $S_B = T_B - 3{,}664\,D \ge 0$. Any feasible deterministic schedule in $B$ with $v\ge 3{,}664$ must satisfy both:

1. $\sum_{s=1}^{13} w_{s,12} = 2C = 614{,}400$, and
2. $\sum_{s=1}^{13} g_s(w_{s,12}) \le S_B$, where $g_s(w) = \hat\phi_s - \max\{\mathrm{obj}_s(x_s) : x_s\in B,\, w_{s,12}(x_s)=w\}$.

Partition each skill's trivial column-box range $[w_{s,\min}, w_{s,\max}]$ into contiguous integer intervals $[a,b]$ with zero gaps and zero overlaps. Each interval certifies one of four sound lower bounds on $g_s(w)$ for all $w\in[a,b]$:

- **`inf`**: no feasible integer point exists in $[a,b]$; no transitions enter the DP.
- **`full`**: $\mathrm{obj}_s\le U$ on $[a,b]$, giving $g_s(w)\ge \hat\phi_s - U$.
- **`nw`**: $\mathrm{obj}^{\mathrm{nw}}_s\le U$ on $[a,b]$, giving $g_s(w)\ge \hat\phi_s - U + \alpha w$ (linear slope $+\alpha$ per token of $w_{12}$, stopping once $g_s(w)>S_B$).
- **`w1mix`**: splits at an integer threshold $t$ on $w_{s,1}$: on $w_{s,1}\le t$, $\mathrm{obj}^{\mathrm{nw}}_s\le U$ (yielding the same $+\alpha$ slope bound); on $w_{s,1}\ge t+1$, $\mathrm{obj}_s$ leaves gap $>S_B$ (or is infeasible), contributing zero states $\le S_B$.

Running an exact integer min-gap DP over the 13 skills keeping only states with cumulative gap $\le S_B$: if $614{,}400$ is absent from the final state map, no integer schedule in $B$ achieves $v\ge 3{,}664$. Since $v$ is an integer, $v\le 3{,}663$.

For `0110`, $T_{0110}=21{,}978{,}162{,}140$ ($3{,}664.094496$), $S_{0110}=566{,}812$, closed over 56 certified intervals. For `01111`, $T_{01111}=21{,}980{,}126{,}828$ ($3{,}664.422040$), $S_{01111}=2{,}531{,}500$, closed over 91 certified intervals.

## 4. Zero-trust pure-integer proof kernel

Every certificate in `proof_3663.json.gz` is checked by `tgr22_opt.verify()` using Python arbitrary-precision integers and the standard library only (no HiGHS, no floating point). Each leaf and transformation is elementary:

1. **Integer weak LP duality (`dual_upper_gen`).** For nonnegative integers $w_i$ and positive integer scale $\sigma$, $\sigma\, c^\top x \le \sum_i w_i b_i + \sum_j r_j u_j(r_j)$, where $r = \sigma c - \sum_i w_i A_i$ and $u_j(r)$ picks the upper bound if $r>0$ or lower bound if $r<0$.
2. **Integer Farkas infeasibility (`INF`).** If nonnegative $w_i$ satisfy $\sum_i w_i b_i + \sum_j r_j u_j(r_j) < 0$ with $r = -\sum_i w_i A_i$, then no point in the variable box satisfies $Ax\le b$.
3. **Mixed-integer rounding (`tgr22_cut.mir`).** Exact congruence cuts derived from integer combinations of existing inequalities and variable-bound slacks with positive integer divisor $D>1$.
4. **Variable branching and recursive sub-proofs (`sub`).** Dichotomy $x_i\le t$ vs $x_i\ge t+1$ for integer $t$ with $\text{lo}_i\le t<\text{hi}_i$. A `sub` node scopes child MIR cuts strictly to its child variable box.
5. **Exact linear dichotomies (`W12`, `SC`, `w1split`) and verified lemmas (`lemmas`).** Because $w_{12}$, $w_{s,1}$, and $\mathrm{sc}_{s,a}$ are integer linear forms, splitting $\ell(x)\le t$ vs $\ell(x)\ge t+1$ is exact on all integer points. A `lemmas` node first certifies $\mathrm{sc}_{s,a}(x)\le k$ and only then appends that valid inequality for the remaining sub-proofs.

In particular, `agonist_budget` at $(M^*,L^*)$ closes with **zero cuts and zero variable branching** via its zero-gap LP $w_{12}$-staircase:

- $\mathrm{sc}_a\ge -30\implies w_{12}\ge 50{,}364$ ($a=0,1,2$) and $\mathrm{sc}_3\ge -30\implies w_{12}\ge 50{,}373$,
- $\mathrm{sc}_a\ge -29\implies w_{12}\ge 50{,}994$ ($a=0,1,2$) and $\mathrm{sc}_3\ge -29\implies w_{12}\ge 51{,}003$.

Together with $w_1,w_2\ge 25{,}000$, this proves $\phi_{\text{agonist}}\le -30 - \tfrac{25{,}000}{61} - \tfrac{50{,}373}{403} = -\tfrac{3{,}387{,}999{,}292}{5{,}998{,}252}$ and supplies exact `nw`/infeasibility covers across all five $w_{12}$ intervals of `agonist_budget`.

Combining the feasible deterministic schedule (`+3,663`, verified directly against all four references and cross-checked with the Ω-20 count DP) with the certified upper bound (`<= 3,663`) proves:

$$
\mathrm{OPT}_{\text{deterministic}} = 3{,}663.
$$
