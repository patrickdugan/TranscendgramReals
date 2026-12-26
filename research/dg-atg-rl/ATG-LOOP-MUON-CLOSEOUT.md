# ATG-LOOP-MUON-01 through 05 · Research closeout

**Closed · Retain tuned five-step Newton–Schulz Muon (NS5) for training · No GPU escalation**

The series established how to optimize descent across depths and how to measure interference between visits to a shared weight. It did **not** establish a practically useful training advantage from preserving the correct cross-visit terms. This decision supersedes the interim recommendations in 02–04.

The strongest result for the challenger was real but small. In 05, aligned curvature reduced held-out loss by **0.00179%** on average relative to tuned NS5 at matched CPU cost. The predeclared minimum was **0.01%**. When the other adaptive methods received the same estimator work and tuning freedom, removing the cross terms or breaking their pairing produced essentially the same aggregate loss. NS5 keeps the incumbent position because the extra machinery failed both the attribution test and the practical threshold.

## How the controls changed the conclusion

The studies used different seeds, tasks or regimes. The comparisons below use methods evaluated **within the same study**.

| Study | What changed | Decisive observation |
|---|---|---|
| 01 · Depth consensus | Optimize the worst depth's linear gain | More simultaneous training improvements, worse held-out and worst-depth loss. |
| [02 · Local curvature](loop_muon02/RESULTS.md) | Score terminal Gauss–Newton predictions on the same states | Online curvature beat scalar Muon per second but lost to rates calibrated separately for each regime and checkpoint. |
| [03 · Independent training](loop_muon03/RESULTS.md) | Give each optimizer its own trajectory and freeze one constant pair everywhere | Online curvature won all 72 seed–regime cells. Its rates also fell sharply during training. |
| [04 · Time dependence](loop_muon04/RESULTS.md) | Freeze a decay schedule and give scalar Muon the same tuning budget | Scheduled NS5 recovered 95.42% of the improvement over the constant pair. |
| [05 · Cross-visit attribution](loop_muon05/RESULTS.md) | Match adaptive estimation work, rate freedom and CPU budget in new regimes | All five practical superiority tests failed. Alignment helped in one regime and hurt in two relative to both adaptive controls. |

### 01 · Simultaneous descent did not transfer to held-out loss

Across 24 paired synthetic seeds, uniform Muon improved both training losses on 87.11% of observations. Minimax ATG reached 96.22%, a gain of 9.11 percentage points. Its held-out loss rose from 1.35669 to 1.35927 and its worst-depth loss rose from 1.35908 to 1.36929. The tighter minimax SVD solver averaged a 0.045% relative duality gap and still lost, at 1.35975 and 1.36938 respectively. Both adaptive variants missed the throughput gate. Solver accuracy alone did not explain the negative result.

### 02 · A better local quadratic justified a training test

The online method propagated two tangent directions on 32 of 1,024 examples. Across 216 shared states, its mean predicted reduction per CPU wall second was **3.253**, versus 2.942 for exact-polar Muon and 3.035 for NS5. Even giving each scalar baseline its best full-batch step size for free left the sketch ahead.

The critical control was a pair of rates calibrated offline for each of nine regime–checkpoint combinations. It scored **3.551** per second and beat the sketch on all 24 seed aggregates. Even an exact full-batch two-band optimum offered only 0.131% more predicted reduction per step than that control. The sketch cost 8.41% more. This was a one-step comparison on a common Muon trajectory. Its fixed pair knew the regime and checkpoint.

### 03–04 · Training exposed the importance of decay

Both studies trained independent paths under the same 640-million-thread-cycle limit per trajectory. Each used 24 fresh paired seeds in rotation, positive-identity and mixed-sign regimes. Lower final held-out cross-entropy is better.

| Method | 03 · Constant-rate controls | 04 · Time-dependent controls |
|---|---:|---:|
| Online aligned sketch | **3.30757037** | **3.30847533** |
| Constant 2:1 pair | 3.30891047 | 3.31011327 |
| Frozen time-dependent pair | — | 3.30854501 |
| Tuned NS5 | 3.30912667 | 3.30855031 |
| Tuned exact polar | 3.30919624 | 3.30864062 |

In 03 the constant pair used 0.024190 and 0.012095 throughout. The online method's median leading-band rate fell from 0.16208 to 0.00437. The constant pair lost to the sketch by 0.00134010, with a paired 95% interval of [0.00104253, 0.00171670]. That comparison left open whether a clock could substitute for much of the online computation.

In 04 four calibration seeds supplied online rate traces. Four other development seeds selected scale and decay for each method. The frozen pair depended only on CPU budget already spent. Scalar controls received the pair's nominal per-mode RMS curve and the same 16-choice tuning budget. The frozen pair led at quarter and half budget, then lost to the sketch on all 24 final seed averages. Its advantage over NS5 remained unresolved.

Using **only the 04 rerun** of the constant pair as the reference, the fraction recovered was (constant loss − scheduled loss) / (constant loss − online loss). It was 95.75% for the scheduled pair and 95.42% for NS5. The remaining online advantage over NS5 was about 0.00227% of NS5 loss. These fractions describe the gap closed by schedules learned from online traces. They cannot identify a causal percentage attributable to decay alone.

## 05 · The decision experiment

The [protocol](loop_muon05/PROTOCOL.md) fixed the one-basis-point margin before development. The [rate lock](loop_muon05/receipts/freeze.json) preceded the test. Four development seeds supplied 576 tuning runs. Each method received the same 12 scale and decay choices **per regime**. The test used 24 new paired seeds, three new regimes and 288 separate training trajectories.

Every adaptive arm computed the same four visit responses for both bands on 32 common examples, constructed all three curvature matrices and used only its assigned matrix in one box solve. Momentum, tied gradient, sampling, randomization and parameter budget were shared by design. The arms followed their own weights after the first update. NS5 paid its ordinary cost.

| Method | Loss at 32 updates | Loss at CPU limit | Mean updates at limit |
|---|---:|---:|---:|
| Aligned visits | 3.31148124 | 3.31148708 | 33.28 |
| Independent visits | 3.31148371 | 3.31148361 | 33.50 |
| Shuffled pairing | 3.31148234 | 3.31148118 | 33.67 |
| Tuned NS5 | — | 3.31154887 | 40.65 |

The matched-step endpoint equalized estimator calls and training examples. The CPU endpoint counted the last complete update within 640 million thread cycles. Mean utilization was 98.44–98.63%. NS5 completed about 22% more updates than the aligned arm in this deliberately equalized implementation. This does not benchmark the fastest possible fused tangent implementation.

### All five comparisons missed the required effect

Gains below are **basis points of relative loss reduction**. One basis point (bp) is 0.01%. Positive favors alignment. The protocol computes (control loss − aligned loss) / control loss in each paired cell, averages regimes within seed, then averages seeds. The ratio of grand means can give a different sign for tiny differences, as at 32 steps.

| Endpoint and comparator | Mean gain, bp | Marginal paired 95% interval, bp | Adjusted lower bound, bp | Seeds won |
|---|---:|---:|---:|---:|
| 32 steps · Independent | −0.0010 | [−0.0415, +0.0434] | −0.0483 | 10/24 |
| 32 steps · Shuffled | −0.0035 | [−0.0462, +0.0465] | −0.0526 | 9/24 |
| CPU · Independent | −0.0196 | [−0.0793, +0.0412] | −0.0904 | 9/24 |
| CPU · Shuffled | −0.0257 | [−0.0781, +0.0313] | −0.0866 | 6/24 |
| CPU · NS5 | +0.1791 | [+0.0611, +0.3067] | +0.0406 | 14/24 |

The [decision analysis](loop_muon05/receipts/summary.json) used 50,000 whole-seed bootstrap draws. Every one-sided Bonferroni-adjusted lower bound had to exceed **+1 bp**, with positive means in every regime. The NS5 comparison cleared zero but missed the required magnitude. No seed average reached +1 bp in any contrast. A separate 500,000-draw sensitivity check put even the largest one-sided 99% upper bound at 0.335 bp.

The controls removed a substantial curvature signal. At initialization, median curvature along the ordinary polar direction was **3.25–3.74 times** the independent estimate. Shuffling brought it to 1.00–1.03 times. At matched CPU cost, alignment gained 0.330 bp over independent visits in the quarter-turn regime but lost 0.178 bp in alternating dynamics and 0.210 bp in shear. The shuffled control gave the same directional pattern. Both controls chose the lowest available multiplier in the alternating regime. The result is conditional on the tested grid.

## Mathematical results to retain

### Depth minimax and the missing polar completion

For depth gradients $G_{dj}$ on matrix blocks $j$, use the update $W_j^+=W_j-\eta D_j$ with $\|D_j\|_{\rm op}\le\rho_j$. Let $g_d(D)=\sum_j\langle G_{dj},D_j\rangle_F$. Bilinear minimax on compact convex sets, followed by spectral–nuclear norm duality, gives

$$
v=\max_D\min_d g_d(D)
=\min_{p\in\Delta}\sum_j\rho_j\left\|\sum_d p_dG_{dj}\right\|_* .
$$

The nested LSA loop extension permits distinct matrix budgets with **one common adversarial depth distribution**. For a saddle pair, every depth has gain at least $v$, equality holds on the support of $p$, and each block maximizes its pairing with the mixed gradient. These conditions are also sufficient. For a compact SVD $U\Sigma V^\top$ of a mixed block, all maximizing directions have the form $\rho_j(UV^\top+Z)$ with $U^\top Z=0$, $ZV=0$ and $\|Z\|_{\rm op}\le1$. A rank-deficient mixture can require a nonzero completion to satisfy the depth inequalities.

An independently checked illustration of the reported 01 failure uses unit budget and gradients $\operatorname{diag}(-1/2,3)$ and $\operatorname{diag}(5/2,-3)$. Their equal mixture is $\operatorname{diag}(1,0)$, giving a dual upper bound of 1. Its canonical polar gives worst gain **−0.5**. The feasible direction $\operatorname{diag}(1,1/2)$ gives **+1** at both depths, proving optimality of the mixture and direction together.

If depth loss $L_d$ has gradient Lipschitz constant $\beta_d$ along the step in the joint Frobenius metric, its decrease is at least $\eta g_d(D)-\beta_d\eta^2\sum_j\|D_j\|_F^2/2$. The 01 adaptive solver used ATG-34 with independently checked primal and dual bounds on this local optimization problem. Neither the bound nor a small solver gap controls unseen loss.

### Tied curvature, sampling and the compute condition

A perturbation of a shared core enters at every visit. With local state Jacobian $F_r$ and weight injection $B_r[D]$, the tangent satisfies $v_r=F_r v_{r-1}+B_r[D]$, starting from zero. Pulling a terminal covector $u$ backward gives the adjoint pairing $\langle u,AD\rangle=\sum_r\langle\lambda_r,B_r[D]\rangle$. For terminal output metric $H\succeq0$,

$$
A=\sum_r A_r,\qquad G=A^\top HA=\sum_{r,s} A_r^\top HA_s,\qquad
0\preceq G\preceq R\sum_r A_r^\top HA_r .
$$

Identical responses attain the factor $R$. Opposite responses can cancel completely. There is no positive uniform lower factor for two or more visits. The [02 derivation](ATG-LOOP-MUON-02.md) also gives two affine examples with identical gradient and independent curvature but opposite optimal band preferences. In one, exact loss reduction was 0.882015 for tied bands, 0.490000 for the best scalar polar step and 0.365600 for independent visits.

Split the Nesterov polar into orthogonal leading-quarter and remaining singular directions $D_i$. The coefficients $0\le a_i\le\rho$ preserve the spectral cap. With current-gradient slopes $b_i$ and projected curvature $K_{ij}=\langle AD_i,HAD_j\rangle$, maximize $q_K(a)=b^\top a-a^\top Ka/2$. Equal coefficients recover the exact polar ray. Sampling whole examples after fixing the basis yields an unbiased positive semidefinite Gram. The sample optimizer's true quadratic regret satisfies $0\le L\le2\rho^2\|\widehat K-K\|_{\rm op}$. Rare high-curvature rows and nonlinear residual terms can still reverse an apparent gain.

Let $Q_*$ be the exact two-band optimum, $Q_M$ the best scalar polar score, and $c$ the ratio of full update costs. The sampled step wins on predicted descent per unit compute exactly when

$$
Q_*-Q_M>(c-1)Q_M+L .
$$

This explains why cross terms can matter mathematically without paying for an online estimator. The condition concerns the local quadratic. The decision to replace NS5 requires independent held-out evidence.

### Why the sham was decisive

Stack each visit's two terminal responses after whitening at the original example into $Y_r$. Alignment takes the Gram of their sum. Independence sums their Grams. The sham takes the Gram of $\sum_r P_rY_r$, where each permutation moves both bands and all logits together. Distinct cyclic shifts of a random example order prevent any two visits from pairing the same example. Every within-visit Gram is preserved exactly. Simply reordering visits would leave the sum unchanged.

For $N$ examples, $C_{rs}=Y_r^\top Y_s/N$ and per-visit means $\mu_r$, the expected shuffled cross term is $(N\mu_r^\top\mu_s-C_{rs})/(N-1)$. Thus shuffling tests mispairing while independence tests deletion. Both retain within-visit cross-band information. The [05 derivation](loop_muon05/GEOMETRY.md) gives the finite-sample calculation and the independent optimality check.

## Evidence and limits

Studies 02–05 used short, synthetic, four-visit width-48 tanh models, soft teacher targets and single-thread FP64 CPU measurements. Studies 03–05 used 4,096 held-out examples per cell. The seed is the unit of inference. Results depend on the calibration choices, host and horizon. The negative decision neither establishes equivalence on all models nor invalidates the mathematical results. No native pretraining or accelerator qualification follows.

The 01 findings come from the supplied completion record. Its original archive was unavailable in this checkout. The diagonal example above is a new illustration of the reported gains. The local [02](loop_muon02/receipts/summary.json), [03](loop_muon03/receipts/summary.json), [04](loop_muon04/receipts/summary.json) and [05](loop_muon05/receipts/summary.json) receipt audits and all 42 tests passed at closeout. The historical reports remain unchanged. **Keep NS5 Muon as incumbent and close the series at CPU qualification.**
