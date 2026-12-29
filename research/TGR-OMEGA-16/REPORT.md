# Astra TGR-OMEGA-16 · Grounding equal-length choices

**A robust rule using earlier development failures beat Ω midranks by a small amount. The experiment did not isolate a ζ-specific gain.** With ledger credit masked during selection, the improvement in mean credited-root exposure was 0.0356 to 0.0441 percentage points, rounded outward. A control with evenly spaced weights also improved. Comparing robust ζ directly with that control gave a range containing zero. On the inherited controller the control won.

[Sharp theorem and construction](THEORY.md) · [Minimax solver](../../experiments/tgr16_game.py) · [Ledger study](../../experiments/tgr16.py) · [Rational receipt](receipt.json) · [Tests](../../experiments/test_tgr16.py)

## What structure can buy

The [OMEGA-15 result](../TGR-OMEGA-15/REPORT.md) removed arbitrary ordering by averaging within a length group. Here an external score $g_i$ assigns priority to each class. Only the assignment within each length can change. Each block retains its Ω mass and the scheduler retains its Ω midrank as the mean class score. Mapping ζ ranks monotonically to an external signal gives exactly the direct signal ranks after averaging ties. To test the spacing between ζ weights, the experiment compares actual mass contrasts with linear and equally spaced controls.

**Sharp condition.** Suppose class payoff lies within $e$ of the supplied signal, clipped to $[0,1]$. Nature sees the policy distribution before the private assignment. For nonconstant slots the best worst-case gain over uniform allocation is positive exactly when

$$
\max_{i\in B}g_i-\min_{i\in B}g_i>2e
$$

in at least one length block $B$. For the observed score ranges the global cutoffs are $1/3$ for development and $5/12$ for structure. Equality gives zero. The exact policy clips the cumulative excess of sorted ζ weights above the group mean at an optimal height. A feasible payoff vector certifies the matching upper bound. The [proof](THEORY.md#3-exact-minimax-policy) distinguishes private mixtures, pure assignments and averaging tied scores.

| Signal | Assumed radius | Best pure gain | Tie-averaged gain | Minimax gain |
|---|---:|---:|---:|---:|
| Development | 0 | 0.007391357 | 0.007391357 | 0.007391357 |
| Development | 1/8 | −0.010867107 | 0.001854706 | 0.002429399 |
| Development | 1/4 | −0.029125571 | −0.003681944 | 0.000463128 |
| Development | 1/2 | −0.065637648 | −0.014755244 | 0 |
| Structure | 0 | 0.027486445 | 0.027486445 | 0.027486445 |
| Structure | 1/8 | 0.011057164 | 0.015992587 | 0.015998781 |
| Structure | 1/4 | −0.005370777 | 0.004498729 | 0.004515087 |
| Structure | 1/2 | −0.038214414 | −0.018480761 | 0 |

These are conditional expected utility differences in the linear allocation game. The deterministic planner consumes the expected score vector and then applies nonlinear novelty, floors and token constraints. The table does not predict the planner's effect size.

## Independent inputs and a calibration check

- **Development.** Match earlier, root-disjoint [Goose Muon development evidence](../TGR-OMEGA-13/HANDOFF.md) by skill and family. Strip only the LMCB and MRMB family prefixes. Of 72 available outcomes, 49 match 13 families covering 72 of 543 classes. The score is (failures + 1)/(trials + 2). Unmatched classes receive 1/2. These are shared family observations, not 72 independent class estimates. At radius 1/8 robust ζ changes 45 class scores and leaves all 471 unmatched classes at their Ω midranks. The evenly spaced robust control changes 44.
- **Structure.** For each semantic class count distinct named operations except `op=none`, plus positive flags for compacted context, evidence citation, abstention, swap invariance, code or proof, and math. With count $c$, use $c/(1+c)$. There are 144 classes with nonzero counts. These are independently extracted primitive descriptors from the verified export. Some describe target properties. They may correlate with credit or source composition. They are not causal estimates of difficulty.
- **Calibration.** We chose 1/8 as a sensitivity setting. The ledger rules it out for one concrete interpretation of utility. If utility is the fraction of roots carrying positive credit in a class, even the known positives exceed the signal plus 1/8 in **13 of 72** matched development classes and **387 of 506** structural task classes. The necessary common radii are at least 5/6 and 1, respectively. At those radii the game guarantees zero. Development misses, structural counts and credit prevalence measure different properties. No observed calibration supports treating the positive theoretical values as unconditional ledger or neural guarantees.

## Distillfall replay

The primary run masks every item credit and passes no development statistics to the underlying priority function. The experimental class score is the only channel for the supplied grounding. Credit is restored for evaluation. The secondary run retains the [OMEGA-13 controller](../../experiments/tgr13_controller.py), including its credit and development terms. It reproduces the pinned Ω-15 midrank schedule before intervention.

Both runs use the same 14,606 exported items, 543 classes, four waves of 512,000 supervised tokens, 204,800 replay tokens per wave, 15 skill floors and identical integer repairs. All arms eventually reach the same 9,044 credited roots. The endpoint measures *when* those roots are reached. We apply the [paired missing-label bounds](../TGR-OMEGA-14/THEORY.md#4-sharp-paired-exposure-bounds) with shared unknown labels across schedules. Each entry below is a sharp change relative to that run's Ω midrank baseline in units of **1/47,660** (11,915 task roots times four checkpoints). The intervals describe possible label completions, not statistical confidence.

| Within-length rule | Masked development | Inherited development | Masked structure | Inherited structure |
|---|---:|---:|---:|---:|
| Direct signal ranks | [−43, −33] | [−41, −34] | [−47, −8] | [−47, −22] |
| Direct linear | [−58, −39] | [−54, −40] | [−51, −8] | [−50, −24] |
| Ordinary ζ | [−47, −36] | [−42, −35] | [−48, −6] | [−51, −24] |
| Robust ζ | [17, 21] | [11, 14] | [−32, −10] | [−35, −20] |
| Robust evenly spaced | [17, 24] | [15, 16] | [−41, −15] | [−39, −25] |
| Ordinary ζ reversed | [22, 36] | [35, 37] | [−12, 33] | [4, 16] |
| Robust ζ reversed | [−21, −17] | [−15, −13] | [−16, 30] | [1, 9] |
| Ordinary ζ shuffled | [2, 21] | [2, 18] | [−212, 205] | [−210, 204] |

**Direct paired tests.** Against the robust evenly spaced control, robust ζ scored [−4, 1] for masked development and [−4, −2] for inherited development. For structure the corresponding intervals are [2, 12] and [−2, 11]. Even the positive structural comparison leaves both policies below Ω midranks. These are paired calculations using the same labels. Subtracting separately computed interval endpoints would give looser results. The robust spacing and robust reversal checks were added after inspecting the first replay, so they are exploratory controls.

| Development comparison | Reassigned supervised tokens | Credited roots at 1.024M, Ω → policy | Extra prompt tokens |
|---|---:|---:|---:|
| Masked robust ζ | 10,059 | 6,539 → 6,552 | +43,621 |
| Masked robust evenly spaced | 10,768 | 6,539 → 6,555 | +42,779 |
| Inherited robust ζ | 11,222 | 7,073 → 7,084 | +24,802 |
| Inherited robust evenly spaced | 9,936 | 7,073 → 7,085 | +30,313 |

Reassigned cost is the sum of departing row charges across waves. Incoming costs match. The strong result from reversing ordinary ζ and the positive single shuffled control caution against attributing the gain to the semantic direction alone. Neither control estimates a null distribution. Extra prompt processing is real even at equal supervised budgets.

**Decision.** Keep Ω midranks as the reference. For a prospective test, retain the direct robust spacing control beside robust ζ and freeze the signal, radius and endpoints before collecting fresh outcomes. No new schedule has a logged neural outcome. No training, GPU execution, paid compute or changes to the Aleph run occurred.

## Verification

The parent is local commit `5c303e507fe58369686f28dbed9cec8f6d7d263d`. The [source pins](../TGR-OMEGA-13/sources.json) and [source contract](../TGR-OMEGA-13/HANDOFF.md) apply. The full audit reproduced the 53,946-record ledger digest, all 12 training exports, development exclusions, credit joins and [operation counts](counts.json) in sorted class ID order. The comparison is conditional on the 14,606 published items from the 19,405-item admitted pool. No raw training text is needed to replay it.

From the TGR root with Python 3.12 and the standard library, run

```sh
python -B experiments/tgr16.py --check
python -B -m unittest discover -s experiments -p "test_tgr16.py"
```

Add `--resolve ../omega13-sources` to the first command to repeat the optional full-source audit. The tests compare the closed construction with explicit permutation-by-box-vertex matrix games. The receipt contains exact rational bounds, policy caps and payoff levels, class signals, 34 schedule summaries, ordered wave hashes, costs and paired differences. Its SHA-256 with LF endings is `ddc44a41f1d70d545e88b6ac75af9954323ec386c8ea3819344aa844d6385803`.
