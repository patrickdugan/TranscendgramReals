# ATG-LOOP-MUON-05 · Keep Muon as the training incumbent

**Bank the geometry.** Correct cross-visit alignment changed the curvature substantially, but it did not deliver the predeclared improvement in held-out loss. All five superiority tests failed the practical margin. The compute check passed. This ends the CPU investigation without a GPU recommendation.

The aligned method's mean paired gain over tuned five-step Newton–Schulz Muon was **0.00179%**. The required improvement was **0.01%**. Neither deleting the cross terms nor breaking the correct visit pairing produced a clear aggregate disadvantage after equal tuning. No seed's average reached the required margin in any comparison.

[Preregistered decision](PROTOCOL.md) · [Derivation and sham expectation](GEOMETRY.md) · [Endpoint CSV](receipts/endpoints.csv) · [Full statistics](receipts/summary.json)

## Final held-out loss

The experiment used 24 fresh paired seeds in three new regimes, giving 72 cells and 288 separately trained trajectories. Each cell used the same initialization, teacher and ordered batch stream for all arms. The score is mean cross-entropy on 4,096 unseen examples. Lower is better.

| Method | 32 updates | At CPU cap | Mean updates at cap | Mean cycles, millions | Mean retained wall ms |
|---|---:|---:|---:|---:|---:|
| Aligned cross-visit | 3.31148124 | 3.31148708 | 33.28 | 630.01 | 355.13 |
| Independent visits | 3.31148371 | 3.31148361 | 33.50 | 630.55 | 356.11 |
| Shuffled cross-visit sham | 3.31148234 | 3.31148118 | 33.67 | 630.95 | 356.87 |
| Tuned NS5 Muon | — | 3.31154887 | 40.65 | 631.24 | 358.55 |

The three adaptive methods did identical estimator work per update. They all propagated both bands separately through four visits, computed all three Grams, discarded the two unassigned ones, and used one common box solver. Each adaptive arm therefore performed exactly 32 estimates of each kind at the first endpoint. Mean measured costs for those 32 updates were 622.99, 618.85 and 616.02 million cycles, respectively. CPU time is noisy even with identical operations. NS5 paid its natural cost and competed only at the second endpoint.

At the 640-million-cycle cap, mean utilization was 98.44–98.63%, a spread of 0.191 percentage points. The last complete update within the cap determined the score. Measured time included sampling, shuffling, estimation, update selection and application. Training beyond the cap to complete the 32-step comparison had no effect on the CPU endpoint.

## The practical test

Protocol commit `0daa00c` preceded development measurements. Commit `283ff72` froze the learning rates, executable comparison and audit before the test. Both are local commits.

The table uses **basis points of relative held-out loss reduction**. One basis point (bp) is 0.01%. Positive favors aligned curvature. In each cell the relative reduction is (control loss − aligned loss) / control loss. Average over the three regimes within each seed, then across seeds. This differs slightly from computing a ratio of overall mean losses. At 32 steps the tiny differences even change sign under the two conventions. The predeclared paired measure determines the decision.

| Endpoint | Comparator | Mean gain, bp | Paired 95% interval, bp | Adjusted lower bound, bp | Seeds won / 24 |
|---|---|---:|---:|---:|---:|
| 32 steps | Independent | −0.0010 | [−0.0415, +0.0434] | −0.0483 | 10 |
| 32 steps | Sham | −0.0035 | [−0.0462, +0.0465] | −0.0526 | 9 |
| CPU cap | Independent | −0.0196 | [−0.0793, +0.0412] | −0.0904 | 9 |
| CPU cap | Sham | −0.0257 | [−0.0781, +0.0313] | −0.0866 | 6 |
| CPU cap | Tuned NS5 | +0.1791 | [+0.0611, +0.3067] | +0.0406 | 14 |

The gate required each one-sided lower bound to exceed **+1.0000 bp**, with a positive mean in each regime. We used 50,000 paired whole-seed bootstrap draws and the 1st percentile for each lower bound (Bonferroni adjustment for five contrasts). The two-sided intervals are marginal. The NS5 contrast cleared zero but was far below the practical hurdle. In a separate sensitivity analysis from the CSV, even the largest one-sided 99% *upper* bound across the five comparisons was only 0.335 bp (500,000 draws). This additional check was descriptive and did not change the rule.

## What happened to the cross terms?

At initialization the four visits predominantly reinforced one another along the ordinary polar direction. Each ratio below is a median across the 24 identical starting-state comparisons within a regime. The other columns are mean paired gains at the CPU cap.

| Fresh regime | Aligned / independent curvature | Sham / independent curvature | vs independent, bp | vs sham, bp | vs NS5, bp |
|---|---:|---:|---:|---:|---:|
| Alternating | 3.739× | 1.026× | −0.1785 | −0.1914 | +0.4949 |
| Quarter turn | 3.589× | 1.003× | +0.3301 | +0.3029 | +0.0665 |
| Shear | 3.246× | 1.032× | −0.2104 | −0.1887 | −0.0241 |

The sham preserves each within-visit Gram exactly and prevents any two visits from pairing the same example. Its expected cross terms need not vanish, as derived in the [mathematical note](GEOMETRY.md). The quarter-turn regime favored alignment over both adaptive controls. Alternating and shear favored the controls. Even the strongest of the displayed mean gains was below the margin.

### What equal learning-rate freedom changed

Each method received the same 12 multiplier and decay choices per regime. Four disjoint development seeds produced 576 training runs. The winner for each method and regime minimized development validation loss and was locked across fresh test seeds. The following pairs give multiplier and base-2 decay tilt.

| Regime | Aligned | Independent | Sham | NS5 |
|---|---:|---:|---:|---:|
| Alternating | 1.0, −1.5 | 0.25, 0 | 0.25, 0 | 0.625, 0 |
| Quarter turn | 1.0, 0 | 0.4, 0 | 0.4, 0 | 1.0, 0 |
| Shear | 1.0, 0 | 0.4, 0 | 0.4, 0 | 1.0, 0 |

The independent and sham arms chose smaller multipliers, consistent with their smaller estimated curvatures. Both selected the lower grid edge in the alternating regime. No post-test expansion was made. The comparison estimates the value of alignment **after equal calibration opportunities**. It does not establish that a single scale correction explains every trajectory.

## Scope of the decision

The mathematical identity and the effect on estimated curvature remain intact. This test found no robust, practically meaningful recurrence-specific learning benefit. Keep tuned Muon as incumbent. The result applies to this short synthetic task and these calibration choices. It does not assert equivalence on all models or rule out stronger cancellation in other dynamics. All adaptive arms deliberately paid for all three estimators to isolate the statistical effect. These timings cannot rank a production implementation using a cheaper fused tangent. No accelerator runs were launched.

## Reproduction

The archive includes the 02 optimizer kernels and requirements, 03 data and clock utilities and 04 frozen NS5 reference. Keep those sibling directories in place. From `research/dg-atg-rl/loop_muon05`, use Python 3.12 with the pinned [packages](../loop_muon02/requirements.txt). The saved run used Python 3.12.10, NumPy 2.5.4 and one OpenBLAS thread on Windows. All data are generated locally.

```text
python -m pytest -q -p no:cacheprovider test_discriminator.py ../loop_muon02/test_curvature.py
python audit05.py receipts --check
python audit05.py receipts --check --replay
python diagnostics.py
```

The audit checks hashes, reconstructs development selection, verifies the CPU and step boundaries, tests positive semidefiniteness and the cross-visit bounds, checks stationarity for the selected matrix, and recomputes the CSV and decision. Replay uses the recorded clock increments to reconstruct training, the shuffled pairings, all three matrices and both held-out endpoints. Diagnostics separately reads the CSV, extends the bootstrap and summarizes initialization curvature. Only the protocol analysis governs the decision.

A **new timed run** uses Windows QueryThreadCycleTime and a fresh destination. Cycle counts vary by machine and load. Remeasuring can change NS5's selected rates, the step counts and the CPU endpoints.

```text
python trial.py dev rerun
python trial.py freeze rerun
python trial.py test rerun
python audit05.py rerun
```

### Evidence

- [Preregistered protocol](PROTOCOL.md) and [mathematical note](GEOMETRY.md)
- [Development measurements](receipts/dev.jsonl) and [rate lock](receipts/freeze.json)
- [Paired endpoints](receipts/endpoints.csv), [full traces](receipts/test.jsonl) and [decision statistics](receipts/summary.json)

Each adaptive trace entry contains the two linear slopes followed by the 11, 12 and 22 entries of the aligned, independent and sham Grams in that order. The CPU endpoint uses the first `steps` updates only. A later logged update can be inside the 32-step endpoint but outside the CPU endpoint, or vice versa. The NS5 control has only a CPU endpoint. The first crossing is recorded to verify the limit.
