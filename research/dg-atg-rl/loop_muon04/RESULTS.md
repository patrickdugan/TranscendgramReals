# ATG-LOOP-MUON-04 · Can a frozen decay schedule replace online curvature?

**The scheduled pair failed the held-out gate.** The fitted schedule recovered 95.75% of the online sketch's improvement over the 03 constant pair on these same fresh seeds. The online sketch still reduced final loss by 0.00006969 compared with the schedule and won on all 24 seed averages. The scheduled pair beat tuned exact-polar Muon. Its advantage over tuned Newton–Schulz Muon was unresolved.

[Decision statistics](receipts/summary.json) · [Paired endpoints](receipts/endpoints.csv) · [Exact frozen schedules](receipts/freeze.json) · [Protocol](PROTOCOL.md)

## Matched CPU results

The experiment trained 360 independent optimizer trajectories, paired by 24 fresh seeds and three recurrent regimes. Each optimizer received its own weights and momentum, the same initialization and ordered stream of batches within each cell, and a cap of 640 million thread cycles. The score is mean terminal cross-entropy on 4,096 unseen examples per cell. Lower is better.

| Method | Final held-out loss | Mean steps | Mean cycles, millions | Budget used | Mean wall ms |
|---|---:|---:|---:|---:|---:|
| **Online tied sketch** | **3.30847533** | 29.36 | 630.86 | 98.573% | 507.35 |
| Frozen two-rate schedule | 3.30854501 | 31.47 | 630.36 | 98.493% | 517.41 |
| Tuned five-step Newton–Schulz Muon | 3.30855031 | 33.33 | 630.53 | 98.521% | 500.35 |
| Tuned exact-polar Muon | 3.30864062 | 31.83 | 630.87 | 98.574% | 499.52 |
| 03 constant pair, rerun | 3.31011327 | 31.67 | 629.66 | 98.385% | 501.52 |

**Compute check passed.** Mean charged budgets differed by 0.189 percentage points. The cap was on CPU cycles, so wall time was free to vary. The table includes only retained steps. The next attempted update crossed the limit and was discarded, costing 13.2–19.7 additional ms on average by arm. The update timer included schedule interpolation, gradient computation, momentum, polar construction, any online solve and application. Data generation, offline fitting and evaluation were excluded for all methods.

## Decision rule and uncertainty

Commit `5652032895a0dd3ae602a6987faa0a0858d7e451` froze the rates, protocol and analysis before test evaluation. The scheduled pair had to beat all three primary controls. The loss difference is scheduled pair minus comparator, so negative favors the schedule. Each contrast averages the three regimes within a seed. The 30,000 bootstrap replicates resample entire seeds. The upper one-sided percentile at 1 − 0.05/3 must be strictly below zero for each comparison.

| Primary comparator | Difference | Marginal paired 95% interval | Adjusted upper bound | Seed wins for schedule | Gate |
|---|---:|---:|---:|---:|---|
| Online sketch | +0.00006969 | [+0.00004994, +0.00009324] | +0.00009538 | 0/24 | Fail |
| Tuned Newton–Schulz Muon | −0.00000529 | [−0.00001325, +0.00000297] | +0.00000369 | 16/24 | Fail |
| Tuned exact polar | −0.00009561 | [−0.00011266, −0.00008030] | −0.00007912 | 24/24 | Pass |

A one-million-draw sensitivity check from the endpoint CSV yielded the same decisions. The Newton–Schulz interval includes zero. This test cannot establish equivalence.

## What was fitted

The CPU task reused the four-visit, width-48 tanh core, terminal soft teacher targets, 1,024-example training batches and Nesterov momentum 0.9 from 03. The first rate applies to the leading quarter of the nonzero singular modes and the second to the rest. The online arm retained the 32-example tied Gauss–Newton estimator and 0.25 box cap from 02.

On four calibration seeds we ran the online method once in each regime. At eight fractions of the CPU budget we took the median log rates across the 12 traces. Four separate development seeds then scored 16 choices of scale and decay tilt per family, for 576 tuning runs. Both scalar controls had access to the same time information through the nominal per-mode RMS of the pooled pair. The three selected schedules used one table per method across every seed and regime.

| Budget already spent | Leading quarter | Remaining modes | Exact polar | Newton–Schulz |
|---:|---:|---:|---:|---:|
| 0% | 0.186657 | 0.094987 | 0.156557 | 0.139783 |
| 3% | 0.094032 | 0.052211 | 0.082088 | 0.074833 |
| 6% | 0.060008 | 0.031603 | 0.051107 | 0.047569 |
| 12% | 0.039891 | 0.019263 | 0.032722 | 0.031750 |
| 25% | 0.023136 | 0.011396 | 0.019136 | 0.020318 |
| 50% | 0.010063 | 0.004483 | 0.007998 | 0.010099 |
| 75% | 0.004290 | 0.001596 | 0.003212 | 0.004822 |
| 100% | 0.001941 | 0.000737 | 0.001462 | 0.002610 |

Values are rounded here. The optimizer interpolates in log space using the fraction of cycles consumed **before** each update. The 100% row is the interpolation endpoint. There is no feedback from validation loss, gradient statistics or regime identity to the rate selector. The singular directions themselves still depend on each method's current momentum.

## Where the online advantage remained

| Regime | Scheduled pair | Online sketch | Difference | Schedule wins |
|---|---:|---:|---:|---:|
| Rotation | 3.56860426 | 3.56859656 | +0.00000770 | 13/24 |
| Positive identity | 3.05559547 | 3.05542073 | +0.00017473 | 0/24 |
| Mixed signs | 3.30143531 | 3.30140869 | +0.00002662 | 8/24 |

The positive-identity regime accounted for 83.6% of the pooled difference. The schedule won 21 individual cells against the sketch, but no seed after averaging all three regimes. The sketch had the best score among all five methods in 43 of the 72 cells.

| Budget cut | Scheduled pair | Online sketch | Tuned Newton–Schulz | Tuned exact polar | Constant pair |
|---|---:|---:|---:|---:|---:|
| 25% | **3.313135** | 3.313755 | 3.313688 | 3.314348 | 3.326511 |
| 50% | **3.309664** | 3.309928 | 3.310044 | 3.309976 | 3.315136 |
| 100% | 3.308545 | **3.308475** | 3.308550 | 3.308641 | 3.310113 |
| Equal steps within cell | 3.308584 | **3.308476** | 3.308656 | 3.308694 | 3.310634 |

The schedule led early. The final ordering favored the online arm, even when all arms were compared at the common minimum number of steps within each cell (29.35 on average). Early checkpoints, equal-step losses and regime analyses are descriptive.

## Interpretation and limits

The gap recovered is (constant loss − scheduled loss) / (constant loss − online loss), using means from this test only. The two-rate schedule recovered 95.75%, scheduled Newton–Schulz 95.42%, and scheduled exact polar 89.91%. These percentages describe the improvement over the constant reference. The schedule was learned from online curvature traces, and both the overall scale and head-to-tail ratio vary with time. The experiment cannot assign a causal percentage to decay or show that cross-visit estimation itself is necessary.

The number of steps per budget varied. The median for the two-rate family was 42 in the coarse sweep, 52.5 in refinement and 32 in test. This can influence development selection and how many updates see each part of the schedule. All test comparisons used the original lock and were interleaved within each seed and regime. The paired intervals condition on this one fitted schedule and this host. No evidence here qualifies native pretraining, longer horizons or other data distributions.

**Decision.** Retain the online sketch as the strongest final-loss reference for this CPU task. The frozen pair is a useful early-budget control. Its residual deficit is concentrated in the positive-identity regime.

## Reproduction

Run the commands from `research/dg-atg-rl/loop_muon04` with Python 3.12 and the packages in the sibling [requirements file](../loop_muon02/requirements.txt). Keep the adjacent 02 and 03 directories containing the pinned CPU kernels, scoring code and tests. The data are synthetic. The recorded host used Python 3.12.10, NumPy 2.5.4 and one OpenBLAS thread.

```text
python -m pytest -q -p no:cacheprovider test_schedule.py ../loop_muon03/test_trajectories.py ../loop_muon02/test_curvature.py
python verify.py receipts --check
python verify.py receipts --check --replay
python diagnostics.py
```

The audit reconstructs development selection, checks source and input hashes, checks pairing, verifies the budget crossings and recomputes every scheduled coefficient by geometric interpolation. It then regenerates the CSV and paired analysis. Replay rebuilds each path using its recorded cycle increments, including the online coefficients computed from the regenerated training batches. Diagnostics independently checks endpoint differences using the CSV and extends the bootstrap to one million draws. Only the precommitted 30,000 draws govern the decision.

To remeasure from scratch on Windows, start with an empty directory. These commands use the thread cycle counter and refuse to overwrite existing ledgers.

```text
python schedule.py fit rerun
python schedule.py tune rerun
python schedule.py freeze rerun
python schedule.py test rerun
python verify.py rerun
```

Hardware load can change the number of completed steps, positions on the schedule, and the result of fitting. Replaying recorded progress and running a new timed experiment answer different questions.

### Evidence

- [Protocol](PROTOCOL.md) and [schedule lock](receipts/freeze.json) contain the split, search definitions, exact knots, selected rates and normalized source hashes.
- [Calibration traces](receipts/fit.json), [coarse sweep](receipts/coarse.jsonl) and [refinement](receipts/refine.jsonl) record the development runs.
- [Endpoint CSV](receipts/endpoints.csv) gives each method's paired scores and timing. [Full test traces](receipts/test.jsonl) include each retained coefficient and the cost of every step. The last timing sample is the discarded boundary attempt.
- [Decision summary](receipts/summary.json) contains the bootstrap bounds, regime means, compute audit and equal-step comparison.
