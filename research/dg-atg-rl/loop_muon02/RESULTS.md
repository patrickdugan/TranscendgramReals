# ATG-LOOP-MUON-02 · CPU decision

**Keep the calibrated two-rate schedule as the next control. Do not promote online curvature to pretraining.** The 32-example sketch beat both ordinary Muon implementations on local predicted descent per second. Measuring current curvature lost to two coefficients calibrated in advance, even though removing cross-visit terms without recalibration was disastrous.

[Derivation and counterexamples](../ATG-LOOP-MUON-02.md) · [Protocol](PROTOCOL.md) · [Configuration and rates](receipts/config.json) · [Raw paired measurements](receipts/measurements.csv) · [Bootstrap results](receipts/summary.json)

## What was measured

There were 24 paired test seeds, three recurrent regimes and three checkpoints per seed, or **216 common states**. Each arm took one counterfactual step at each state. Only the common Muon trajectory advanced. Eight disjoint development seeds determined the fixed scalar, two-rate and normalization schedules. The two-rate schedule uses a separate pair for each of the nine regime/checkpoint cells. It relies on stable calibration and known regime information.

The model was a four-visit, 48-dimensional tied tanh core with soft teacher targets and terminal cross-entropy. Each gradient used 1,024 examples. Sketches used the same 32 complete trajectories across visits and directions. The full batch scored the proposed update independently of the sketch. All paid timings include forward, backward and the applied update. The table uses means of the state medians for time. Reductions are positive when loss falls. Fresh denotes the realized one-step reduction on an independent batch, with both endpoints evaluated on that batch.

| Method | Predicted per step | Realized per step | Fresh per step | ms | Predicted per second |
|---|---:|---:|---:|---:|---:|
| Muon, exact polar | 0.025231 | 0.025093 | 0.023327 | 8.576 | 2.942 |
| Muon, quintic NS5 | 0.024574 | 0.024499 | 0.022669 | 8.097 | 3.035 |
| **Fixed two rates** | **0.030166** | **0.029820** | **0.028566** | 8.495 | **3.551** |
| Tied sketch, two rates | 0.029953 | 0.029605 | 0.028357 | 9.209 | 3.253 |
| Tied sketch, single ray | 0.025150 | 0.024999 | 0.023256 | 8.826 | 2.850 |
| Random visit signs | −0.003580 | −0.005289 | −0.005258 | 9.310 | −0.384 |
| Independent visits | −0.003521 | −0.005291 | −0.005256 | 9.657 | −0.365 |
| Random signs, scale corrected | 0.028727 | 0.028255 | 0.027160 | 9.436 | 3.045 |
| Independent visits, scale corrected | 0.029868 | 0.029495 | 0.028264 | 9.554 | 3.126 |

Development calibration used the averaged **tied** quadratic. The fixed two-rate proposal needs no current tangents. Thus its performance tests the need for online measurement. It does not show that recurrence information is dispensable during calibration. Exact polar and NS5 share Nesterov momentum. NS5 is a five-iteration FP64 polynomial with scalar normalization, not an exact operator-norm projection. All exact-polar and two-band proposals obey the same 0.25 spectral cap.

## Paired comparison

Ratios are tied sketch divided by comparator. Speed here means predicted loss reduction per wall second. A value above one favors the sketch. Intervals are paired percentile intervals from 10,000 whole-seed resamples, preserving all nine states and every method. They summarize this synthetic distribution and this timing run. They do not measure variation across machines.

| Comparator | Gain ratio | Cost ratio | Per-second ratio | 95% interval | Seeds won / 24 |
|---|---:|---:|---:|---:|---:|
| Exact polar | 1.187 | 1.074 | **1.106** | 1.093–1.119 | 24 |
| NS5 | 1.219 | 1.137 | **1.072** | 1.053–1.090 | 22 |
| Best scalar on exact polar, free search | 1.186 | 1.074 | 1.105 | 1.092–1.118 | 24 |
| Best scalar on NS5, free search | 1.218 | 1.137 | 1.071 | 1.052–1.089 | 22 |
| Fixed two rates | 0.993 | 1.084 | **0.916** | 0.904–0.928 | 0 |
| Random signs, scale corrected | 1.043 | 0.976 | 1.068 | 1.047–1.093 | 23 |
| Independent visits, scale corrected | 1.003 | 0.964 | 1.040 | 1.026–1.056 | 20 |

**Primary comparison passed. Attribution to online measurement failed.** The best-scalar controls use the actual full-batch optimum at each state and pay only ordinary Muon time. NS5 even receives an uncapped nonnegative scalar in that comparison. Neither scalar adjustment closes the gap. By contrast, the fixed two-rate control beats the sketch on all 24 seed aggregates. The fresh-batch realized rates follow the same ordering, at 3.363 for fixed rates, 3.079 for the sketch, 2.800 for NS5 and 2.720 for exact polar.

## What the controls explain

- **Magnitude matters.** Along the polar ray, the median tied curvature was 3.286 times the independent value. All 216 ray ratios were above one (range 1.055–3.695). This panel predominantly tests reinforcement. Cancellation is demonstrated by the analytic witnesses. The median relative Frobenius error of the tied sketch was 6.20%, compared with 68.74% for the full independent Gram.
- **Scale explains most of the independent control's loss.** Full independent optimization yielded −0.002839 predicted reduction on average and was negative in 165 states. Even granting optimal post-hoc scalar rescaling of its clipped direction gave 0.026657. Correcting the independent Gram's scale on development *before* solving gave the sampled arm 0.029868. Only 0.29% per-step advantage remained for the tied sketch over this control. The rest of its 4.05% per-second advantage came from cheaper propagation.
- **The headroom is too small.** Full exact two-band optimization yielded 0.030205 predicted reduction. The sketch captured 99.17% of that score. Even the full optimum can afford only **0.131%** more time than fixed rates at this mix of states. The sketch actually spent **8.41%** more. The full optimizations are untimed diagnostics.
- **The pooled result is uneven.** Initialization accounts for 76.4% of total sketch gain. The largest relative improvement appeared at step 4. By step 12 the sketch no longer had a clear advantage over scalar Muon. The fixed schedule had a higher per-second score in every listed group. There were no negative same-batch or fresh one-step reductions for the tied sketch. These are correlated snapshots on a single reference policy per seed and regime.

| Descriptive group | Sketch / polar | Sketch / NS5 | Sketch / fixed two |
|---|---:|---:|---:|
| Random orthogonal | 1.028 | 0.988 | 0.943 |
| Positive identity | 1.123 | 1.095 | 0.906 |
| Mixed signs | 1.076 | 1.015 | 0.904 |
| Step 0 | 1.043 | 1.033 | 0.927 |
| Step 4 | 1.336 | 1.260 | 0.916 |
| Step 12 | 1.018 | 0.956 | 0.930 |

The fixed schedule knows the regime and checkpoint and its development cost is excluded, as for scalar calibration. No independent training trajectories, long-horizon validation, distribution shifts, native BF16 throughput or GPU runs were evaluated. This study neither reproduces nor overturns the LOOP-MUON-01 learning result. A future test of online adaptation would need enough within-cell variation in the optimal band ratio to clear the measured cost threshold under a fair calibration budget.

## Reproduction

Run from this directory with Python 3.12 and the packages in [requirements.txt](requirements.txt). The saved run used NumPy 2.5.4 and single-thread OpenBLAS 0.3.34 on Windows. The experiment sets thread counts before importing NumPy. All data are synthetic and generated locally. No model files are required.

```text
python -m pytest -q -p no:cacheprovider test_curvature.py
python summarize.py receipts --check
python summarize.py receipts --check --replay
python experiment.py rerun
python summarize.py rerun
```

The first audit checks the recorded quadratics, constraints, optimality conditions, medians and bootstrap summary. The replay regenerates all non-timing measurements from the recorded seeds. A new run remeasures timing and will vary. For a quick end-to-end check, use `python experiment.py scratch --smoke` followed by `python summarize.py scratch`. Keep Python assertions enabled.

The CSV contains one row per seed, regime, checkpoint and method. Columns `k11,k12,k22` hold the full tied projected Gram, `i11,i12,i22` the full independent Gram, and `estimate` the applied sample Gram in that order or a scalar for the single-ray arm. NS5 uses `ns_b,ns_k` and the same scalar repeated in `a1,a2`. Times are the individual nanoseconds in `ns_times` and their median in microseconds. Oracle rows leave both timing fields empty. The summary assigns the two best-scalar rows their baseline times explicitly.
