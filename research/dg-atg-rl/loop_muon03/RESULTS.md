# ATG-LOOP-MUON-03 · Held-out loss at matched CPU compute

**The frozen pair failed the gate.** The online sketch had the lowest held-out loss in all 72 seed–regime cells. The fixed pair narrowly beat tuned scalar Muon on average. Retain the online sketch as the stronger synthetic training reference. This result does not qualify native pretraining.

[Protocol](PROTOCOL.md) · [Frozen rates](receipts/freeze.json) · [Paired endpoints](receipts/endpoints.csv) · [Decision statistics](receipts/summary.json)

## Final held-out loss

Each method trained its own weights and momentum from the same initial state on the same ordered stream of training batches. Four methods, three regimes and 24 fresh paired roots gave **288 independent training runs**, paired for analysis. Each run optimized a 48-dimensional, four-visit tanh core with a frozen readout and soft targets from a perturbed teacher. The primary metric is mean terminal cross-entropy on 4,096 unseen examples per cell. Lower is better.

| Method | Final held-out loss | Mean updates | Mean charged cycles, millions | Budget used | Mean retained wall time, ms |
|---|---:|---:|---:|---:|---:|
| **Online tied sketch** | **3.30757037** | 32.50 | 629.52 | 98.363% | 340.35 |
| Frozen two rates | 3.30891047 | 34.57 | 629.62 | 98.379% | 337.86 |
| Tuned NS5 Muon | 3.30912667 | 36.60 | 629.58 | 98.372% | 336.83 |
| Tuned exact-polar Muon | 3.30919624 | 34.89 | 631.27 | 98.636% | 338.80 |

**Compute check passed.** The cap was 640 million Windows thread cycles per run, with one BLAS thread. The spread of mean retained budgets was 0.273 percentage points, below the two-point limit. The slowest and fastest individual trajectories completed 19 and 50 updates. All cells were retained. The timing boundary attempt was discarded in each run. It cost a further 10.11–11.53 ms on average by arm and never affected a scored state. The full training update, including the online estimate, was timed. Common data generation, evaluation and offline tuning were excluded.

## The precommitted gate

Local commit `3ba11ada48002a32309d3fa73a789b5122c9a79d` fixed the protocol, code and development choices before the first test run. The frozen pair had to beat **every** comparator on held-out loss. Differences below are frozen minus comparator, with the three regimes averaged within seed first. Negative favors the frozen pair. The adjusted upper bound must be strictly negative for each contrast.

| Comparator | Mean difference | Marginal paired 95% interval | Adjusted one-sided upper bound | Frozen wins / 24 | Gate |
|---|---:|---:|---:|---:|---|
| Exact polar | −0.00028578 | [−0.00043250, −0.00011484] | −0.00009790 | 21 | Pass |
| NS5 | −0.00021620 | [−0.00038330, −0.00002319] | −0.00000287 | 21 | Pass, narrow |
| Online sketch | **+0.00134010** | **[+0.00104253, +0.00171670]** | **+0.00175613** | **0** | **Fail** |

The protocol uses 30,000 paired whole-seed bootstrap draws and a one-sided Bonferroni threshold of 1 − 0.05/3. These are approximate intervals over the synthetic seed distribution on this host. A post-hoc extension to one million draws left the NS5 upper bound just below zero (−0.00000054). Treat that comparison as borderline. The failure against the sketch is unambiguous and determines the verdict.

## What was frozen

We tuned four separate development seeds across the same three regimes. Each of the three rate families had 12 initial candidates and four refinements, for 576 development trajectories at the same cap. Selection used only final development validation loss on 2,048 separate examples per cell. Each family received one global selection. No test-dependent retuning, early stopping or checkpoint selection occurred.

| Arm | Frozen choice | Mean development loss |
|---|---|---:|
| Two rates | Leading quarter 0.0241897263, remaining modes 0.0120948631 | 3.31099353 |
| Exact polar | 0.0174187204 | 3.31107524 |
| Quintic NS5 | 0.0174187204 | 3.31095679 |

The exact rates are in the lock. The 2:1 pair was constant over all regimes, seeds and updates. Both scalar arms independently chose the same constant. The online control used the unchanged 02 implementation with 32 whole examples from the training batch, two tied tangents and coefficient cap 0.25. All arms used momentum 0.9. The online arm saw no validation inputs during training.

## Where the difference appeared

| Regime | Frozen pair | Exact polar | NS5 | Online sketch |
|---|---:|---:|---:|---:|
| Random rotation | 3.570547 | 3.570576 | 3.570521 | **3.570051** |
| Positive identity | 3.054396 | 3.054985 | 3.054939 | **3.051727** |
| Mixed signs | 3.301789 | 3.302028 | 3.301920 | **3.300934** |

| Completed budget | Frozen pair | Exact polar | NS5 | Online sketch |
|---|---:|---:|---:|---:|
| Initialization | 3.399814 | 3.399814 | 3.399814 | 3.399814 |
| 25% | 3.323530 | 3.327535 | 3.329699 | **3.312337** |
| 50% | 3.314605 | 3.314973 | 3.314629 | **3.308724** |
| 100% | 3.308910 | 3.309196 | 3.309127 | **3.307570** |
| Equal updates within cell | 3.309256 | 3.309620 | 3.309894 | **3.307571** |

At the common step count within each cell (32.49 on average), the frozen pair lost to the sketch by 0.00168517. The sketch's lead was largest early and narrowed toward the end. The positive-identity regime accounted for the largest final difference. These comparisons are descriptive.

## Interpretation

The 02 study used regime- and checkpoint-specific calibration, isolated one-step proposals, and a predicted reduction per second criterion. This study removed that calibration advantage and let trajectories diverge. Its terminal held-out result answers a different question. It cannot by itself identify which design change caused the reversal.

The online median head and tail coefficients across cells fell from **0.16208 and 0.07885** at the first update to **0.01618 and 0.00642** at half budget and **0.00437 and 0.00182** at the last retained update. These post-hoc diagnostics point to a missing control. A time-dependent decay schedule fitted on development data could capture some of the advantage without measuring current curvature. A comparison against that schedule would be needed to attribute the gain specifically to cross-visit estimation. This run establishes the online method's advantage over the constant schedules tested here.

The evidence covers short synthetic trajectories on one CPU host, four development seeds, and a fixed horizon. It gives no result for longer runs, native throughput, language-model validation or a change of distribution.

## Reproduction and audit

Use the archive layout or the repository at `research/dg-atg-rl/loop_muon03`. Keep the sibling `loop_muon02` folder with the original implementation and requirements. No models or external data are needed. The reference run used Python 3.12.10, NumPy 2.5.4 and one OpenBLAS thread on Windows. Use the pinned packages in [requirements.txt](../loop_muon02/requirements.txt).

From the 03 directory, check the ledger, regenerate the estimates, and optionally replay every retained update and held-out checkpoint using the saved step counts.

```text
python -m pytest -q -p no:cacheprovider test_trajectories.py ../loop_muon02/test_curvature.py
python audit.py receipts --check
python audit.py receipts --check --replay
```

A new timed experiment needs Windows for the thread cycle counter. Use an empty output directory. The scripts reject an existing log instead of silently replacing it.

```text
python trajectories.py tune rerun
python trajectories.py test rerun
python audit.py rerun
```

Remeasuring cycles can change the exact number of complete steps, development selection and outcomes. Replaying the saved counts isolates numerical reproducibility. The hash check normalizes CRLF to LF and covers the original trajectory code, inherited kernels, protocol and development receipts.

The [development lock](receipts/freeze.json) names the exact grids and chosen rates. The [coarse](receipts/coarse.jsonl) and [refinement](receipts/refine.jsonl) logs contain all 576 development endpoints. The [test log](receipts/test.jsonl) includes per-step timing, retained coefficients, cuts and losses. Its last timing sample is the discarded attempt and has no applied coefficient. The [paired CSV](receipts/endpoints.csv) exposes the common-step comparison and both retained and discarded costs. The [summary](receipts/summary.json) contains all gate statistics and descriptive subgroup contrasts.

Run `python diagnostics.py` in this directory for the additional descriptive count, median coefficient paths and one-million-draw sensitivity check. The frozen decision uses only `audit.py`.
