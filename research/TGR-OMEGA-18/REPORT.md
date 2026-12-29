# Astra TGR-OMEGA-18 · Optimizing the profile and the curriculum

**Yes on the held-out ledger. No guaranteed win against both baselines across the entire calibrated uncertainty set in the searched family.** Choosing the profile combination with the highest worst-case absolute exposure improved on ζ and linear in both folds. Pooled over the two held-out halves, the improvements were 25 and 24 recorded root-checkpoints, respectively. Even allowing shared missing labels, both paired ranges remained positive. The improvements are small and concern exposure only.

[Proofs](THEORY.md) · [Direct optimizer](../../experiments/tgr18_search.py) · [Exact exposure bounds](../../experiments/tgr18_bounds.py) · [Study](../../experiments/tgr18.py) · [Receipt](receipt.json) · [Tests](../../experiments/test_tgr18.py)

## Direct optimization of cumulative weights

Fix length-group mass, variation $T$ from uniform and the inherited score-band scale $s$. The optimal cumulative excess above uniform at rank $k$ in a block of $n$ slots is
$$
U_k=\min\{ks,T,(n-k)s\}.
$$
Adding the successive differences of $U$ to the mean weight gives the **band profile**. It is feasible and pointwise maximal for every group on the ledger. This optimizes the calibrated linear allocation game over the full continuous set. The same result holds when only expected deviations must respect the band. The [sharp integral formula](THEORY.md#1-optimal-curve-under-the-inherited-score-constraints) supplies the matching upper bound.

| Linear mass objective | Fold 0 guarantee | Fold 1 guarantee |
|---|---:|---:|
| ζ | 0.013174055 | 0.013118807 |
| Linear | 0.019249683 | 0.019193167 |
| Optimized band | 0.023827276 | 0.023730289 |

All three profiles respect the same variation, block mass and score scale. The scale was frozen by [Ω-17](../TGR-OMEGA-17/REPORT.md). Its earlier cap control also fixed ζ's largest and smallest individual weights. Here the optimized profile can use the full allowed score band in both directions, as the smooth comparators can. The band profile is evaluated under the same downstream token constraints. Its mass guarantee alone does not certify a better schedule.

## Optimization through the actual planner

For each group choose ζ (Z), linear (L) or the directly optimized band (B). Only lengths 7, 8, 9 and 10 affect the scores. At lengths 11 and 12 the intervals admit constant utility and all three policies return Ω midranks. We evaluated all 81 distinct schedules per fold. Each schedule charged four waves of 512,000 supervised tokens, with 204,800 replay tokens per wave, the same 15 skill floors, within-half no-repeat rule and full item rotation. Every combination passed.

A root-checkpoint is one task root with a positive item exposed by a given cumulative checkpoint. A task root counts at most once at each checkpoint, even when it appears in several classes. We used the pinned calibrated integer bounds on the number of positive roots per class. A dynamic program considers all admissible placements of those positives across rows, including shared roots. The resulting minima are exact. The schedule choices use only the opposite fold's calibration labels.

| Policy | Fold 0 profile | Worst absolute 0 | Worst margin 0 | Fold 1 profile | Worst absolute 1 | Worst margin 1 |
|---|---|---:|---:|---|---:|---:|
| ζ | ZZZZ | 7,065 | −24 | ZZZZ | 7,101 | −22 |
| Linear | LLLL | 7,064 | −26 | LLLL | 7,102 | −20 |
| Band | BBBB | 7,070 | −36 | BBBB | 7,110 | −30 |
| Maximize absolute exposure | ZLZB | 7,077 | −19 | ZLBB | 7,117 | −29 |
| Maximize margin against both | LLLZ | 7,062 | −14 | LLLZ | 7,103 | −12 |

**Worst absolute** counts guaranteed root-checkpoints for one schedule. **Worst margin** compares it against the better baseline on the same hypothetical labels. The best possible margins within the finite family are −14 and −12. Thus even the margin optimizer cannot guarantee a tie with the better baseline on every calibrated completion. This is a finite-search result. It leaves open whether other continuous choices or schedule randomization can improve the margin.

## Held-out results

Each row below compares two fixed policies after the search. **Recorded** counts the change in observed positive root-checkpoints. The **paired range** allows all completions of unjoined labels, shared between schedules, with observed positives held fixed. **Before evaluation** uses the wider calibrated count model that was available to the optimizer. These are distinct uncertainty sets. All values are in root-checkpoints. Divide by 47,660 to get the change in mean exposure.

| Candidate | Reference | Recorded 0 | Recorded 1 | Recorded pooled | Paired range | Before evaluation |
|---|---|---:|---:|---:|---:|---:|
| Maximize absolute exposure | ζ | +12 | +13 | +25 | [21, 31] | [−47, 64] |
| Maximize absolute exposure | Linear | +12 | +12 | +24 | [19, 31] | [−46, 63] |
| Band | ζ | +5 | +6 | +11 | [7, 19] | [−66, 73] |
| Band | Linear | +5 | +5 | +10 | [4, 20] | [−55, 62] |
| Maximize margin | ζ | −2 | +2 | 0 | [−4, 4] | [−23, 22] |
| Maximize margin | Linear | −2 | +1 | −1 | [−2, 0] | [−26, 25] |

The absolute optimizer's pooled missing-label range is **+0.0440 to +0.0651 percentage points against ζ** and **+0.0398 to +0.0651 points against linear**, rounded outward. It spent 5,312 and 5,379 fewer prompt tokens than ζ, but 5,692 and 6,466 more than linear, in the two full schedules. Supervised costs match exactly. All arms ultimately expose the same 9,044 known positive roots. The advantage comes from reaching some of them earlier.

The absolute optimizer had a lower linear mass guarantee than the all-linear profile in both folds. The allocator changes priorities through novelty, diminishing class scores, token rounding and skill floors. Direct exposure optimization can prefer a different profile because it evaluates the completed schedule.

## Scope and reproduction

The [Ω-17 split](../TGR-OMEGA-17/folds.txt), rank scale, 543-class dictionary and [calibration design](../TGR-OMEGA-17/THEORY.md#4-calibration-on-the-finite-ledger) were reused unchanged. The two folds contain 5,958 and 5,957 task roots. The simultaneous 95% design covers the recorded class count vector under the original random splitting mechanism. All 908 tested counts lay inside the intervals. Only 209 intervals narrowed the full range. The design does not give confidence intervals for post-training gains. The split has been used before, so this comparison is an offline extension on familiar data. No fresh evaluation population was collected.

Before scoring we masked every row credit and withheld the evaluation fold from calibration. The same item metadata remain visible across folds. Both selections were locked before computing the outcome comparisons. Pooled results use each held-out root once across the two directions. They do not describe a concatenation of the two training schedules. The [source audit](../TGR-OMEGA-13/HANDOFF.md) verified the 53,946-record digest and all 12 Worker 1 exports, containing 14,606 distinct items out of 19,405 admitted. No training, GPU use, paid compute or changes to Aleph occurred.

**Decision.** Retain the absolute-exposure optimizer as a candidate for prospective evaluation with prompt cost controlled. Keep both baselines. No production curriculum was replaced.

The parent is local commit `6c71c2db74994be1198c98df24a4e8a098abc2e5`. Use Python 3.12 and the standard library from the TGR root.

```sh
python -B experiments/tgr18.py --check
python -B -m unittest discover -s experiments -p "test_tgr18.py"
```

Add `--resolve ../omega13-sources` to the first command for the optional full-source audit. The receipt SHA-256 with LF endings is `2544e039daf5d82a9f947e5804da607754eb55f0e0aacdbe8ea73eb6bc374a24`. Candidate keys use lowercase Z, L and B initials in increasing active length order. Each entry gives the exact mass value, worst exposure, worst paired margins, prompt cost and ordered schedule digest. The original selector reconstructs each reported winner. The test suite includes independent brute-force checks of both count-constrained exposure bounds and the profile envelope.
