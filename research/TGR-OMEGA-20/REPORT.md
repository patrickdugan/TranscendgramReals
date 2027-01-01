# Astra TGR-OMEGA-20 · Direct minimax curriculum scheduling

**Yes. A deterministic assignment of items to waves attains the global minimax ceiling on each Distillfall fold.** The worst gains against the better of ζ and linear are **+2,748** and **+2,709** root-checkpoints. Randomization cannot improve either guarantee. The [Ω-19 obstruction](../TGR-OMEGA-19/REPORT.md) arose from restricting choices to the 81 profile-generated schedules.

[Proofs](THEORY.md) · [Schedule constructor](../../experiments/tgr20_schedule.py) · [Bounds](../../experiments/tgr20_bounds.py) · [Study](../../experiments/tgr20.py) · [Exact receipt](receipt.json) · [Three schedules](schedules.json.gz) · [Tests](../../experiments/test_tgr20.py)

## Exact comparison

One root-checkpoint means that at least one credited task item for a root has appeared by one of the four cumulative checkpoints. Each schedule and both references face one shared assignment of item flags satisfying the Ω-17 calibrated class counts. Each table entry is a **worst difference** in root-checkpoints. Nature chooses the better reference on the same flags.

| Policy | Fold 0 | Fold 1 |
|---|---:|---:|
| Best deterministic Ω-18 profile | −14 | −12 |
| Best private lottery over Ω-19's 81 profiles | −34/3 | −240/23 |
| One schedule using costs and skill floors, independent of the split | +612 | +577 |
| Direct schedule against ζ | +2,748 | +2,711 |
| Direct schedule against linear | +2,753 | +2,709 |
| **Direct schedule against both** | **+2,748** | **+2,709** |
| **Upper bound for every feasible lottery** | **+2,748** | **+2,709** |

The cost control uses the same task order rule on both folds, without reference task scores, flags, class calibration or knowledge of which roots are scored. It uses fixed replay, favors low supervised cost for unseen items and low prompt cost per supervised token for repeats. It exceeds the reference prompt totals by 37,040–51,746. Both direct solutions use fewer prompt tokens than both references. This control shows that even a simple change in ordering can reverse the sign.

## How the ceiling was attained

Imagine reaching every positive root in wave one. On any label assignment, no feasible schedule can expose more credited roots at any checkpoint. Minimizing this ideal advantage over calibrated labels gives the ceiling. The receipt includes feasible assignments attaining it against each reference.

For classes whose roots carry no other class, sort the delays of each root's earliest reference item. The calibrated minimum number of positive roots determines how many of these delays nature must pay. Turning the last required delay into a deadline for each item lets us collect the entire guaranteed gain without moving every potentially credited item to wave one. For shared classes, the receipt verifies that nature can meet its counts using roots already exposed in the first reference wave. Matching both references item by item on those roots suffices.

The [deadline construction](THEORY.md#3-turning-the-ceiling-into-deadlines) required 254,054 and 266,331 task tokens by wave one, within the 307,200 available. The constructor filled remaining slots under the skill and rotation constraints. A separate count dynamic program found the same minima as the upper certificates. We have a global proof for these instances even though the packing algorithm can fail on other instances.

| Fold | Ω-19 conflict item | Best reference duration | Direct duration |
|---|---:|---:|---:|
| 0 | 3120 | 2 | 2 |
| 0 | 3916 | 3 | 3 |
| 1 | 1299 | 3 | 3 |
| 1 | 8898 | 3 | 4 |

Every evaluation item appears at least as early as in either reference. This alone certifies nonnegative exposure gain even without the calibrated counts. Positive lower counts force the strict improvement. Ω-19 could absorb all necessary positives on roots unchanged across its menu. Changing the available schedules changes which roots remain unchanged.

## Cost and displacement

**The two optima are fold-specific.** The constructor knows which roots count toward the objective. It uses only opposite-fold calibration labels. On the rest of the ledger it delays 1,551–1,737 items relative to the corresponding baseline. The following stress test charges every other root its worst possible loss under arbitrary labels, holding the fitted policies and evaluated count box fixed. The resulting full-support floors are sharp for these fixed schedules. We did not optimize that enlarged objective.

| Plan | Reference | Scored floor | Worst other roots | Full floor | Recorded full gain | Full paired range | Prompt change |
|---|---|---:|---:|---:|---:|---:|---:|
| Fold 0 | ζ | 2,748 | −1,594 | **1,154** | 2,758 | [2,390, 2,852] | −488,283 |
| Fold 0 | Linear | 2,753 | −1,589 | **1,164** | 2,756 | [2,390, 2,849] | −477,279 |
| Fold 1 | ζ | 2,711 | −1,773 | **938** | 2,540 | [2,196, 2,634] | −486,247 |
| Fold 1 | Linear | 2,709 | −1,775 | **934** | 2,542 | [2,198, 2,635] | −474,402 |

The other roots contributed recorded losses of 738–927 root-checkpoints. Their labels informed calibration, so full-support results are descriptive. The common cost schedule has higher recorded full-support gains of 3,321–3,325, but its enlarged worst-case floors range from −583 to −542. The task objective and the preferred deployment policy can diverge.

## Replay after locking

We fixed the schedules before scoring recorded joins. For the paired ranges, recorded flags are fixed and unknown joins may vary jointly across both arms. Each interval is sharp for its comparator. This uncertainty differs from the calibrated class counts used during optimization.

| Policy | Reference | Recorded fold 0 | Recorded fold 1 | Pooled | Pooled paired range |
|---|---|---:|---:|---:|---:|
| Direct | ζ | 3,496 | 3,467 | 6,963 | [6,909, 7,058] |
| Direct | Linear | 3,496 | 3,466 | 6,962 | [6,908, 7,057] |
| Cost | ζ | 1,670 | 1,653 | 3,323 | [2,528, 5,302] |
| Cost | Linear | 1,670 | 1,652 | 3,322 | [2,529, 5,299] |

Pooled gains use each root in its evaluation direction once. The denominator is 47,660 root-checkpoints. For the direct policy the roughly 14.61 percentage point change combines **two distinct decisions**. A single run cannot be credited with their sum. All plans reach the same items by wave four. The metric rewards earlier coverage and cannot establish better neural transfer. This is a reused finite ledger and split. No production plan was changed.

## Verification and reproduction

The [source audit](../TGR-OMEGA-13/HANDOFF.md) checked the logical ledger, all 12 worker exports, development exclusions and credit joins. The study uses 14,606 available items of 19,405 admitted, 11,915 task roots and the original 543-class dictionary. The [Ω-17 split](../TGR-OMEGA-17/folds.txt) and simultaneous 95% finite-population design are unchanged. All 908 checked class counts satisfy the intervals. Coverage concerns recorded class counts under the original splitting mechanism.

Each of four waves has 307,200 task and 204,800 replay supervised tokens. Every schedule charges 2,048,000 supervised tokens, uses the same replay items in each wave, meets all 15 floors, rotates every item and avoids repeats within each two-wave half. The exact optima therefore persist even with fixed replay and a prompt cap equal to the cheaper reference on each fold. All work used CPU and the standard library. No training, GPU use or Aleph changes.

Parent commit `4b54ec7ea8c4d35ed37a88b3951168c251c44d69`. From the TGR root using Python 3.12, run

```sh
python -B experiments/tgr20.py --check
python -B -m unittest discover -s experiments -p "test_tgr20.py"
```

Add `--resolve ../omega13-sources` to the first command for the original-source audit. The compressed JSON schedule file stores four ordered lists of zero-based Ω-13 support indices under each of `waves.0`, `waves.1` and `waves.cost`. The support hash pins their interpretation. The receipt stores the ideal and actual minimizing label sets in Ω-19's item bitmaps. Reference keys `zzzz` and `llll` mean ζ and linear respectively.

Receipt SHA-256 with LF endings is `e678125e7426cb92cba6507a1019cbb300fda844f15abe351f3711511f7117ba`. The uncompressed schedule SHA-256 is `23a1088fa62f0ab5d081a120a81521abaed9060191bb9410fb2edc9b014c06e7`.
