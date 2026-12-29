# Astra TGR-OMEGA-19 · Randomized curriculum profiles on Distillfall

**No mixture in the Ω-18 menu guarantees a tie against both ζ and linear.** Privately drawing one complete curriculum reduces the worst expected deficit from 14 to 11⅓ root-checkpoints on fold 0 and from 12 to 10.435 on fold 1. The optima are unique. Neither uses the optimized band profile. The same mixtures beat both references on the recorded exposure proxy when pooled, a much weaker claim than beating them on every allowed completion.

[Sharp bounds and proofs](THEORY.md) · [Game solver](../../experiments/tgr19_game.py) · [Schedule reconstruction](../../experiments/tgr19_bank.py) · [Study](../../experiments/tgr19.py) · [Tests](../../experiments/test_tgr19.py) · [Exact receipt](receipt.json)

## What the lottery buys

Each letter sets the profile at one active code length, in order 7, 8, 9, 10. Z denotes reciprocal ζ, L linear spacing, and B the [Ω-18 optimized cumulative band](../TGR-OMEGA-18/THEORY.md). Lengths 11 and 12 return neutral scores. A lottery draws once across complete four-wave plans. Nature knows the probabilities and chooses one admissible assignment of item credits before seeing the draw. We compare expected exposure to the **better** reference on those same labels. Each root counts once per cumulative checkpoint where at least one credited item has already appeared.

| Feasible choices | Fold 0 sharp margin | Fold 1 sharp margin |
|---|---:|---:|
| Best deterministic choice among all 81 | −14 | −12 |
| Mix ζ and linear only | −312/25 | −220/21 |
| Mix the 65 schedules using B at least once | −250/17 | −332/21 |
| Mix the 79 schedules excluding both pure references | −149/13 | −32/3 |
| Mix all 81 | **−34/3** | **−240/23** |

The full lottery improves on mixing the two references by 86/75 and 20/483 root-checkpoints respectively. The second improvement is only about 0.041. Excluding the pure references beats the reference-only lottery in the first fold and loses to it in the second.

| Menu | Fold 0 optimal draw | Fold 1 optimal draw |
|---|---|---|
| All | 2/3 ZLZL + 1/3 ZZZZ | 20/23 LLLZ + 3/23 LLLL |
| Alternatives | 7/13 ZLZL + 6/13 ZLZZ | 5/6 LLLZ + 1/6 LZLL |
| Band required | 10/17 LBLZ + 7/17 ZBZL | 13/21 ZBLL + 8/21 ZBLZ |

The probabilities are exact. If nature can set the labels **after** seeing the schedule, the best strategy is deterministic LLLZ on both folds. The full private-optimal lotteries themselves would then score −58/3 and −300/23 in the worst case. The distinction matters only if nature can condition credit assignments on the draw.

## Why a tie fails

Only 133 of 5,958 roots in fold 0 and 122 of 5,957 in fold 1 have even one item whose first exposure varies across the 81 schedules. The other roots can supply the residual class counts for **any** labeling of these active roots. All projected count restrictions therefore vanish. In this case a lottery guarantees a tie exactly when its expected exposure duration on **every item** matches or exceeds the longer of the two reference durations. A singleton positive tests necessity. Taking the maximum over positive items at a root proves sufficiency.

Two items per fold already refute this condition. Indices are zero-based in the pinned Ω-13 item order. Each displayed best reference duration is also the maximum among all 81.

| Fold | Item | ζ duration | Linear duration | Schedules attaining the maximum |
|---|---:|---:|---:|---:|
| 0 | 3120 | 2 | 1 | 1 |
| 0 | 3916 | 2 | 3 | 36 |
| 1 | 1299 | 2 | 3 | 27 |
| 1 | 8898 | 3 | 2 | 54 |

In each fold the two sets of maximizing schedules are disjoint. A lottery must place probability one on each set to meet both maxima. This contradiction proves strict loss even before solving for its size.

For the exact magnitudes the solver minimizes against each reference, sharing all labels across every possible draw. Two feasible assignments per game give matching upper bounds on the entire menu. The [proof note](THEORY.md#4-matching-two-column-bounds-on-distillfall) gives the tight payoff pairs and adversarial probabilities. Allowing nature to tailor labels to each row while keeping one comparator fixed happens to give the same optima here. The proof note gives a strict counterexample to treating that shortcut as a general rule.

## Held-out replay

We locked both lotteries for each menu using opposite-fold calibration. We then scored recorded credit and varied all unjoined labels jointly across schedules, holding recorded labels fixed. Each interval is sharp for its indicated comparator. Values below are expected root-checkpoints, summed over disjoint held-out roots. Divide by 47,660 for mean exposure. These sums describe two evaluation directions, with one draw per direction.

| Lottery | Recorded vs ζ | Paired range vs ζ | Recorded vs linear | Paired range vs linear |
|---|---:|---:|---:|---:|
| Full | +359/69 | [43/23, 26/3] | +290/69 | [8/3, 135/23] |
| Alternatives | +224/39 | [185/78, 131/13] | +185/39 | [305/78, 85/13] |
| Band required | +797/357 | [−421/357, 93/17] | +440/357 | [−767/357, 1585/357] |
| References only | +11/21 | [−1031/525, 1604/525] | −10/21 | [−1546/525, 1069/525] |

The full-menu recorded gains are about **0.0109 and 0.0088 percentage points**. Fold 1 alone still admits −3/23 against ζ and zero against linear under missing joins. The pooled gains are smaller than the +25 and +24 recorded for [Ω-18's absolute-exposure optimizer](../TGR-OMEGA-18/REPORT.md). Minimizing worst relative loss has a different objective. We keep that earlier candidate and both controls for comparison. These results do not establish neural gains or warrant a deployment change.

## Scope and reproducibility

We reused the [Ω-17 split and simultaneous 95% design](../TGR-OMEGA-17/THEORY.md#4-calibration-on-the-finite-ledger). It covers recorded class counts under the original random splitting design. All 908 tested counts satisfy the intervals. The sign obstruction comes from where the counts permit credit to fall. The split is familiar from prior studies. The bounds are sharp within each fixed fold's calibrated count model and the specified schedule menu. Other schedules, continuous profiles and adaptive within-run decisions are outside this search.

The [Distillfall source audit](../TGR-OMEGA-13/HANDOFF.md) covers the 53,946-record ledger and 12 Worker 1 exports. The available support contains 14,606 items from 19,405 admitted and the inherited dictionary contains 543 classes. All 162 ordered schedule hashes matched. Each draw satisfies all 15 skill floors, full rotation, within-half no-repeat and **2,048,000 supervised tokens** across four 512,000-token waves with 204,800 replay tokens each. Prompt costs vary and the receipt reports their expected differences. No GPU, model training, paid compute or Aleph changes.

Parent commit `d269a31fb34ec9108a6f608dd2538cfc86d53423`. Run from the TGR root with Python 3.12 and the standard library.

```sh
python -B experiments/tgr19.py --check
python -B -m unittest discover -s experiments -p "test_tgr19.py"
python -B experiments/tgr19_bank.py
```

The first command checks the compact membership file against every Ω-18 schedule digest and budget, reconstructs calibration, rechecks all pure margins and resolves the games. The tests also verify the stored certificates directly, exercise altered witnesses and compare 60 small games to exhaustive label enumeration. The third command rebuilds all schedules from the profiles. Add `--resolve ../omega13-sources` to it when the original exports are present.

The membership file stores one byte per item per schedule, in fold order then sorted profile order. Bits 0–3 indicate wave membership. The receipt's dual hit sets are hex-encoded bitmaps, item zero in the least significant bit of the first byte. Fractions are exact strings. Receipt SHA-256 with LF endings is `ac6c98d49f61f69b5b4046b3066600e3c2b2b4b9fb785c6765410cdde46db463`.
