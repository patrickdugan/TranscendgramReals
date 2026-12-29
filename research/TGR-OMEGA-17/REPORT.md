# Astra TGR-OMEGA-17 · Does reciprocal spacing have a minimax advantage?

**No universal advantage.** For two weight sequences, the one with the greater cumulative excess over uniform at every rank guarantees at least as much on every payoff box. The pinned ζ curve crosses the linear, geometric and rank-reciprocal curves. Each can beat ζ and lose to it. An explicit upper envelope dominates ζ even after matching mass, total variation, largest and smallest weights, and one peak index.

**On the pinned ledger**, linear spacing had the highest guaranteed gain of the six tested shapes on both held-out folds. In the actual four-wave replay, ζ and linear both improved on Ω midranks in the pooled paired comparison. Their direct difference included zero. Neither the theorem nor this offline result justifies a ζ-specific training claim.

[Proof and sharpness](THEORY.md) · [Solver](../../experiments/tgr17_game.py) · [Calibration](../../experiments/tgr17_calibration.py) · [Experiment](../../experiments/tgr17.py) · [Exact receipt](receipt.json) · [Tests](../../experiments/test_tgr17.py)

## Sharp comparison

Within a length group, sort the weights decreasingly. Let $D_k$ denote the total of the first $k$ weights minus $k$ times the group mean. Define $E$ analogously for a competitor. With payoff intervals $[l_i,h_i]$ and $a(s),b(s)$ the counts of lower and upper endpoints strictly above $s$, the exact private minimax gain over uniform is
$$
V_D=\int_0^1\min(D_{a(s)},D_{b(s)})\,ds.
$$
The greatest possible signed advantage of $D$ over $E$ is $\max_k(D_k-E_k)$. A binary utility with that many ones attains it. Under a common calibration radius $e$ around scores in $[0,1]$, multiply this advantage by $\max(0,1-2e)$. No assumption that interval widths are equal is needed for the integral.

| Competitor | Maximum ζ advantage | Maximum competitor advantage |
|---|---:|---:|
| Linear | 0.0115340167 | 0.0135887386 |
| Geometric | 0.0099543215 | 0.0108824151 |
| Rank reciprocal | 0.0092707950 | 0.0106410870 |
| Chord | 0.0158600536 | 0 |
| Cap | 0 | 0.0144023228 |

These are sharp maxima over boxes for the six independent length groups combined. The cap and chord are the upper and lower cumulative curves when the ζ endpoints, peak index and total variation are fixed. They permit ties. Mixing ζ with the cap in any strictly intermediate proportion gives a strictly decreasing positive competitor which still weakly dominates ζ and improves strictly on some boxes.

## Matched design and calibration

We froze the [OMEGA-16](../TGR-OMEGA-16/REPORT.md) family dictionary of 543 semantic classes and retained the Ω mass of each length group. For length $L$, ζ uses the reciprocals of the actual binary integers $2^L+\mathrm{value}(w)$. At zero-based rank $j$ among $n$ slots the smooth alternatives use $n-j$, $((n-1)/n)^j$ and $n/(n+j)$. Each is centered, scaled to the same variation from uniform as ζ and given back the same mean. All six tested weight vectors are positive. Matching total variation alone does not match the largest individual weight.

**Calibration target.** The new target is the fraction of held-out roots in a semantic class with a recorded positive decision in that class. A missing join contributes zero to this record indicator. It remains unknown in the separate missing-label analysis. The earlier development and primitive scores are retained only as sensitivity checks. Their assumed 1/8-radius ζ game values reproduce Ω-16 exactly.

A single simple random split without replacement was drawn with Python's system randomness and [pinned](folds.txt) before evaluating any Ω-17 schedule. Each task root belongs to one fold across all classes. In each direction the other fold alone supplies calibration labels. Public metadata and class membership are available across the fixed population. The scheduler sees no item credit labels or development history. It can select from the whole training export. Only held-out roots count in that direction's comparison.

We inverted exact hypergeometric tails for the held-out class rates. The per-tail allowance of 1/40,480 gives at least 95% simultaneous coverage over two directions and 506 task classes under the random split design. No independence across classes is required. Replay classes and groups without held-out examples get the full interval. The selected policy assigns them zero deviation.

| Evaluation fold | Task roots | Classes tested | Intervals narrower than [0, 1] | Misses |
|---|---:|---:|---:|---:|
| 0 | 5,958 | 457 | 105 | 0 |
| 1 | 5,957 | 451 | 104 | 0 |

Only 209 of 908 tested intervals were informative. This limits the guarantee. The design applies to the pinned finite population and its recorded joins. It does not calibrate neural learning, missing true utility or future tasks.

## Guaranteed and realized linear gains

The controller chooses a private mixture over within-length assignments. Nature sees that mixture and selects payoffs within the calibrated intervals. We report improvement over uniform within each length, in normalized class-mass units. The realized columns substitute the actual held-out recorded-credit rates, using the policy chosen before evaluation.

| Spacing | Guaranteed 0 | Guaranteed 1 | Realized 0 | Realized 1 |
|---|---:|---:|---:|---:|
| ζ | 0.013174055 | 0.013118807 | 0.022177250 | 0.021187909 |
| Linear | 0.019249683 | 0.019193167 | 0.029413182 | 0.029413182 |
| Geometric | 0.018161180 | 0.018069256 | 0.028903723 | 0.028049656 |
| Rank reciprocal | 0.017755898 | 0.017659459 | 0.028464260 | 0.027282511 |
| Chord | 0.012368235 | 0.012326388 | 0.020588656 | 0.019603657 |
| Cap | 0.013603789 | 0.013550751 | 0.023244652 | 0.022168999 |

With only group mass and variation fixed, the sharp attainable value ranges over all nonnegative decreasing shapes are [0.00772352, 0.02906683] and [0.00755403, 0.02897359], rounded outward. These limits allow more extreme individual weights. The cap in the table is optimal under the additional endpoint constraints. Linear spacing is the best of the scheduled shapes on these boxes, with no claim of being optimal over all sequences.

## Budgeted replay

All arms use four 512,000-supervised-token waves with 204,800 replay tokens each, 15 skill floors and the inherited selection and integer repair rules. In each length group we multiply expected deviations by the same scale for all six arms, preserving zero mean and keeping the scores in the Ω midrank band. Specifically, divide by the largest absolute raw deviation across the six profiles in that group, multiply by the half-width of its rank band and add the group midrank. This preserves differences in how much the optimal policies shrink. The score transformation and nonlinear scheduling do not inherit the linear minimax ordering.

For each root, count cumulative checkpoints with at least one positive decision exposed. Pool its contribution only from its evaluation fold. The unit below is **1/47,660** of average exposure (11,915 task roots times four checkpoints). Recorded change counts known joins only. The [paired ranges](../TGR-OMEGA-14/THEORY.md#4-sharp-paired-exposure-bounds) allow every completion of missing credit labels shared between the two fixed schedules. They are exact identification bounds, separate from the calibration coverage guarantee.

| Rule | Recorded change vs Ω midranks | Paired vs Ω midranks | Paired vs ζ |
|---|---:|---:|---:|
| ζ | +30 | [3, 47] | [0, 0] |
| Linear | +31 | [3, 49] | [−4, 6] |
| Geometric | +11 | [−15, 30] | [−19, −16] |
| Rank reciprocal | +10 | [−16, 29] | [−20, −17] |
| Chord | +18 | [−111, 137] | [−116, 92] |
| Cap | +26 | [0, 43] | [−6, −1] |

ζ improved on Ω midranks by 0.0062 to 0.0987 percentage points, rounded outward. Its fold-specific intervals were [−6, 13] and [9, 34] in checkpoint units. The positive pooled bound does not imply a gain on every split. Linear used 11,004 and 11,845 fewer prompt tokens than ζ on the respective full schedules at identical supervised cost. These are two evaluation directions, not one concatenated curriculum.

The cap illustrates why the endpoints must stay separate. It has a stronger mass-game guarantee than ζ but a lower pooled exposure score. ζ also beat geometric and rank-reciprocal weighting on the schedule metric, despite lower mass guarantees. The ledger supports neither a universal ζ advantage nor the conclusion that one smooth shape always wins.

## Decision and reproduction

Keep the existing training proposal unchanged. Preserve Ω midranks and matched linear spacing as baselines. The two-fold result is a finite offline qualification. There were no new model outputs, paid compute, training, GPU use or changes to Aleph.

Parent commit `c80a9b67b288e0562d70c9fc28e02050ce35683b` supplies the [source pins](../TGR-OMEGA-13/sources.json) and [reconstruction contract](../TGR-OMEGA-13/HANDOFF.md). The audit checked the 53,946-record digest and all 12 Worker 1 exports. Their 14,606 distinct items cover 543 classes out of the original 19,405 admitted items. The study is conditional on the exported union.

From the TGR root with Python 3.12 and the standard library, run

```sh
python -B experiments/tgr17.py --check
python -B -m unittest discover -s experiments -p "test_tgr17.py"
```

Add `--resolve ../omega13-sources` to the first command for the authorized full-source audit. The receipt SHA-256 with LF endings is `c0bd17a35be5de52a16c08c3fa4cfcb4a6bc87d2be6914930b5f6d144ce502df`. Its calibration tuples contain population count, calibration count, observed positives and lower and upper remaining counts. Each split bit indexes a sorted task-root key. Each solver result records the dual clipping level, used deviation mass and value. The replay checks the feasible lower policy and upper certificate in exact arithmetic. The tests also compare small games with full enumeration and verify finite-sampling coverage.
