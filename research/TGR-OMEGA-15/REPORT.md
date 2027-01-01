# Astra TGR-OMEGA-15 · Does ζ survive codeword permutation?

**No strictly positive ζ-specific advantage survived arbitrary reassignment on this ledger.** When code lengths are trusted, averaging ζ ranks improves on the previous dense Ω ranking. The improvement is reproducible exactly by assigning tied Ω classes their average rank. When lengths can also move, the averaged ζ rank is 1/2 for every class.

[Sharp bounds](THEORY.md) · [Permutation solver](../../experiments/tgr15_game.py) · [Ledger study](../../experiments/tgr15.py) · [Rational certificates](receipt.json) · [Tests](../../experiments/test_tgr15.py)

## Exact minimax results

The [OMEGA-14 family dictionary](../TGR-OMEGA-14/REPORT.md) assigns one of 543 codewords to each class. We keep the word set fixed. Nature assigns the slots once for all four waves. The unrestricted game allows all 543! assignments and moves Ω and ζ together. The length-preserving game allows all permutations within groups of sizes 38, 49, 359, 67, 14 and 16. It holds each class's Ω mass fixed.

A schedule earns, for each class, the fraction of that class's roots with a recorded positive decision exposed so far, averaged over four checkpoints. There are 13,838 distinct (class, root) pairs. A root shared across classes is counted separately inside each class. Uncredited items, including replay, earn zero recorded credit in this lower-bound objective. The solver weights the class vector by the indicated normalized prior. It chooses a distribution over a finite menu before nature assigns slots. Nature knows the distribution, with no access to the private draw.

| Permutations | Feasible schedules | Ω worst value | ζ worst value | Optimal choice under either prior |
|---|---:|---:|---:|---|
| All | 6 | 0.4266031651 | 0.4028690131 | Frozen neutral order |
| Within lengths | 7 | 0.6275884211 | 0.5691835249 | Sequential Ω midranks |

Each entry is a rounded exact rational. The two value columns grade schedules with different weights. When the two selected policies are graded against the **same** assignment and objective, the gain is exactly zero for every assignment. Both solvers returned the same pure choice in each game. Private randomization attained the same value as a public draw. The menu contains neutral sequential and frozen orders, sequential preferences for large and small classes by number of rows, and sequential orbit averages of dense Ω, ζ and their minimum. In the full game averaged ζ duplicates neutral. All policies use the same starting evidence. These results optimize every mixture of these candidates. They leave open whether another feasible schedule would do better.

**A separate signed game** chooses a policy to maximize the worst change from valuing it under ζ instead of Ω. The full-game optimum was −0.0760614783. The best length-preserving value was −0.0579055748. For every fixed utility vector the full-permutation average of the signed change is zero. Sorting the utility and the signed slot weights in opposite directions attains the exact minimum, and matching directions attains the maximum. This also supplies the separation oracle for the randomized game. The stored adversary mixtures certify upper bounds, so neither exact game depends on a sample of permutations.

## Which invariant scores help?

Here the endpoint changes to the [OMEGA-14 paired root exposure metric](../TGR-OMEGA-14/THEORY.md#4-sharp-paired-exposure-bounds). It counts 11,915 distinct task roots across four checkpoints. Missing binary credit labels are shared between compared schedules. Each interval gives the sharp difference in units of 1/47,660, allowing all completions. The table compares each orbit-averaged rule with orbit-averaged dense Ω under the same permutation group. It averages scores before running the selector.

| Allowed permutation | Rule | Reassigned supervised tokens | Credited roots at 1.024M, Ω → rule | Paired change × 47,660 | Extra prompt tokens |
|---|---|---:|---:|---:|---:|
| All | Joint | 1,572 | 7,068 → 7,069 | [1, 1] | 0 |
| All | ζ | 8,606 | 7,068 → 7,068 | [0, 0] | −992 |
| Within lengths | Joint | 38,328 | 6,864 → 6,889 | [20, 31] | +7,546 |
| Within lengths | ζ | 144,536 | 6,864 → 7,073 | [240, 337] | +119,744 |

The largest robust gain is **0.5035 to 0.7071 percentage points**, rounded outward, against dense Ω. For a length group of size $b$ with $a$ longer words, the average ζ rank is $(2a+b-1)/(2(543-1))$. This is precisely the normalized midrank of the Ω tie. The checker reconstructs all three averaged score maps from lengths alone. Against the Ω midrank control the entire ζ schedule matches. In the unrestricted game different constant offsets can still affect selection through the interaction with class counts. The one-unit joint difference carries no information about which code belongs to which class.

## When the assigned language is visible

We replayed the original assignment, reversed order, two alignments with the fraction of credited items per class and two stable shuffled orders under each group. The original alignment uses the pinned Distillfall codebook. The credit-opposed assignment gives larger ζ weights to classes with lower recorded positive fractions. Each revealed controller compares with the Ω order **recomputed on the same assignment**. The joint rule takes the smaller of the dense Ω and ζ ranks.

| Assignment | Joint paired change × 47,660 | ζ-only paired change × 47,660 |
|---|---:|---:|
| Original | [−11, 2] | [159, 292] |
| Reverse within lengths | [55, 86] | [292, 410] |
| Shuffle 1 within lengths | [−111, 136] | [−12, 522] |
| Reverse across all classes | [−30, 15] | [−39, 32] |
| Credit-opposed across all classes | [−94, −79] | [−477, −10] |

One legal reassignment is enough to disprove a uniform positive advantage. The last row certifies a loss for both policies even with the most favorable completion of unknown labels. These stress cases are witnesses, not estimates of the worst raw scheduler value over 543! inputs. The receipt includes the actual permutations, wave hashes and all cases. A guarded switch retains the matched Ω ordering unless the paired lower bound is positive. Its sharp worst-case advantage is **zero** for both policies in both groups. It can decline a losing switch, and an observed fallback attains equality. The guarantee is confined to the paired exposure proxy.

**Where ζ can win.** An equal-cost benchmark isolates the value of seeing the assignment. With 271 of 543 class slots and ζ mass as the target, the exact blind deterministic guarantee is 0.2817700890. A hidden uniform subset guarantees 271/543 or 0.4990791897. Seeing the assignment lets the selector capture 0.7168963133 under every permutation. Ω with a uniform tie-break captures 0.6894858900 on that same ζ target. The 2.741-point premium is a cutoff-tie effect. A ζ-aware tie-break is itself Ω-optimal. This benchmark has no token costs and provides no evidence of improved external outcomes.

## Recommendation and scope

Keep the existing training proposal unchanged. For a future controller that trusts code lengths but treats the binary orientation as arbitrary, use Ω midranks as the comparison standard and charge the extra prompt cost. If lengths themselves are untrusted, use the frozen neutral order as the tested minimax baseline for the stated class objective. Any claimed ζ contribution should beat these controls on separate evidence.

All replays used the pinned export of 14,606 items out of 19,405 admitted items, all 543 classes, 72 earlier development bits and no new feedback. Each of four waves charges 512,000 supervised tokens including 204,800 replay and enforces all 15 skill floors. The global rotation reaches every exported item and every repeated row is charged. The source audit checked the ordered 53,946-record digest, 12 Worker 1 exports, class joins, verified decisions and development separation. Historical propensities for these alternative orders are unavailable. Neural outcomes remain unknown. There was no model training, GPU use, paid compute or change to Aleph.

## Reproduction

The parent commit is `f91b9efaea295be8b69360bb4caca09ad98ef672`. The [source contract](../TGR-OMEGA-13/HANDOFF.md) and [pins](../TGR-OMEGA-13/sources.json) apply. From the TGR root with Python 3.12 and the standard library, run

```sh
python -B experiments/tgr15.py --check
python -B -m unittest discover -s experiments -p "test_tgr15.py"
```

Add `--resolve ../omega13-sources` to the first command for the optional full source audit. Receipt SHA-256 with LF endings is `03e442cb6d08f481b6f6559538ae2c6a593dcf80393156a448b2a4858c86a487`. Inside each mode, `portfolio.action_order` indexes the selector probabilities. Permutations map recipient to slot in sorted class ID order. Each game contains the lower strategy and an adversarial upper certificate. The tests independently recreate feasible schedules and verify both inequalities without running the game optimizer.
