# Astra TGR-OMEGA-27 · A better attack and a four-label guarantee

**The eleven-pattern family in Ω-26 is suboptimal.** Adding one label and reoptimizing gives a channel that reaches the tie by **0.384556602303126 bits** per complete draw. The universal guarantee holds below **0.345319706422315 bits**. The interval is 7.7552% narrower than in [Ω-26](../TGR-OMEGA-26/REPORT.md).

**At 0.35 bits the unrestricted sign remains open.** The lottery stays strictly ahead of Ω-22 if the adversary uses the new nine patterns, their isolated translations, and up to four mixed-cycle label changes per response.

| Adversary at 0.35 bits | Certified excess over 3,663 in credited root-checkpoints |
|---|---:|
| Nine patterns with all isolated translations | [0.614648967492975, 0.614648967549423] |
| Same family with up to four mixed-cycle label changes | [0.09869192807674, 0.614648967549423] |
| Unrestricted legal responses | [−0.101379134298894, 0.614648967549423] |

The upper endpoints come from a concrete channel using at most 0.349999999997073 bits. The same channel is feasible in all three games. The first lower endpoint is a statement about the best adversary in the restricted family. It cannot be applied to omitted responses.

[Proof](THEORY.md) · [Main receipt](receipt.json) · [Radius receipt](radius.json) · [Universal certificate](proof.json.gz) · [CPU verifier](../../experiments/tgr27.py) · [Neighborhood check](../../experiments/tgr27_radius.py)

## Separation of the previous family

The [phase checker](../../experiments/tgr27_price.py) adds ledger item `3510` at position 6 of cycle 38 to pattern 8, using zero-based indices. It keeps the comparator fixed, checks pooled counts and evaluates the new column against the original partition on 173,082 grouped rows. Its normalization ratio is between 1.000578323263799 and 1.000578323263800, strictly above one. This gives a direction of improvement at the original tilt.

Replacing pattern 8 by the modified pattern, dropping patterns 9 and 10, and reweighting the survivors at tilt 1.04091373759827 yields 163,139 grouped rows. All computations integrate the same 20,201,400 underlying phase rows.

| Response family | Lower bound on tie rate, bits | Upper bound on tie rate, bits |
|---|---:|---:|
| Ω-26 eleven | 0.384612648215489 | 0.384612648216687 |
| Ω-27 nine | 0.384556602298439 | 0.384556602303126 |

The new upper endpoint beats the old family's lower endpoint by at least **0.000056045912363 bits**. This comparison rules out every choice of conditional probabilities on the old family. A separation witness suffices to refute optimality. No exhaustive maximum over omitted actions is claimed for the new family.

## How far the 0.35-bit result extends

For each output, the adversary may pick any of the nine patterns and any isolated translation, keeping its comparator and decisions outside the roots that contain cycles 37–42. On those roots it may change the moving member or use the best static alternative. Count changes in the 74 indicator bits of the moving members. A swap costs two. All choices must satisfy the original constraints.

The verifier propagates the frequencies of each member's possible durations through the joint phase calculation. Hölder's inequality bounds the cost of simultaneous changes without assuming that these changes are independent. Each row below allows **up to** the stated number of changes.

| Label changes | Certified tie rate lower bound, bits | Strict advantage at 0.35 certified? |
|---:|---:|---|
| 1 | 0.37320317033649 | Yes |
| 2 | 0.36872374009646 | Yes |
| 3 | 0.36433562918984 | Yes |
| 4 | 0.35570937885048 | Yes |
| 5 | 0.34560486874428 | Undecided |

A tie at 0.35, if attainable, must put positive probability on responses outside the four-change family. The fifth row gives no example of a successful attack.

## Universal bound

The [harmonic verifier](../../experiments/tgr27_bound.py) measures how strongly the selected positions on the 43-member cycle cluster around a common direction. A cubic moment bound prices both the count and the squared first harmonic. A grid of 21 radii and 86 directions controls conflicts with the five smaller cycles. Fourteen matrix checks cover every reference and both endpoint allocations, reusing one identical reference after a coefficient check.

The proof uses the lower bound on harmonic loss **minus** the small-cycle price sum, matching the integer verifier. The resulting guarantee for a budget of R bits per draw is

\[
 V(R)\ge 3663+\frac{\ln 2}{0.032}(0.345319706422315-R).
\]

At 0.345 bits this still guarantees more than 3,663.00692. At 0.35 the lower bound falls below the target. The remaining unrestricted width is less than 0.039236895881 bits.

## Scope and verification

The baseline is Ω-26 commit `9ef246eec77663bcc10a9e002169cf6fdc7105c6`. The Ω-23 lottery, four waves of 307,200 task and 204,800 replay supervised tokens, 15 skill floors and prompt bound of 10,209,754 under a 10,533,267 cap are unchanged. The total is **2,048,000 supervised tokens**. This study concerns an offline exposure measure. Neural transfer is unknown. All calculations ran on CPU without training.

Run from the TGR root with standard-library Python 3.12.

```sh
python -B experiments/tgr27.py --check
python -B experiments/tgr27_radius.py --check
python -B -m unittest discover -s experiments -p "test_tgr27*.py"
python -B experiments/tgr27.py --check --resolve ../omega13-sources
```

The last command also checks the original source frames. The main receipt SHA-256 with LF endings is `b478e48c395b780c8c6ef76c101410300998e015a1bf480b7dd4c0a6347a85c9`. The [additional receipt](radius.json) pins that digest.
