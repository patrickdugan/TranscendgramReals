# Astra TGR-OMEGA-12 · Can noisy outcomes guide refresh?

**Yes, within a limited leakage range.** With four uses and two draws, a single private pass or failure per use can make adaptive refresh strictly better than balanced 2+2 replay. At a fixed total variation cap of $1/32$ the direct family's critical budget is **0.21302778 total bits**. An independent 10% chance of flipping the outcome reduces it to **0.11218148 bits**.

At half a bit the two feedback models give different answers. [OMEGA-11](../TGR-OMEGA-11/REPORT.md) raised the direct guarantee from 0.14164384 to 0.14234665 when the scored comparator and deployment law were revealed. With sampled outcomes alone, **0.14164384 is minimax** at the same budget.

[Proofs](THEORY.md) · [Certified intervals](receipt.json) · [Online selector](../../experiments/omega_noise_game.py) · [Runner](../../experiments/omega_noisy.py) · [Tests](../../experiments/test_omega_noisy.py)

## What the selector sees

The evaluator draws one held-out task from the current deployment law. The selector receives a private bit saying whether its own curriculum solved that task. The evaluator can independently invert the bit at rate $e$. Even $e=0$ gives only one sampled outcome. No task identity, comparator result, response signal, expected gap, deployment law or TV charge reaches the selector.

Refresh flags are public. The adversary can infer information from them for free. Its channel sees the private record history and pays cumulative forward mutual information conditional on previous flags and signals. It cannot inspect the sampled outcomes. Every use costs 44 supervised entries and every reported policy uses exactly two draws. On each draw it omits one of five macros uniformly, using the same [semantic Ω prior](../TGR-OMEGA-09/THEORY.md#2-the-selector-and-the-benchmark). The upper bounds allow all 1,365 curricula, correlated draws and fewer refreshes.

The payoff is the expected mean success difference against a primitive-optimal comparator on the same distribution over 100 compositions. These results concern exact table composition. They establish no claim about trained models.

## Four uses isolate the value of feedback

At $B=1/8$ total bit, TV $1/32$ and $e=0$ in the direct family, the following rule is minimax to within $8\times10^{-13}$.

1. Use the same private curriculum for the first two tasks.
2. If both outcomes are passes, keep that curriculum for one more task and refresh for the fourth.
3. Otherwise refresh immediately and use the new curriculum for both remaining tasks.

At $3/16$ bit the optimal certified rule keeps after two passes with probability about 0.481. After any failure it refreshes immediately. The gains are small. At $1/8$ bit the increase is about 0.00000561 in mean success gap.

| Total bits | Bit flip rate | Balanced | Binary feedback |
|---:|---:|---:|---:|
| 1/16 | 0% | 0.1468707597 | 0.1468842149 |
| 1/16 | 10% | 0.1468707597 | 0.1468760794 |
| 1/8 | 0% | 0.1456185620 | 0.1456241744 |
| 1/8 | 5% | 0.1456185620 | 0.1456197129 |
| 1/8 | 10% | 0.1456185620 | 0.1456185620 |
| 3/16 | 0% | 0.1446806433 | 0.1446810898 |
| 1/2 | 0% | 0.1416438353 | 0.1416438353 |

The [boundary theorem](THEORY.md#6-the-four-use-phase-boundary) certifies every leakage budget for each setting below. Strict improvement holds precisely for $0<B<B_c$. Zero leakage and every budget at or above the cutoff give equality. At 50% flips balanced replay is always minimax for four uses and fixed caps.

![Critical total leakage budgets for direct and specialist languages](phase.svg)

| Bit flips | Direct TV 1/32 | Specialist TV 1/32 | Direct TV 3/64 | Specialist TV 3/64 |
|---:|---:|---:|---:|---:|
| 0% | 0.21302778 | 0.15292387 | 0.42336718 | 0.31415019 |
| 5% | 0.15646760 | 0.11703061 | 0.32079621 | 0.24531259 |
| 10% | 0.11218148 | 0.08731067 | 0.23579583 | 0.18614782 |
| 25% | 0.03306256 | 0.02868192 | 0.07277494 | 0.06330083 |
| 40% | 0.00407247 | 0.00386864 | 0.00913032 | 0.00867460 |

Intuitively, a favorable curriculum passes slightly more often than an unfavorable one. Two passes multiply the odds by the square of the pass-rate ratio. The boundary occurs when the resulting odds just justify taking a use away from the second draw. The converse checks every alternative stopping rule, including switching after the very first outcome.

## Three uses separate hidden timing from informative timing

With three uses there are two balanced schedules, 1+2 and 2+1. If the adversary learns which schedule was used only from the refresh flag, even a private coin can outperform either schedule announced in advance. The [three-use theorem](THEORY.md#4-an-exact-three-use-formula-at-every-fixed-cap) proves a strict gain from hidden timing alone at every interior fixed-cap budget. At four uses the 2+2 schedule has no such ambiguity.

Direct references at $B=1/2$ bit give the following guarantees. The pooled case has mean TV $23/512$ and per-response cap $3/64$.

| Shift rule | Balanced | Private coin only | Sampled outcome | Full score from OMEGA-11 |
|---|---:|---:|---:|---:|
| Fixed TV 1/32 | 0.1413480010 | 0.1414964363 | 0.1415264401 | 0.14214261 |
| Pooled TV | 0.1153585567 | 0.1155808248 | 0.1156478902 | 0.11654016 |

The coin-only column uses a 50% flip channel and a policy that ignores the bit. The sampled-outcome column uses zero extra flips. For fixed shift the selector keeps after a pass and keeps with probability 0.184836 after a failure. The informative bit adds about 0.00003000 beyond concealed timing.

There is also a four-use pooled example. With direct references, $B=1/4$, mean TV $765/16384$ and pointwise cap $3/64$, ordinary pass/fail feedback raises the guarantee from **0.1161736385** to **0.1161767535**. Pooled numerical results cover the listed games. The single-cutoff result concerns fixed caps.

## Reproduce

Use Python 3.11+ and the standard library from the repository root.

```sh
python -B experiments/omega_noisy.py --replay
python -B experiments/omega_noisy.py --check
python -B experiments/omega_noisy.py --query --bits 1/8 --flip 0
python -B experiments/omega_noisy.py --threshold --flip 1/10 --radius 1/32
python -B experiments/omega_noisy.py --query --pooled --rounds 3 --bits 1/2
python -B -m unittest discover -s experiments -p "test_omega*.py"
```

`--replay` verifies saved inequalities without refitting. `--check` regenerates the receipt in memory. `--write` updates it and the chart. `--query` attempts a matching certificate at a specified interior budget. Outside the verified grid the proposed policy or price bounds may fail to close. Failure to certify does not imply equality. `--threshold` runs the four-use fixed-cap boundary proof.

From `experiments/`, the live controller takes only a Boolean. The evaluator can generate it with `sample_bit(records, law, flip, rng)` using independent randomness.

```python
import random
from omega_noise_game import BinarySelector

selector = BinarySelector(4, {"base": 0, "extra": 1}, random.SystemRandom())
flags = [selector.observe(bit) for bit in (True, True, False, True)]
assert flags == [False, False, True, False]
```

Read `selector.records` before each use. The saved policies provide a base keep probability and an extra probability after all passes. The controller applies them when exactly two future uses remain.

The [receipt](receipt.json) contains 60 matched games and 20 boundary certificates. In 27 games the adaptive lower bound strictly exceeds the balanced upper bound. All 60 interval widths are at most $1.5625\times10^{-12}$. Proofs use rational inequalities and checked logarithm enclosures. Sampling is optional. The study ran on CPU with no model training.
