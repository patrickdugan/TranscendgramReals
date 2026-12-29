# Astra TGR-OMEGA-09 · How much does one bit of leakage cost?

**An adversary that chooses what to reveal can reverse a positive transfer guarantee at the same information budget.** Consider the specialist 8:1 and 16:1 references with ±1-bit edits. Teach four of five macros by omitting one uniformly. Seeing two randomly sampled records leaves three equally likely omissions. This costs $\log_2(5/3)\approx0.737$ bits under that policy.

| TV shift | Two sampled records | Worst channel at the same bit budget |
|---|---:|---:|
| 1/64 | +0.04375000 | +0.03551367 |
| 7/200 | +0.00500000 | −0.00033467 |

At TV $7/200$ **no randomized semantic Ω selector can guarantee a positive gap** against the allowed channels. The uniform omission policy remains minimax. What changes is the adversary's power to concentrate information on the most useful decisions.

[Theorems and proofs](THEORY.md) · [Certificate receipt](receipt.json) · [CPU runner](../../experiments/omega_leakage.py) · [Channel sampler](../../experiments/omega_channel.py) · [Structural checks](../../experiments/omega_leakage_proof.py) · [Information solver](../../experiments/omega_rate.py) · [Tests](../../experiments/test_omega_leakage.py)

## Experiment

[OMEGA-08](../TGR-OMEGA-08/REPORT.md) fixed the disclosure mechanism. Here the selector publicly commits to its policy $\pi$. Nature chooses any channel $K(y\mid A)$ with mutual information $I_\pi(A;Y)\le R$ bits about the selected record set $A$. The draw is private. After the signal, nature may choose both a primitive-coverage optimum and a deployment law. The gap is the expected difference in success on the **same** deployment. The bit limit is an average, so individual signals may be very informative.

The [finite task panel](../../experiments/omega_grammar.py) has 100 distinct held-out compositions on 11 tiles. Each $C_i$ composes two primitive swaps $L_i,R_i$ in column $i$. A primitive continues in the same row of a different column. A macro continues in another column with a macro with probability $3/4$, otherwise with a uniformly chosen primitive side. A test succeeds only if concatenation of demonstrated tables recovers every output. No model is trained.

A specialist source weights a macro 8 or 16 times as much as a primitive. Direct also allows 4:1. Edits act independently on each of the 15 semantic prefix lengths. Extension allows 0 or +1 bit, and ±1 allows −1, 0 or +1. Nature mixes the normalized task laws of allowed recodings, then shifts probability mass by up to total variation $\rho$. Each signal has its own TV constraint. The information budget covers the signal alone, with no additional observation of the draw.

## Optimal selectors

One public semantic prior supports both layouts for all five tested families, all leakage budgets and $0\le\rho\le3/64$. Give each macro weight 3, the two primitives in column 0 weight 2 each, and each other primitive weight 1. The [prefix compiler](../../experiments/omega_reference.py) realizes raw mass $27/32$. Complete subtrees keep each class's mass fixed as equivalent implementations change.

* **Individual records.** Select four macros, omitting one uniformly. All five choices maximize covered semantic mass and each uses 44 supervised entries. The selector controls tie-breaking. The matching adversary bound covers all 1,365 possible curricula.
* **Ring records.** Always choose records $(0,6,8)$. These supply $L_0,R_0$ and the two edges $(C_1,C_2)$ and $(C_3,C_4)$ for 66 entries. All five macros are composable. The optimal value is independent of leakage throughout the certified TV range.

The proof allows nature to optimize for the actual policy. It also constructs a channel that respects the bit budget **simultaneously for every input distribution**. Thus imposing the same budget on channel capacity gives exactly the same values for these experiments.

## Leakage and the first tie

The first tie is the smallest TV radius at which the best worst-case expected gap reaches zero. Strict advantage holds below that radius. At one bit it occurs near **0.03201933** for specialist ±1 and **0.03692957** for direct extension. Their private cutoffs coincide at $3/64$.

![First tie versus mutual information for specialist edits and direct extension](first-tie.svg)

Markers show certified thresholds. Lines connect the sampled budgets. The first three pairs of markers overlap at this scale.

| Bits | Specialist ±1 gap at TV 1/64 | First tie | Direct extension gap at TV 1/64 | First tie |
|---:|---:|---:|---:|---:|
| 0 | 0.05000000 | 0.04687500 | 0.05000000 | 0.04687500 |
| 1/32 | 0.04843538 | 0.04441703 | 0.04843538 | 0.04441703 |
| 1/8 | 0.04666475 | 0.04217294 | 0.04695389 | 0.04217294 |
| 1/4 | 0.04438703 | 0.04045246 | 0.04582192 | 0.04050004 |
| 1/2 | 0.03983160 | 0.03739253 | 0.04444696 | 0.03850358 |
| 3/4 | 0.03527616 | 0.03468158 | 0.04341542 | 0.03746709 |
| 1 | 0.03072073 | 0.03201933 | 0.04238389 | 0.03692957 |
| 3/2 | 0.02160986 | 0.02685873 | 0.04032083 | 0.03585482 |
| 2 | 0.01249900 | 0.02194302 | 0.03825776 | 0.03478059 |
| 9/4 | 0.00813178 | 0.01969514 | 0.03722623 | 0.03424372 |
| 5/2 | 0.00721154 | 0.01923077 | 0.03693182 | 0.03409091 |

For these two families full exposure of the omitted label takes $\log_2 5$ bits. The exact public cutoffs are $1/52$ and $3/88$. By contrast, at TV $1/64$ the three remaining individual families already attain their public **value** at $\log_2(5/3)$ bits. Nature only needs to narrow the missing label to one of three possibilities to attain the smallest payoff in those cases.

| Family | Individual, 0 bits | Individual, 1 bit | Individual, public | Ring, any bits |
|---|---:|---:|---:|---:|
| Specialist | 0.23500000 | 0.22875000 | 0.22875000 | 0.56875000 |
| Specialist ±1 | 0.05000000 | 0.03072073 | 0.00721154 | 0.28750000 |
| Direct | 0.17500000 | 0.16875000 | 0.16875000 | 0.44375000 |
| Direct extension | 0.05000000 | 0.04238389 | 0.03693182 | 0.28750000 |
| Direct ±1 | −0.09642857 | −0.10267857 | −0.10267857 | 0.13125000 |

This table uses TV $1/64$. Direct ±1 already has a negative individual guarantee at zero TV and zero information. The two unedited individual families and all five ring cases stay positive through TV $3/64$.

## Why the adversary changes tactics

A signal gives a posterior distribution over the five possible omissions. The [posterior proof](THEORY.md#3-sharp-posterior-cost-for-any-observation) reduces every comparison to a short list of five-entry cost vectors $c_m$. For any information budget $R$, the sharp individual gap is

$$
V(R,\rho)=\sup_{t>0}\frac{-R-\log_2\left(\max_m\frac15\sum_j2^{-t c_{mj}(\rho)}\right)}{t}.
$$

At TV $1/64$ the specialist ±1 adversary changes tactics at approximately **0.05431665** and **2.12844719** bits. Below the first transition it uses a same-row primitive comparator and shifts probability away from a pair of joins. Above the second it uses both primitive rows in two columns and concentrates the recoded language on one likely omission. In between it mixes the two responses, giving an affine loss per additional bit.

At one bit, the first response has probability about 54.41% and costs about 0.0543 bits. The other 45.59% of signals cost about 2.1284 bits and identify the most likely omission with probability about 97.82%. Those costs average to one bit. The [information phase proof](THEORY.md#5-information-phases-and-numerical-certification) isolates the transition with an integer polynomial.

In direct extension there is a separate reason to mix. At TV $7/200$, suppose the posterior is $(434,33,33,0,0)/500$. Pooling recoded sources in proportions $4/15$ and $11/15$ before the shift gives a gap of $99/20000$. The two individual responses give $1/200$ and $5491/1100000$, both strictly higher. This example tests a conditional response and makes no assumption about how often that posterior occurs.

## Reproduction and scope

Run from the repository root with Python 3.11+ and the standard library.

```sh
python -B experiments/omega_leakage.py --replay
python -B experiments/omega_leakage.py --check
python -B experiments/omega_leakage.py --query --bits 1 --radius 1/64 --cutoff
python -B experiments/omega_leakage.py --query --layout ring --family direct_pm1 --bits 1
python -B -m unittest discover -s experiments -p "test_omega*.py"
```

`--replay` verifies the saved certificates without fitting the information parameter or searching the TV cutoffs. `--check` additionally regenerates the results in memory. `--write` regenerates the receipt and chart. The receipt pins the LF-normalized OMEGA-08 digest. It covers 330 individual games at six TV radii and eleven bit budgets, 22 first ties, five ring curves and the equal-information comparison. The exact proofs cover the intervening values too.

For a single draw with the one-bit channel, use this example from `experiments/`. The comparator and law are recovered from the signal alone.

```python
import random
from fractions import Fraction
from omega_leakage import SPECIAL, draw, game
from omega_channel import leak, respond_to_signal

rng = random.SystemRandom()
rho = Fraction(1, 64)
result = game(SPECIAL, rho, 1)
records, prior = draw("individual", rng)
signal = leak(SPECIAL, result, records, rng)
comparator, task_law = respond_to_signal(SPECIAL, rho, signal)
```

The solver proposes finite distributions with decimal arithmetic, then proves lower and upper bounds using rational arithmetic and enclosed logarithms. Reported decimal gaps are rounded from intervals of width at most $10^{-12}$. First ties are exact or bracketed to less than $10^{-10}$ TV. All checks are CPU-only.

The [general finite-game formula](THEORY.md#1-a-general-finite-game-formula) covers arbitrary finite language families. The explicit policies and numerical curves here cover the five specified variants through TV $3/64$. The broader sets containing uniform and literal references already have negative private upper bounds at TV $1/64$ in OMEGA-08, which remain upper bounds at every leakage budget. Their intermediate optimal policies are outside the numerical study. These guarantees concern exact finite table composition with controlled selector ties and a comparator chosen after disclosure. They do not estimate generalization by a trained model.
