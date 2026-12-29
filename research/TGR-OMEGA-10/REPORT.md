# Astra TGR-OMEGA-10 · Sequential semantic Ω under adaptive leakage

**A fresh draw protects transfer because the adversary has to learn about a new curriculum.** With one bit across eight rounds, a single curriculum reused throughout gives a worst-case gap of **−0.00565125**. Drawing independently every round gives **+0.01217671**. Both use four records per round. This comparison uses the specialist 8:1 and 16:1 languages with independent ±1-bit recoding and a fixed total variation (TV) cap of $7/200$.

If only four draws are available for eleven rounds, the minimax schedule uses blocks of lengths **2, 3, 3, 3** in any order. At two bits and mean TV $7/200$, it is the only positive length partition in the pooled-shift experiment.

[Proofs](THEORY.md) · [Receipt](receipt.json) · [CPU runner](../../experiments/omega_adaptive.py) · [Budget solver](../../experiments/omega_allocation.py) · [Sequential sampler](../../experiments/omega_transcript.py) · [Tests](../../experiments/test_omega_adaptive.py)

## The sequential game

At each block boundary the selector privately draws an Ω-optimal curriculum. A block of length $d$ uses that draw for $d$ successive scored rounds. The public schedule may assign different families, layouts and shift caps to different blocks. Earlier record sets are unavailable to the current evaluator once their blocks end.

The adversary can adapt each observation to the preceding transcript. After seeing a signal it chooses a primitive-coverage optimum and a deployment distribution. Both curricula face that same law. The reported gap is the expected mean difference in exact task success over all rounds. Positive values guarantee an advantage in expectation. Each deployment law starts from a mixture of normalized recoded languages and may shift task probabilities within its TV budget.

The bit budget is **cumulative**. A signal costs the information it adds about the private draws given previous observations. With no feedback into the selector, the charge equals the ordinary mutual information between the entire input and output sequences. With feedback we charge forward conditional mutual information. This prevents counting the same observation twice when it is retained and reused. It also counts information unlocked only by combining several signals.

We compare two shift conventions.

* **Fixed cap.** Every conditional law has TV at most $\rho$ from its chosen nominal law.
* **Pooled mean.** The expected sum of TV distances over $N$ uses is at most $N\rho$. Each individual shift is still at most $3/64$. Nature can spend more of this budget after an especially informative signal.

## The optimal selector

Use the same public prior on all 15 semantic classes. Give each macro weight 3, primitives $L_0,R_0$ weight 2 each, and all other primitives weight 1. [OMEGA-09](../TGR-OMEGA-09/REPORT.md) verifies the prefix realization with raw Kraft mass $27/32$ and the one-round upper bounds against every eligible action.

* **Individual records.** Omit one of five macros uniformly and take the other four. Use independent randomness at each new draw. Reuse the resulting record set for exactly the scheduled block. Each use costs 44 table entries.
* **Ring records.** Always take records $(0,6,8)$, costing 66 entries. They supply four macros directly and the two primitives needed for the fifth. This deterministic selector remains optimal under arbitrary leakage.

The [theorem](THEORY.md#3-exact-sequential-reduction) allows competing selectors to correlate draws, adapt to the transcript, or change semantic priors. It uses a selector-controlled tie rule. The guarantee holds for the five specialist and direct language variants from OMEGA-09, including extension-only recoding and independent ±1-bit edits.

For $k$ identical equal-length blocks and $B$ total bits, write $v$ for the matching one-use guarantee. Then

$$
V_N(B,\rho)=v(B/k,\rho).
$$

With a fixed cap, $v$ is the OMEGA-09 value. With pooled TV it is the joint information and expected-shift value derived here. In either case the denominator counts independent draws. Nature can spend its entire allowance for a block at first use and keep the response. No adaptive strategy can do better against fresh independent draws.

## When refreshing changes the result

Specialist ±1, eight rounds and **one bit in total**. Both gap columns use TV $7/200$. Each first tie is the smallest shift cap or pooled mean for which the corresponding guarantee reaches zero. Strict advantage holds below it.

| Draws | Uses per draw | Fixed gap | Fixed first tie | Pooled gap | Pooled first tie |
|---:|---:|---:|---:|---:|---:|
| 1 | 8 | −0.00565125 | 0.03201933 | −0.00714556 | 0.03086130 |
| 2 | 4 | +0.00445499 | 0.03739253 | +0.00371305 | 0.03715059 |
| 4 | 2 | +0.00950811 | 0.04045246 | +0.00914235 | 0.04037587 |
| 8 | 1 | +0.01217671 | 0.04217294 | +0.01195324 | 0.04213647 |

A second experiment fixes eleven rounds, four draws and **two total bits**. There are eleven unordered positive length partitions. The [balancing proof](THEORY.md#4-refreshing-replay-and-balanced-schedules) covers all horizons and block counts under a public predetermined schedule.

![Fixed and pooled gaps for all eleven ways to divide eleven uses among four draws](replay.svg)

| Block lengths | Fixed gap | Pooled gap |
|---|---:|---:|
| 1, 1, 1, 8 | −0.01379817 | −0.01690922 |
| 1, 2, 3, 5 | −0.00260657 | −0.00443758 |
| 2, 2, 3, 4 | +0.00087242 | −0.00046466 |
| 2, 3, 3, 3 | +0.00377686 | +0.00281515 |

The reason for balancing is visible in the adverse allocation. Under pooled TV on $(1,2,3,5)$, the solver spends about **1.9071 of the two bits** on the five-use block and shifts that block by the maximum $3/64$. One informative observation affects five scores. On the balanced schedule, each three-use block receives about 0.6562 bits.

## When shift can follow leakage

At one bit per independent draw, the same specialist experiment gives different signs at TV $1/32$.

| TV rule | Mean gap | First tie |
|---|---:|---:|
| Fixed cap | +0.00145541 | 0.03201933 |
| Pooled mean | −0.00067109 | 0.03086130 |

The pooled attacker mixes three responses. Approximately 28.30% of the time it uses no information and no shift. Another 25.15% uses a same-row comparator and TV $3/80$. The remaining 46.55% uses a paired comparator, about 2.05 bits and TV $3/64$. These conditional costs fit the expected budgets.

For $R=B/k$ between $1/2$ and $6/5$ bits per equal-length block, and $9/320\le\rho\le3/80$, the pooled value has an exact affine formula. With coefficients rounded for display,

$$
V\approx0.075-0.021717214645\,R-1.726524085982\,\rho.
$$

The first tie lies in that interval for every indicated $R$. The [proof](THEORY.md#6-an-exact-region-with-simultaneous-bit-and-tv-prices) defines the coefficients by a unique local crossing. The [checker](../../experiments/omega_joint_face.py) encloses them with rational bounds.

## A channel that adapts to the first signal

For three fresh draws, three total bits and fixed TV $1/64$, the first signal uses one bit. Based on its observed column relabeling the adversary chooses either $(1/4,7/4)$ or $(7/4,1/4)$ bits for the remaining rounds. The first branch occurs with probability about 71.44% if the first omission was column 0 and 32.14% for each other omission. The responder can choose its branch using the signal alone.

Both paths achieve the minimax mean gap **0.03072073**. The three rates lie on the same affine part of the one-use curve. This example shows that an adaptive allocation can be optimal even when a constant allocation also works.

## Reproduction and limits

Use Python 3.11+ with the standard library from the repository root.

```sh
python -B experiments/omega_adaptive.py --replay
python -B experiments/omega_adaptive.py --check
python -B experiments/omega_adaptive.py --query --rounds 8 --bits 1 --radius 7/200 --cutoff
python -B experiments/omega_adaptive.py --query --lengths 1,2,3,5 --bits 2 --radius 7/200 --pooled
python -B experiments/omega_adaptive.py --query --rounds 11 --draws 4 --bits 2 --radius 7/200 --pooled
python -B -m unittest discover -s experiments -p "test_omega*.py"
```

`--bits` always specifies the total budget. With `--draws` the runner balances the public schedule. Its default is one fresh draw per round. `--lengths` supplies exact replay lengths. `--replay` checks the rational certificates against the pinned OMEGA-09 structure without searching prices. `--check` also regenerates results in memory. `--write` regenerates the receipt and chart.

To sample the two saddle strategies for a custom schedule, run this example from `experiments/`. A repeated use receives a null signal. Each returned law scores both curricula.

```python
import random
from fractions import Fraction
from omega_adaptive import experiment
from omega_allocation import solve
from omega_transcript import play

schedule = experiment((2, 3, 3, 3), bits=2, pooled=True, radius=Fraction(7, 200))
result = solve(schedule)
path = list(play(schedule, result["proof"], random.SystemRandom()))
```

The receipt includes 320 grid games across five families and two layouts, 22 schedule comparisons, ten first ties, four additional budget comparisons and an adaptive witness. Integer and rational checks enclose every reported mean gap within $10^{-11}$ and each numerical first tie within $10^{-10}$ TV. Sampling is optional. No Monte Carlo estimates enter the bounds.

The evaluator uses 100 held-out 11-tile compositions. The experiments assume known task rules and signal-dependent comparator and law choices. They address repeated evaluation with public replay lengths. Persistent learning across blocks, hidden stopping rules, a pathwise cap on realized information density and a pathwise pooled TV budget are separate games. All computations run on CPU. No model is trained.
