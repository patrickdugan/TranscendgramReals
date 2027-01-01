# Astra TGR-OMEGA-08 · How much of a randomized curriculum can be disclosed?

**A hidden random omission can more than double the shift radius at which a semantic Ω selector first ties the strongest primitive comparator.** For the 8:1 and 16:1 specialist languages with independent ±1-bit edits, teach four of the five macros, choosing the omitted one uniformly. The first tie moves from TV **1/52** when the whole draw is visible to **3/64** when it is hidden. Disclosing two or three randomly chosen records gives the same intermediate cutoff of **3/80**.

This selector is optimal among all randomized semantic Ω policies in this individual-record experiment through TV $3/64$. The exact value depends on **how** the draw is revealed. The following three channels each expose two of four records on average.

| Disclosure channel | Guaranteed gap at TV 1/64 | First nonpositive TV |
|---|---:|---:|
| Always show two uniformly sampled records | 7/160 | 3/80 |
| Show each record independently with probability 1/2 | 2851/66560 | 283/7436 |
| Show all with probability 1/2, otherwise none | 119/4160 | 59/1872 |

[Proofs and bounds](THEORY.md) · [Exact receipt](receipt.json) · [CPU runner](../../experiments/omega_randomized.py) · [Sampler](../../experiments/omega_disclosure.py) · [Verifier](../../experiments/omega_signal_check.py) · [Tests](../../experiments/test_omega_randomized.py)

## What is being guaranteed?

The selector announces its policy and draws a budget-feasible curriculum. The adversary sees the specified signal and knows the policy. Given that information it chooses a deployment distribution and a primitive-coverage optimum. Each signal permits its own choice of language mixture, TV shift and comparator. The **gap** is the selector's success probability minus the comparator's on the same tasks, averaged over draws and signals under the worst permitted response. Positive values guarantee an expected advantage. A fixed curriculum has no private randomness to protect.

We use the [OMEGA-03 evaluator](../../experiments/omega_grammar.py) and [OMEGA-07 uncertainty set](../TGR-OMEGA-07/REPORT.md). Ten primitive 11-tile swaps come in rows $L_i,R_i$ for five columns $i=0,\dots,4$. A macro $C_i$ composes $L_i$ then $R_i$. Semantic Ω scores the distinct directly demonstrated tables. Transfer uses concatenation to solve held-out tables exactly. Each test requires all 11 outputs to match.

* **Individual.** Choose four of 15 singleton records, costing 44 entries. Records 0–4, 5–9 and 10–14 give the two primitive rows and the macros respectively. All 1,365 curricula can be Ω-optimal. There are 210 primitive-coverage optima.
* **Ring.** Choose three of ten records, costing 66 entries. Records 0–4 demonstrate $(L_i,R_0)$ and records 5–9 demonstrate $(C_i,C_{i+1})$ cyclically. Of 120 curricula, 90 can be Ω-optimal and ten maximize primitive coverage. Different record sets can reveal different information even when their semantic supports coincide.

A primitive continues in its row in a uniformly chosen different column. A macro continues in a different column with another macro with probability $3/4$, otherwise with a uniformly chosen primitive side. The panel contains 40 primitive pairs, 20 ordered macro joins and 40 macro tails. All 100 test tables are distinct and held out.

The specialist references assign macro-to-primitive ratios 8:1 and 16:1 per class. Direct adds 4:1. Broad adds uniform 1:1 and literal cycle 1:16. Each class length may independently change by zero, ±1 where allowed, or just 0 or +1 for extension. A common pad bit leaves room for shortening. The adversary mixes the resulting **normalized** task laws, then may redistribute up to total variation $\rho$ across the 100 tasks. The designer knows the family and payoff table. All computations use exact CPU arithmetic. No model is trained.

## How to draw an optimal curriculum

A positive prior assigns each verified class a total prefix mass independent of the number and lengths of its equivalent implementations. The [prefix compiler](../../experiments/omega_reference.py) realizes the weights below exactly, up to common scaling. The selector controls the draw among tied maxima. For each family and layout, **the same prior works across all reported channels at TV 1/64**.

* **Specialist and direct, with or without edits.** Give each macro weight 3, $L_0$ and $R_0$ weight 2 each, and each other primitive weight 1. On individual records, omit one macro uniformly and take the other four. On the ring, take records $(0,6,8)$. They provide four macros and the two primitives that assemble the missing $C_0$. This deterministic ring choice is optimal even against private randomized competitors at the reported radius.
* **Broad, individual without edits.** A uniform prior ties all four-record sets. The tie rule does the substantive work. With a hidden draw, choose four same-row primitives with probability $12192/13699$ and four macros otherwise. Randomize uniformly within the chosen group. When one record is visible, instead choose the same-row group with probability $63/85$ and take both primitive rows in two columns otherwise. With at least two visible records, the uniform same-row choice suffices.
* **Broad, other cases.** Give each primitive weight 2 and each macro weight 1. With ±1 edits on individual records use the uniform same-row policy. The ring policies mix several groups of tied optima. The receipt gives the exact weights and record IDs, including ties that share a semantic support.

The [game solver](../../experiments/omega_signal_game.py) bounds even policies that draw a different positive prior every time. The [posterior calculation](../../experiments/omega_posterior.py) solves the adverse deployment problem after each signal. For all results below, a selector lower bound and an adversary upper bound coincide.

## Exact values for uniform record samples

Each column discloses a uniform sample without replacement of exactly $k$ records. The $k=0$ column hides the draw. The last column reveals it entirely and reproduces all 14 public values from OMEGA-07. Every entry uses TV $1/64$.

**Individual records**

| Family | Edits | 0 | 1 | 2 | 3 | 4 |
|---|---|---:|---:|---:|---:|---:|
| Specialist | None | 47/200 | 1489/6400 | 183/800 | 183/800 | 183/800 |
| Specialist | ±1 | 1/20 | 61/1280 | 7/160 | 7/160 | 3/416 |
| Direct | None | 7/40 | 221/1280 | 27/160 | 27/160 | 27/160 |
| Direct | Extension | 1/20 | 61/1280 | 7/160 | 7/160 | 13/352 |
| Direct | ±1 | −27/280 | −177/1792 | −23/224 | −23/224 | −23/224 |
| Broad | None | −202207/4383680 | −8131/108800 | −817/8640 | −47/480 | −47/480 |
| Broad | ±1 | −9811/38080 | −13121/30464 | −1655/3808 | −1655/3808 | −1655/3808 |

**Ring records**

| Family | Edits | 0 | 1 | 2 | 3 |
|---|---|---:|---:|---:|---:|
| Specialist | None | 91/160 | 91/160 | 91/160 | 91/160 |
| Specialist | ±1 | 23/80 | 23/80 | 23/80 | 23/80 |
| Direct | None | 71/160 | 71/160 | 71/160 | 71/160 |
| Direct | Extension | 23/80 | 23/80 | 23/80 | 23/80 |
| Direct | ±1 | 21/160 | 21/160 | 21/160 | 21/160 |
| Broad | None | −1981/120640 | −81601/3385800 | −1/32 | −1/32 |
| Broad | ±1 | −688873/6328320 | −62143/452376 | −10837789/58111776 | −599/2784 |

In both broad experiments, even a completely hidden draw leaves a negative guarantee on both layouts. Nature can adapt its primitive tie choice to the deployment law. Randomization reduces this disadvantage but cannot eliminate it here.

## The specialist threshold for any independent sample size

For individual records with specialist ±1 edits, draw $k$ independently with probabilities $w_0,\ldots,w_4$ and show a uniform $k$-subset. Set

$$
g=(1-w_4)\frac{3}{40}+\frac{w_4}{26},
\qquad s=\frac85w_0+\frac74w_1+2(w_2+w_3+w_4).
$$

For $0\le\rho\le3/64$ the sharp expected gap is

$$
V_w(\rho)=g-s\rho+\frac{w_2}{3}\max(0,\rho-3/80).
$$

The first tie occurs at $g/s$ if this is at most $3/80$, and at $(g-w_2/80)/(s-w_2/3)$ otherwise. For $k=0,1,2,3,4$ separately the cutoffs are **3/64, 3/70, 3/80, 3/80, 1/52**. Strict advantage holds below the cutoff. The [derivation](THEORY.md#6-the-exact-specialist-curve-for-arbitrary-sample-sizes) certifies the whole interval using six pairs of endpoint inequalities.

The change at $3/80$ comes from the two-record signal. The adversary knows exactly two ordered macro joins that must succeed. Together they carry $3/80$ of the adverse deployment. Moving that mass to comparator-only tasks reduces the gap at rate 2. The next most valuable donors succeed with probability $2/3$, reducing the loss rate to $5/3$. With three visible records, six joins are certain and this change occurs later.

## Occasional full disclosure

Suppose the adversary sees the entire draw with independent probability $\lambda$, and otherwise sees nothing. At TV $1/64$ the optimal value is affine in $\lambda$ in 11 of 14 experiments. In those cases interpolate the first and last columns above. In the other three, the optimal policy changes at the following probability.

| Family | Edits | Layout | Switch probability |
|---|---|---|---:|
| Broad | None | Individual | 7843/12249 |
| Broad | None | Ring | 17567/37735 |
| Broad | ±1 | Ring | 244557/245381 |

For example, in the unedited broad individual game the hidden-draw policy mixes same-row primitives with four-macro draws. Its line intersects that of the uniform same-row policy at $7843/12249$. The exact value is the larger of

$$
-\frac{202207+327632\lambda}{4383680}
\quad\text{and}\quad
-\frac{167+21\lambda}{1920}.
$$

Above the intersection the selector drops the macro draws. The receipt gives both lines for each ring switch as well. Interpolating only the two optimal endpoint values would overstate the achievable guarantee in these three experiments.

The same curves give the **worst case over unknown channels** whose common output mass $\sum_y\min_a K(y\mid a)$ is at least $1-\lambda$. Every such channel can be simulated from occasional full disclosure. See the [information-order proof](THEORY.md#5-information-order-and-unknown-disclosure-channels). An expected number of visible records alone does not impose this condition.

## Reproduction and limits

Run from the repository root with Python 3.11+ and the standard library.

```sh
python -B experiments/omega_randomized.py --check
python -B experiments/omega_randomized.py --query --family specialist_pm1 --records 2 --radius 1/64
python -B experiments/omega_randomized.py --query --family broad --layout individual --reveal 2/3
python -B -m unittest discover -s experiments -p "test_omega*.py"
```

`--query` solves a fresh rational game. With probability `--reveal` it reveals all records, otherwise it shows `--records` records. Both default to zero. Use `--write` to regenerate the receipt. The saved results pin the LF-normalized OMEGA-07 receipt and include 63 sample games, 14 erasure frontiers with 17 affine pieces, and 881 distinct responses. Twelve responses mix two recoded languages.

To draw from a certified policy, run this example from `experiments/`. It reads the hidden broad individual policy. Changing the sample index selects another disclosure size.

```python
import json
import random
from fractions import Fraction
from omega_disclosure import select
from omega_randomized import DIR
from omega_signal_check import expand

data = json.loads((DIR / "receipt.json").read_text(encoding="utf-8"))
case = next(c for c in data["cases"]
            if c["family"] == "broad" and c["layout"] == "individual")
mix = expand(case["layout"], case["samples"][0]["policy"])
prior = tuple(map(Fraction, case["prior"]["prior"]))
records, code = select(case["layout"], mix, random.SystemRandom(), prior)
```

Each sparse policy entry is an orbit index and probability. `layouts` lists the record sets within each orbit and the signal representatives in plan order. `lower` identifies posterior responses, while `upper` gives weighted response plans. Each response records its primitive comparator, nominal sources, ordered TV moves and clipping level. The verifier reconstructs the priors, checks the lower inequalities over every comparator, and tests upper plans against every action orbit without solving the matrix game again.

These are conditional guarantees for known composition rules, feasible record sets, disclosure channels and per-signal TV budgets. They rely on the selector controlling ties. A shared shift budget across signals, a comparator fixed before disclosure or additional side information defines a different game. The results measure exact table composition and give no empirical estimate of transfer by a trained model.
