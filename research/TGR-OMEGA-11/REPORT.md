# Astra TGR-OMEGA-11 · Can adaptive refresh beat balanced replay?

**Yes, if the controller can compare the scored response with its private curriculum before deciding whether to keep it.** If each block length is announced before that block's first score, balanced replay remains minimax even when later announcements depend on earlier signals.

In a four-use experiment with two draws, half a bit of total leakage and TV $1/32$, the direct family's sharp guaranteed gap rises from **0.14164384** under balanced replay to **0.14234665** with adaptive stopping. Both policies use exactly two draws. The four uses divide evenly, so the advantage survives without a rounding effect.

With specialist ±1-bit recoding, the improvement can **reverse a loss**. At TV $1/32$ and $7/4$ bits across three uses, balanced replay guarantees **−0.00129315**. A certified stopping rule guarantees **at least +0.00241173**.

[Proofs](THEORY.md) · [Exact and interval certificates](receipt.json) · [Online selector](../../experiments/omega_refresh_policy.py) · [Response sampler](../../experiments/omega_stop_path.py) · [CPU runner](../../experiments/omega_refresh.py) · [Tests](../../experiments/test_omega_refresh.py)

## What the controller observes

This extends [OMEGA-10](../TGR-OMEGA-10/REPORT.md). At each use, nature observes an adaptively chosen signal about the private curriculum. It selects a primitive-coverage optimum and a distribution on the 100 held-out compositions. The controller sees that comparator and law **after** they score the current draw. It knows which macro it omitted. Under pooled shift it also sees the charged TV radius. It can compute the expected gap on that law before deciding whether to refresh. The decision is public. Its private coin and the new record set stay hidden.

We charge cumulative forward information in bits, conditional on the earlier transcript and refresh decisions. Nature gets the public flags for free, including any evidence they provide about the retained draw. This deliberately gives the responder access to the timing. The price of a disclosure depends on what is already known. The controller needs no access to the channel's posterior or private randomness.

| Scheduling information | Conclusion |
|---|---|
| Commit to a length at each block entry | Balanced replay is minimax for the homogeneous OMEGA-10 games. |
| React only to public history, with decisions conditionally independent of private draws | Balanced replay stays minimax for the unedited individual families when the draw count divides the horizon and TV is capped per signal. |
| React to the gap on the actual private draw | Strict improvement in the unedited individual families at every interior budget with positive fixed TV and more than one but fewer draws than uses. |

A sample of one test's binary success does not give the conditional score used here. A game with only noisy outcome feedback, concealed deployment laws, or a privacy budget charging the refresh flags would need a separate analysis.

## The selector and sharp fixed-cap result

Use [OMEGA-09's semantic prior](../TGR-OMEGA-09/REPORT.md). Each of five macros has weight 3, $L_0$ and $R_0$ have weight 2, and the other eight primitives have weight 1. On each refresh omit a uniformly random macro and teach the remaining four. The controller breaks ties. Each use costs 44 supervised entries. The evaluator composes complete 11-tile truth tables. A refresh replaces the previous curriculum.

For the unedited direct family, the allowed macro-to-primitive mass ratios are 4:1, 8:1 and 16:1. The specialist family uses 8:1 and 16:1. For fixed TV $0<\rho\le3/64$, set $l=g-2\rho$ with $g=1/5$ for direct and $13/50$ for specialist. Given the private score gap $c$, keep with probability

$$
\Pr(\mathrm{keep}\mid c)=\min\left(1,x^{1-(c-l)/\rho}\right).
$$

Keep when no further draws are available. Refresh when every remaining use needs its own draw. Otherwise, on the two canonical scores, refresh with probability $1-x$ after the lower one and keep after the higher one. In the four-use example $x\approx0.50454818$.

The stopping parameter is determined by the **total** bit budget $B$, uses $N$ and draws $K$. For $F$ binomial with $N$ trials and probability $1-x$, define

$$
C(x)=E[(3/5)^{\min(F,K)}],\qquad s(x)=xC'(x)/C(x).
$$

The unique interior solution of $s(x)\log_2 x-\log_2 C(x)=B$ gives the sharp mean gap $l+\rho s(x)/N$. Zero bits give $l+2\rho/5$. At and above $K\log_2(5/3)$ bits the value is $l$. The [strict comparison](THEORY.md#4-from-price-to-bits-and-the-strict-gain) counts how many different replay blocks contain an adverse event. The upper proof covers all 1,365 eligible input curricula, including policies that change semantic priors and correlate draws.

The table uses direct references, TV $1/32$ and a quarter bit per draw. Adding 0.06 to both columns gives the corresponding specialist results.

| Uses | Draws | Total bits | Balanced | Adaptive |
|---:|---:|---:|---:|---:|
| 4 | 1 | 1/4 | 0.14164384 | 0.14164384 |
| 3 | 2 | 1/2 | 0.14134800 | 0.14214261 |
| 4 | 2 | 1/2 | 0.14164384 | 0.14234665 |
| 4 | 4 | 1 | 0.14164384 | 0.14164384 |
| 8 | 4 | 1 | 0.14164384 | 0.14290259 |
| 11 | 4 | 1 | 0.14157372 | 0.14317311 |
| 16 | 8 | 2 | 0.14164384 | 0.14328523 |

## Pooled distribution shift

A fixed cap constrains each conditional deployment. With pooling, the expected total variation spent across $N$ uses is at most $N\rho$, with a separate limit of $3/64$ on every signal. Nature can concentrate shift where disclosure is most useful.

The [two-price proof](THEORY.md#5-a-matched-pooled-shift-region) gives matching bounds for three uses, two draws and mean TV $23/512$. The direct results below again translate to unedited specialist by adding 0.06 to both gap columns.

| Total bits | Balanced | Adaptive |
|---:|---:|---:|
| 1/4 | 0.11872389 | 0.11995080 |
| 1/2 | 0.11535856 | 0.11654016 |
| 3/4 | 0.11311724 | 0.11405973 |

## Five reversals under recoding

Here each semantic prefix length may change by −1, 0 or +1 bit independently in the specialist family. These are certified comparisons with three uses and two draws. The controller decides after the first score whether to repeat the current curriculum once or immediately replace it for the remaining two uses.

![Five comparisons of balanced upper bounds and adaptive lower bounds under recoding](stopping.svg)

| Shift rule | TV | Total bits | Balanced upper bound | Adaptive lower bound |
|---|---:|---:|---:|---:|
| Fixed | 1/32 | 7/4 | −0.00129314 | +0.00241173 |
| Fixed | 1/32 | 2 | −0.00460901 | +0.00004767 |
| Fixed | 7/200 | 6/5 | −0.00092594 | +0.00057628 |
| Pooled | 1/32 | 3/2 | −0.00057069 | +0.00240790 |
| Pooled | 3/100 | 7/4 | −0.00213247 | +0.00195987 |

Bounds in this table are rounded outward. The [witness construction](THEORY.md#6-strict-reversals-with-recoding) certifies the signs. The exact adaptive optima for these five recoded examples have not been numerically located. Section 2 gives a general sharp recursion at the cost of a larger optimization. The explicit fixed-cap formula and the matched pooled examples above use unedited references.

## Reproduction

Run from the repository root with Python 3.11+ and the standard library.

```sh
python -B experiments/omega_refresh.py --replay
python -B experiments/omega_refresh.py --check
python -B experiments/omega_refresh.py --query --rounds 4 --draws 2 --bits 1/2 --radius 1/32
python -B experiments/omega_refresh.py --query --pooled --rounds 3 --draws 2 --bits 1/2
python -B -m unittest discover -s experiments -p "test_omega*.py"
```

`--query` uses the unedited direct or specialist family. `--replay` checks the stored certificates without refitting stopping parameters. `--check` regenerates numerical results in memory. `--write` also updates the receipt and chart. From `experiments/` the following example samples the four-use game against its matched response channel.

```python
from fractions import Fraction
import random
from omega_stop_path import play
from omega_stopping import stop_game

game = stop_game(4, 2, Fraction(1, 2))
x = game["proof"]["right"]
path = list(play("direct", Fraction(1, 32), 4, 2, x, random.SystemRandom()))
assert sum(row[-1] for row in path) == 1
```

Use `Selector` in the [policy module](../../experiments/omega_refresh_policy.py) to run against an external sequence of admissible responses. Read `records` before each use. Call `observe(comparator, law, shift)` afterward with exact rational values. It returns the public refresh flag. The caller supplies a feasible task law. The implementation also supports the five recoded cases in the table.

The receipt covers 108 fixed-cap games, six pooled games and five recoded witnesses. Fixed and pooled matched intervals have width below $10^{-11}$. All guarantees use exact inequalities and enclosed logarithms. Sampling is optional. No model training or statistical inference enters the results.
