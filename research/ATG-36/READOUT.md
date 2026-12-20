# Certifying a block of token scores with a single extra coordinate

The [pinned readout audit](https://github.com/patrickdugan/TranscendgramReals/blob/1a443a486d66c51860a2b54bb5d62d6d5cf27eba/research/certified_token_readout/AUDIT.md) bounds a block of rows by a ball. The construction below adds one simultaneous constraint on the same residual. The sign of the head multiplier is absorbed into the query. Work in common integer units with immutable weights, integer query $x$, prior $q_i$ and multiplier $b$. The exact score is $w_i\cdot x+bq_i$ with lowest index winning exact ties.

## Support function

In a group of $m$ rows store the sum $c$, the squared radius $R=\max_i\|m w_i-c\|^2$ and the minimum $l$ and maximum $u$ of one fixed coordinate $j$ of the scaled residuals. They straddle zero by centering. A block may contain fewer than the nominal number of rows.

Maximize $y\cdot x$ for $\|y\|^2\le R$ and $l\le y_j\le u$. If $x=0$ the answer is zero. Otherwise let $v=u$ for $x_j>0$ and $v=l$ for $x_j\le0$. If $R x_j^2\le v^2\|x\|^2$, the ball optimizer is feasible. Use $\sqrt{R\|x\|^2}$. Otherwise the optimum occurs at the violated endpoint since the objective after optimizing the other coordinates is concave in $y_j$. Its value is

$$ v x_j+\sqrt{(R-v^2)(\|x\|^2-x_j^2)}. $$

Add $c\cdot x$, divide by $m$, then add $\max_i bq_i$ or a certified upper bound. To prune against the best exact score, move the integer portion across the inequality. Require the resulting scaled gap to be strictly positive and its square strictly larger than the radicand. This protects ties and avoids square-root rounding. The support never exceeds the original ball bound. Traversal order is unchanged. A block that either path prunes cannot improve the incumbent, so fewer opened rows cannot alter later incumbents. The checker tests both sign choices, duplicate rows and short final groups. A caller must rebuild the summaries if rows change.

## Synthetic qualification

For each of four geometries, 128 queries score 512 integer rows of width 64 grouped by 16. The query in the two anisotropic cases has first coordinate of magnitude 128. The thin case fixes that coordinate inside each residual group. In the rotated control a different coordinate is fixed. Other query coordinates are small. Independent uniform small coordinates define the isotropic queries. The repeated control copies each group center. See `synthetic` for the full generator.

| Geometry | Rows opened with ball | With slab | Change in logical bytes |
|---|---:|---:|---:|
| Isotropic | 65,536 | 65,536 | +32,768 |
| Thin | 65,536 | 24,496 | −2,593,792 |
| Rotated | 65,536 | 24,640 | −2,584,576 |
| Repeated | 7,056 | 7,056 | +32,768 |

All 512 queries matched the direct integer oracle for both screens. The byte model credits 64 bytes per saved int8 row and charges two extra four-byte bounds per group per query. The Python prototype uses unbounded integers. The model excludes scalar work, alignment, packing, cache hits and any savings in later refinement. The rotated result shows that query concentration alone can matter. For real heads a useful condition at width $d$ and block length $B$ is that the incremental skip fraction exceed $8/(Bd)$ just to pay this metadata cost. Choosing a coordinate on held-out queries would bias a speed estimate. Freeze it on development queries and recompute an outward guard for the actual representation before integrating with the native path.

## What the earlier timings support

[The source report](https://github.com/patrickdugan/TranscendgramReals/blob/1a443a486d66c51860a2b54bb5d62d6d5cf27eba/research/certified_token_readout/REPORT.md) includes 126 window records. We group them into three windows per book and keep each of seven books paired across all six arms. For each alternative sum the dense time minus its time in nanoseconds within each book. Common encoding costs cancel. All recorded disagreement counts were zero. This reuses the archive without repeating its measured workloads.

For each arm the statistic is the signed square of total savings divided by the sum of squared book savings. Enumerate all 128 common book sign vectors. Count upper-tail ties both per arm and against the largest statistic across all five alternatives. Under the joint null this requires independent book signs and symmetry of each book vector under a common flip. The alternatives share a baseline. Treat the sign test as a sensitivity check on those assumptions.

| Arm | Books faster | Single tail | Max tail |
|---|---:|---:|---:|
| Adaptive | 5 | 21/128 | 56/128 |
| Bounded | 2 | 79/128 | 112/128 |
| Minimum bytes | 6 | 9/128 | 40/128 |
| Minimum rows | 4 | 86/128 | 124/128 |
| Token order | 5 | 65/128 | 65/128 |

Even the strongest observed single-arm tail exceeds 5%. The new slab has no timing result on those books. Using setup difference divided by median per-call saving and rounding up, the previous minimum-byte head repays its extra setup over the adaptive head at 3,091 StoryLM queries or 84 tiny-head queries under a stationary additive cost model. Actual wall time depends on the query distribution and execution path. Top-1 equivalence gives no bound on log-loss or stochastic sampling.
