# Astra TGR-OMEGA-13 · When to refresh and what to acquire

**Decision.** Keep the proposed 2,048,000-supervised-token schedule available for a prospective comparison. The offline evidence supports earlier verified coverage relative to static normalized Ω. It does **not** establish an incremental learning benefit from adaptation. A strong frozen order nearly matches or slightly exceeds the sequential policy on two coverage measures. Leave the current Aleph continuation unchanged.

[Versioned manifest](curriculum.v1.json) · [Selector](../../experiments/tgr13_controller.py) · [Exact receipt](receipt.json) · [Source pins](sources.json) · [Proofs](THEORY.md) · [Handoff](HANDOFF.md)

## The phase boundary depends on the entire budget

The four-use cutoff in [OMEGA-12](../TGR-OMEGA-12/REPORT.md) cannot be transported by keeping bits per draw constant. Use direct references, TV $1/32$, one private sampled success per use and no extra flips. At **1/8 bit per draw**, equal replay guarantees 0.1439077742 to ten decimals. The alternatives below all have the same two uses per draw on average.

| Uses | Draws | Total leakage | Adaptive mean gap |
|---:|---:|---:|---:|
| 4 | 2 | 1/4 | Equal replay is minimax |
| 6 | 3 | 3/8 | ≥ 0.1439090354 |
| 12 | 6 | 3/4 | ≥ 0.1439108793 |
| 24 | 12 | 3/2 | ≥ 0.1439100754 |

A third draw creates an option. After two passes, keep the curriculum once more and hide which later block will be one use shorter. The effect is strictly positive and small. The [general result](THEORY.md#5-divisible-horizons-and-a-counterexample-to-rescaling) proves that for any fixed interior per-draw allowance and informative bit, this approach eventually helps at every fixed integer block length of at least two. If the horizon is indivisible, hidden timing alone already strictly improves every interior fixed-cap budget. With equal blocks and completely uninformative bits it cannot help. The proofs give a sharp finite recursion for arbitrary horizons, with pooled or fixed shift, and a scalar exact recurrence for the blind fixed-cap game. The longer numerical rows certify separation without claiming to solve every noisy game numerically.

## What changing the prior buys

For a program of length $l$, ζ divides its Ω mass by $1+\mathrm{value}(p)/2^l$. The [normalization proof](THEORY.md#1-normalization-and-aliases) gives a tight worst-case TV supremum of $3-2\sqrt2$. A four-code fixture flips the preferred acquisition from primitive to compound. Arithmetic class means resist identical copies but unequal-length aliases can move the optimum.

On the actual delivered frames, however, Ω and ζ differ in TV by only **1.273 × 10⁻¹³**. The two-bit codec tag and 32-bit length field occupy the leading positions of every code. The normalized mean places about **99.726%** of either raw prior on one formal replay class. Under uncertain verified utility the untempered semantic expectation yields the vacuous interval [0, 1]. The selector uses a capped rank contribution and independent skill floors. The pinned DF-OMEGA-01 comparator uses its own temperature. No observed benefit can be attributed to ζ here.

In the [synthetic five-step experiment](THEORY.md#2-compound-examples-versus-anchors), the worst-case correct assignment rates are 0.8488 at 10% bit noise, 0.7375 at 25%, and 0.5 at 50%. The equal static mix scores 0.5. Static Ω and primitive-only choose the anchor on the nominal support and have worst-case success about 0.3738. A held-out need, noisy observation and counterfactual outcome are defined by the fixture. These values are exact for its binary mechanism.

## Real-ledger qualification

We reproduced the [Distillfall DF-OMEGA-01 pin](https://github.com/patrickdugan/Distillfall/blob/fbea6c3717bbf3afa0a582999e0a10ddba6d87a3/runs/df-omega-01/REPORT.md). The logical RTR-II SHA-256 is the canonical digest of the **ordered 53,946 record hashes**. It matches `e6963615…1425cc4`. The transport file has a different byte digest. We verified the trainable subset and all 12 Worker 1 exports. Their union exposes 14,606 items out of 19,405 admitted originally, all 543 classes, 12,885 roots, 14,029 rewrite signatures and 1,577,848 supervised tokens. The comparison is conditional on that published union. It cannot reconstruct the omitted 4,799 items.

Source plus original row index and canonical root link 9,942 exported items to an accepted, independently verified RTR-II decision with recorded sequential value 1. This covers 9,044 distinct task roots. Other training rows retain their export verification but have unknown RTR-II marginal value. No credit is duplicated across repeated roots. The controller uses 72 historical development bits from the [Goose Muon receipt](https://github.com/patrickdugan/compactRSISequencer/blob/b2db860d58ade9f8926faca985ef3377a976bb8c/receipts/dg_goose_sft_v1_muon/goose_v1_muon_bf16.json). Train and dev root identifiers and checked suffix aliases do not overlap. Identifier separation cannot rule out semantic contamination. No reserved panel supplied feedback.

We reran the [pinned Distillfall selector](https://github.com/patrickdugan/Distillfall/blob/fbea6c3717bbf3afa0a582999e0a10ddba6d87a3/df_omega/selector.py) on the same support with a common unit base reward, original embeddings, 140 steps, three restarts and seed 20261228. The following first-stage slates precede the common scheduling constraints.

| Native priority | Supervised tokens | Replay | Classes | Roots |
|---|---:|---:|---:|---:|
| Stratified uniform | 1,024,022 | 409,893 | 452 | 6,276 |
| Primitive RCO | 1,013,781 | 410,750 | 471 | 6,666 |
| Mean-mass RCO | 1,015,463 | 410,669 | **543** | 5,876 |

All subsequent arms use identical floors, 512,000 supervised tokens per wave including 204,800 replay, and the same exact token rounding. Static methods put native members first. A common rule prioritizes unused items at the second half, which static policies can precompute. The sequential policy additionally updates class counts and root/rewrite novelty. The frozen control scores the same candidate list once with the same starting deficits. No later outcomes were supplied in the real replay.

| Order | Credited roots after 512k | After 1.024M | After 1.536M | After 2.048M | Mean exposure interval |
|---|---:|---:|---:|---:|---:|
| Uniform | 2,270 | 4,375 | 8,727 | 9,044 | [0.5122, 0.7071] |
| Primitive RCO | 2,534 | 4,997 | 9,044 | 9,044 | [0.5375, 0.7216] |
| Mean-mass RCO | 2,431 | 4,780 | 9,043 | 9,044 | [0.5308, 0.7208] |
| Frozen deficit order | 3,709 | **7,098** | 9,038 | 9,044 | [0.6061, 0.8030] |
| Sequential | 3,709 | 7,083 | **9,044** | 9,044 | [0.6059, 0.8029] |

Exposure utility samples one of four checkpoints and one of 11,915 candidate task roots uniformly. It earns the maximum recorded verified-decision credit for that root among exposures so far. If every selected row on the root lacks a join, the credit is in [0, 1]. Unselected roots earn zero. The table averages the four exact intervals, rounding outward. A neural success probability remains in [0, 1]. Even the exposure intervals overlap. Under common rotation every arm reaches the full support. The relevant differences are order, prompt load and repeat allocation.

## Proposed tranche

The [manifest](curriculum.v1.json) specifies 21,548 row exposures, 14,606 distinct items, **1,228,800 task + 819,200 replay** supervised tokens and 11,172,498 prompt tokens. Every repeated item is charged. Within each two-wave half, no item repeats. The pool is finite, so a full tranche includes 470,152 supervised tokens in repeated items. Compared with projected normalized Ω the plan spends 406,882 more prompt tokens. Equal supervised cost does not imply equal runtime.

| Skill | Minimum per wave | Planned total |
|---|---:|---:|
| Agonist budget | 25,000 | 207,718 |
| DistillBench | 14,000 | 83,062 |
| HS2 pairwise swap | 12,000 | 48,048 |
| LMCB rule switching | 20,000 | 124,793 |
| MRMB superseded scope | 10,000 | 54,604 |
| Formal math and code replay | 40,000 | 176,847 |
| General language replay | 120,000 | 642,353 |
| Terminal bash | 32,000 | 165,669 |
| Terminal tool replay | 20,000 | 104,875 |
| Thematic graph walks | 11,000 | 82,472 |
| Tool error recovery | 10,500 | 48,668 |
| Uncertainty | 21,000 | 232,647 |
| West abstention | 12,000 | 48,055 |
| West custody | 5,000 | 22,860 |
| West evidence citation | 1,300 | 5,329 |

These floors are explicit design choices. The measured strict passes were DistillBench 5/16, LMCB 12/16, MRMB 5/18, and terminal practice 5/14. Within practice, data processing was 0/4 and debugging 0/2, versus file transformation 3/4 and workflow repair 2/4. The plan protects terminal, pairwise and custody work, and emphasizes the observed misses. The accounting deficit of 0/8 is **unserved** because the pinned export has no dedicated accounting stratum. A new approved training source is needed to change that. The proposal makes no inference about the state of the active 30M run.

## What was actually observed

- [DataGoblin #384](https://github.com/MoralityLabAI/DataGoblin/pull/384) supplies the RCO framework. [Nanbeige #385](https://github.com/MoralityLabAI/DataGoblin/blob/d1e744364f2470e0f4074dea6fe4c19639c912e2/Gimme/nb43_dg_rco_01/REPORT.md) reported 43.3% compound constitution accuracy for weighted RCO versus 10.0% for primitive RCO but matching 53.3% unseen false accepts. [Nanbeige normalized Ω](https://github.com/MoralityLabAI/DataGoblin/blob/04b8de14dc5a3f8a861dcc84cfe8ca61941aa452/Gimme/nb43_omega_01/REPORT.md) reported 29.91% versus 27.70% compound macro and 20% strict compound false-any-admission in both arms. These are distinct workloads.
- For [Aleph Ω-01](https://github.com/patrickdugan/compactRSISequencer/blob/d4b5a8941a748c6693bf82475e828a498eff6369/docs/aleph_omega_01_report.md) the importer checked item, root, class and Worker 2 pack hashes against trained-arm receipts. Normalized Ω used 495,009 tokens and scored 40/80 custody, 3/14 practice, 12/106 HS2 clear. Primitive used 495,088 and scored 34/80, 2/14 and 19/106. There are no logged outcomes for the proposed ordering, no logging propensities and no valid inverse-propensity comparison.
- [Scale-02](https://github.com/patrickdugan/compactRSISequencer/blob/480e4236689121061a92536a43ed5ce487ad2b54/docs/aleph_sft_scale_02_report.md) had a strict-format regression. The importer rejects explicit reasoning wrappers. [Goose Muon](https://github.com/patrickdugan/compactRSISequencer/blob/b2db860d58ade9f8926faca985ef3377a976bb8c/docs/dg_goose_sft_v1_muon_report.md) reported HS2 clear 9/64 to 3/64 and practice 8/14 to 5/14. These observations motivate anchors. They do not isolate a causal effect of a curriculum change.

**What changes the choice.** Use the frozen order if the decision is solely mean verified exposure at these checkpoints. Use the sequential proposal to test whether fresh paired development misses improve later allocations. Require matched lineage, fresh disjoint roots, strict parsing, unchanged replay budgets and separate checks of pairwise drift, retention and false admission. A measured advantage on new compound families without regressions would favor adaptation. Persistent ties favor the simpler frozen order. Missing tokenizer agreement, root conflicts or a schema drift invalidate an affected tranche. If a new coding family materially separates ζ and Ω, rerun the sensitivity check. No paid compute, GPU execution or model training was used.
