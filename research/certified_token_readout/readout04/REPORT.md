# TGR-READOUT-04 · Verified greedy decoding on Qwen3-1.7B

[Frozen protocol and source](https://github.com/patrickdugan/TranscendgramReals/tree/139fb45a3640f6c8b6ae7bcec675ff19dc40c1a1/research/certified_token_readout/readout04) · [Reproduce](README.md) · [Numerical audit](AUDIT.md) · [Related work](PRIOR_WORK.md) · [Raw data](receipts/)

**The combined decoder reduced elapsed time by 9.26% against the serial certified control** on this 16-prompt CPU workload. The paired 95% interval was 2.41% to 16.21%. The two rounds gave 9.25% and 9.27%. All 320 greedy decisions agreed with an independent exhaustive computation on the same model states.

**The extra value of the tiled scorer remains uncertain once every method can draft.** The combined method saved 2.58% versus the previous scorer with identical drafts, with an interval from −1.19% to +6.21%. Against dense scoring with identical drafts it saved 2.41% (−0.66% to +5.91%). The strongest reason to use this approach is frequent reuse of text from the prompt or generated history.

![Paired confidence intervals for total time saved on Qwen3](receipts/latency.svg)

## Test and controls

The [frozen model](receipts/manifest.json) contains 1,720,574,976 unique parameters, 28 layers and a tied 151,936 × 2,048 projection. The preceding [StoryLM study](../readout03/REPORT.md) used 10,000 × 512. The larger projection has 60.77 times as many entries. We used BF16 weights and four pinned CPU threads on an AMD EPYC 9V74. There was no training, GPU or QPU job.

Each of six methods generated 20 tokens for each of [16 fixed prompts](receipts/prompts.json), twice, with a fresh KV cache on every request. Eight prompts were continuations of public-domain books disjoint from calibration. Eight were hand-written instructions with thinking disabled. The two rounds shuffled prompt order and reversed the method order within each prompt. All six used the same Transformers backbone with fixed reduction order in short decode batches. Three heads ran both serially and with [03 prompt lookup](../readout03/decoder.cpp). Repeated suffixes propose up to three tokens. Verification stops at the first mismatch and charges the entire batch.

| Method | Total ms/output | Decode ms/output | Scoring ms/output | Combined time saved vs method (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| Serial 02-style certified control | 132.40 | 114.73 | 17.14 | **9.26% (2.41 to 16.21)** |
| Serial dense BF16 weights, FP32 scores | 133.36 | 115.16 | 17.68 | 9.92% (3.48 to 16.81) |
| Serial tiled | 129.73 | 112.52 | 15.40 | 7.40% (0.21 to 14.66) |
| 02-style with drafts | 123.32 | 105.35 | 17.97 | 2.58% (−1.19 to 6.21) |
| Dense with drafts | 123.10 | 105.04 | 17.59 | 2.41% (−0.66 to 5.91) |
| **Tiled with drafts** | **120.13** | **102.67** | **15.68** | — |

Totals include text encoding, prefill, KV management, lookup, rejected work, head input conversion, scoring, verification and text decoding. The decode column includes scoring. Setup, warmup and independent checks are outside request time. All arms emitted the same 320 IDs per round and had identical committed hidden-state hashes. The 192 measurements represent 16 prompt pairs, with each method timed twice per prompt.

Savings equal 100 × (1 − combined elapsed / control elapsed). The bootstrap resampled eight prompts within each stratum 10,000 times, pairing all methods and both rounds. The comparison against serial 02 was primary. The remaining intervals are exploratory, with no multiplicity adjustment. These estimates describe the small selected workload. They do not quantify differences across hosts, server loads or production traffic.

[Request times and token IDs](receipts/timing.json) · [Paired estimates](receipts/summary.json) · [Offline verifier](verify.py)

## Where the time went

| Workload | Combined vs serial 02 | Combined vs serial dense | Extra accepted / wasted positions per pass |
| --- | ---: | ---: | ---: |
| Eight books | 3.99% (1.22 to 6.66) | 0.30% (−4.56 to 5.43) | 4 / 20 |
| Eight instructions | 15.41% (1.17 to 30.05) | 20.12% (7.96 to 33.47) | 37 / 2 |

Across all prompts the combined decoder used 279 forward calls to emit 320 tokens, computing 342 positions including discarded work. Copying, code, summarization and pattern continuation supplied 37 of the 41 accepted extra positions. Removing the copying prompt alone reduced savings against the primary control to 6.77%. Removing all four instructions that accepted drafts reduced it to 1.87%. The latter is a post hoc sensitivity check chosen using observed acceptance.

The serial tiled port saved 2.01% (0.02 to 3.81) versus serial 02. With drafting on both sides, the tiled advantage over 02 varied from +5.21% in the first round to −0.25% in the second. Adding drafts to dense scoring already saved 7.70% (2.71 to 13.04). These effects are not additive.

## Isolated scorer

Three further rounds replayed the same 320 generated states in shuffled order. Each method had an eight-state warmup per round. Units are milliseconds per decision.

| Scorer | Median | Mean | p95 | Mean rows screened | Mean full scores |
| --- | ---: | ---: | ---: | ---: | ---: |
| 02-style | 10.51 | 16.93 | 40.75 | 149,012 | 18,336 |
| Tiled | 10.25 | 15.86 | 37.55 | 148,957 | 15,311 |
| Native dense | 17.34 | 17.97 | 20.70 | — | 151,936 |

The isolated median reduction against 02 was only 2.49%, down from 27.9% in the smaller study. The tiled screen skipped about 2% of rows and then refined roughly 10% of the vocabulary. The mean full-score count was 28,422 on books and 2,200 on instructions. **Dense had the lowest p95.** The full matrix remains resident, and difficult inputs can require both a nearly complete compressed scan and many original scores.

Geometry construction took 65.22 seconds from frozen inputs. The main process spent another 5.07 seconds preparing both heads, including 2.39 seconds packing the tiled index. Its peak RSS was 5.39 GiB with all comparison methods resident. Each packed int8 matrix uses 296.75 MiB. Both certified arms share an additional 1,187 MiB float32 copy of the tied weights for refinement. Loading, dev state collection and geometry construction are one-time costs and can outweigh the savings for short runs.

[Isolated summary](receipts/heads.json) · [2,880 raw timings](receipts/heads.csv.gz) · [Geometry](receipts/geometry.json)

## Exact scoring and runtime compatibility

The two certified implementations operate on the same BF16 hidden state and weights, widened exactly. The [independent computation](audit.py) evaluated every row of the original matrix for each of 320 states, then recomputed the top contenders with integer arithmetic. All 320 IDs agreed. The smallest exact lead was 0.00412. None of these decisions required an exact fallback in the timed kernel. Six regression tests also exercised ties, subnormal differences, the wider screen and its cutoff, invalid inputs, repeated suffixes and projection shapes.

The default short-batch Transformers path produced different hidden states at different batch widths on a dev sequence. For example, processing four positions together changed 21,190 of 24,576 BF16 coordinates over twelve positions relative to single steps. A fixed projection reduction order and per-position attention over the causal prefix removed this discrepancy in the [width check](receipts/drift.json). That engineering change is shared by the six timed arms.

| Alternative prediction on the same histories | Top-1 differences out of 320 | Largest absolute logit difference vs exhaustive scores |
| --- | ---: | ---: |
| Native dense BF16 dot, FP32 result on common states | 0 | 0.00000546 |
| Transformers BF16 projection on common states | 6 | 0.1749 |
| Unmodified serial Transformers trunk and BF16 head | 6 | 0.5341 |

Five of the six changed positions were common to both Transformers comparisons. All were on book prompts. The full stock path also changed the hidden states by up to 3.0 in a single coordinate. The [per-position audit](receipts/audit.json) feeds the same previous tokens after a disagreement to isolate individual decisions. This is a numerical compatibility check, with no ground-truth measure of linguistic quality.

When allowed to follow its own greedy predictions, [stock Transformers](receipts/stock.json) produced **11 of 16 identical 20-token continuations**. All eight instruction outputs matched. Five book outputs diverged after shared prefixes of 4, 11, 14, 15 and 4 tokens. Every stock output token was checked against the corresponding logit argmax. The stock check is separate from the performance comparisons. Users requiring the exact default Transformers output should keep the original numerical path.

## Interpretation

The primary speed result transferred to a 1.7B model on this host. The incremental case for the custom index is weaker. A dense head with the same prompt lookup was within 2.41% on total elapsed time, had lower isolated tail latency, and avoids the index build and storage. For a deployment trial, start with verified prompt lookup on representative traffic and track how often proposed tokens survive. Benchmark the index separately if scorer latency or exact final-layer ranking justifies it. Longer contexts, sampling, GPU serving, other batch sizes and other checkpoints remain untested.

Prompt lookup and integer screening both have [published precedents](PRIOR_WORK.md). This is a transfer study of a specific implementation. The [execution notes](README.md#execution-notes) cover the one-tile discrepancy in the protocol description, a wrapper error after all timing records were saved, and the discarded sampling invocation. The frozen algorithms and measured rows were retained.
