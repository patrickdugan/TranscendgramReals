# TGR-READOUT-03 · Faster verified greedy generation on one CPU thread

[Protocol frozen before scoring](https://github.com/patrickdugan/TranscendgramReals/blob/a2d9402b0bbb2003a982ad604dd102730c8c1aba/research/certified_token_readout/readout03/PROTOCOL.md) · [Reproduce](README.md) · [Arithmetic and causal checks](AUDIT.md) · [Raw measurements](receipts/)

**Total time per generated token fell by 7.99% in the primary run and 7.02% in a repeat**, relative to the previous serial certified decoder. The combined method won on six of seven books in each run. All 646 greedy IDs agreed with an independent integer computation. This is a warm, batch-one CPU result for a particular frozen StoryLM checkpoint.

The most useful first change is **verified prompt lookup**. Adding it to the previous scorer alone saved 5.70% and 6.24%. The new scorer was faster in isolation, but its incremental end-to-end benefit with drafting enabled is uncertain. A two-qubit search control provided no reason to use IBM hardware.

## What changed

1. **Screen 64 token rows together.** Store the int8 weights with one candidate per vector lane. For each input, compute exact upper bounds on candidate scores in this layout. Refine one promising row from the first 6,144 and binary search the [02 nested radii](../readout02/AUDIT.md) to discard a tail of rows. Refine all remaining contenders that can still win. Resolve ambiguous results with exact rationals. [Implementation](tiles.cpp)
2. **Check short drafts in one pass.** Look up the longest repeat of the current token suffix in the committed history. A two-token match proposes one more token, a three-token match proposes two, and longer matches propose three. Reuse each Transformer weight load across those positions and the current one. Emit each verified greedy choice, stopping at the first correction or EOS. This adapts prompt-lookup speculative decoding. [Implementation](decoder.cpp)

No model parameter or target probability was fitted. Three separate dev books supplied the geometry and the [tile selection](receipts/dev.json). The primary test used [14 fixed prompts](receipts/prompts.json), each 32 tokens, at token offsets 0 and 768 of the final quarter of seven [literary works](../README.md#sources-and-splits). These books are held out from calibration and were used in earlier readout studies. Seven continuations reached EOS and seven reached 64 outputs. All runs used these same histories.

## Timing an entire request

Microseconds per emitted token, computed as total elapsed time divided by total emitted tokens. Each column covers five rounds. Total charges BPE encoding, cache allocation, prefill, draft lookup, all accepted and rejected forward work, scoring, verification and converting the output to text. Decode is the native generation loop alone. Loading, one-time indexing, warmup and the independent audit are separate.

| Decoder | Total | Repeat total | Decode | Repeat decode |
| --- | ---: | ---: | ---: | ---: |
| Serial dense float32 | 3,245.5 | 3,259.2 | 2,809.5 | 2,836.7 |
| Serial 02, primary control | 2,564.8 | 2,624.4 | 2,144.4 | 2,193.1 |
| Serial 03, tiled | 2,495.0 | 2,567.9 | 2,076.5 | 2,148.3 |
| 02 with the same variable drafts | 2,418.6 | 2,460.8 | 1,985.8 | 2,036.5 |
| Tiled with fixed three-token drafts on a bigram match | 2,372.8 | 2,467.8 | 1,947.1 | 2,039.6 |
| **Tiled with variable drafts** | **2,359.9** | **2,440.2** | **1,929.9** | **2,014.9** |

The following percentages equal 100 × (1 − combined total / control total). Negative values favor the control. Each 95% interval resamples the seven books in pairs across arms 10,000 times, preserving both prompts and all rounds. The repeat changes timing order and bundles the heads in a single library on the same host. It contributes no new books.

| Control | Time saved, primary (95% CI) | Time saved, repeat (95% CI) |
| --- | ---: | ---: |
| Serial 02 | **7.99% (4.40 to 10.40)** | **7.02% (3.58 to 9.84)** |
| Dense float32 | 27.29% (25.03 to 29.51) | 25.13% (21.99 to 27.22) |
| Serial 03 | 5.42% (3.46 to 7.05) | 4.98% (1.75 to 7.09) |
| 02 with the same drafts | 2.43% (−0.84 to 5.28) | 0.84% (−0.39 to 2.15) |
| Tiled with fixed drafts | 0.54% (−0.78 to 2.29) | 1.12% (−1.60 to 3.75) |

As a separate component check, serial 03 alone saved 2.72% (−0.27 to 5.11) and 2.15% (0.11 to 3.91) versus serial 02. Drafting on 02 alone saved 5.70% (2.27 to 10.00) and 6.24% (3.68 to 8.13). The primary comparison was fixed in advance. Treat other intervals as exploratory given the six methods and seven books.

A [clean replay of the repeat command](receipts/replay.json) also saved 6.83% (4.06 to 8.94) against serial 02. This supplementary check used the same inputs and shuffle seed as the repeat after a [wrapper edit](README.md#provenance).

Per pass through the 14 prompts, variable drafts took **590 batches for 646 outputs**, with 56 extra accepted positions and 49 discarded positions. Fixed drafts took 586 batches and discarded 132 positions. Smaller wasted work did not establish faster wall time versus fixed drafts.

[Primary request measurements](receipts/online.json) · [Repeat](receipts/repeat.json) · [IDs, state hashes and PyTorch checks](receipts/checks.json)

## Cost of just the output projection

Each run shuffled the same 646 generated hidden states over seven rounds. Entries give median / p95 microseconds including input validation, quantization, bounds, filtering and final scoring. The independent oracle ran outside the timer.

| Method | Primary | Repeat |
| --- | ---: | ---: |
| Dense float32 | 343.00 / 400.80 | 326.47 / 455.11 |
| Exhaustive guarded binary64 | 958.08 / 1,047.19 | 978.62 / 1,311.78 |
| All-row int8 screen, 01 | 96.24 / 152.80 | 92.30 / 207.77 |
| Previous 02 | 73.83 / 97.52 | 72.40 / 110.60 |
| Tiled, tail cutoff disabled | 59.35 / 81.94 | 64.50 / 103.14 |
| **Tiled with cutoff** | **53.24 / 70.45** | **51.44 / 86.61** |

The median fell by 27.9% and 29.0% versus 02. The new layout screened slightly **more** rows, averaging 6,931 of 10,000 versus 6,896. It needed 5.99 radius probes versus 216.51 and 7.10 full row scores versus 7.82. Mean logical reads were 4.24 versus 4.28 MB. The all-row tiled control shows that most of the isolated improvement survives without tail pruning. No exact fallback was needed on the generated states.

The tiled index took 0.930 s to build from frozen weights and calibration inputs in the first run. Its isolated Python process used 144 MiB resident and peaked at 207 MiB, similar to 02. Dense used 49 MiB. Full weights remain resident. A short-lived process can lose the warm latency savings to construction. These are head process footprints and logical read estimates, separate from whole-model RAM and physical memory traffic.

[Primary head summary](receipts/heads.json) · [Repeat](receipts/heads-repeat.json) · [Primary raw rows](receipts/heads.csv.gz) · [Repeat raw rows](receipts/heads-repeat.csv.gz)

## Quantum contrast and hardware decision

Can one Grover iteration help find a better token among the first four surviving challengers? Of 646 positions, 187 had at least four. **186 groups had no improvement.** One had a single improvement, already first in scan order. In four further cases the incumbent was wrong but the actual winner lay outside the four. A hit means improvement in the group, with no global certificate.

| Method | Probability of finding an improvement per eligible group |
| --- | ---: |
| One uniformly random classical probe, expectation | 0.134% |
| First classical probe | 0.535% |
| Ideal two-qubit Grover iteration | 0.535% |
| Simulated shots, 512 per group | 0.535% |
| Classical choice from the already constructed mask | 0.535% |

The two-qubit circuit encodes the challenger index with Hadamards. **The classical host already computed every one of the four scores** and compared it to the anchor to construct each marking oracle, costing 748 comparisons across 187 groups. Given those masks, choosing a marked index or finding an empty set is immediate. Each measured proposal can be checked with one mask lookup. Without that table, even a single proposal would require a score check, and failed probes cannot certify absence. The classical readout still needs to handle the remaining challengers.

[Qiskit ideal statevector simulation](quantum.py) checked all 16 masks against the analytic probabilities. The simulator then drew 95,744 samples in total using the cached distributions. Its construction and simulation timings are per distinct mask, with no physical timing interpretation. This control supplies no quantum decoding speedup. Hardware noise cannot remove the existing classical scoring cost. **No IBM backend or balance query, job, paid fallback or QPU time.** Hardware layout, usage uncertainty and job IDs do not apply.

[Groups and masks](receipts/challenges.json) · [Circuit depths, gates, probabilities and simulated hits](receipts/quantum.json)

## Scope

One pinned CPU thread on an AMD EPYC 9V74 with AVX-512 VNNI, one frozen 10,000 × 512 projection and one short generation workload. All certified methods had identical native states and tokens. The maximum absolute difference from PyTorch hidden states on matching histories was 8.58 × 10⁻⁶ with zero top-1 changes. Exactness covers the greedy projection given the native binary32 input. Sampling, full distributions, other models, long contexts and accelerator performance remain untested.
