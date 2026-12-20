# TGR-READOUT-05 · Learning a row format during greedy decoding

**Use this only for a monitored trial on repeated row transformations.** On 12 preselected record-transformation prompts, row transfer saved **18.35%** of elapsed time against the fastest matched control (paired 95% interval **5.10–30.07%**). In a separate comparison it saved **20.66%** against the upstream Arctic suffix tree (9.30–32.21%). On eight other prompts it took **13.20% longer**. Only two primary outputs matched the requested format as exact prefixes. The speedup preserves the model's mistakes too.

[Implementation and worker](README.md) · [Algorithm and numerical assumptions](ALGORITHM.md) · [Prior work](PRIOR_WORK.md) · [Raw measurements](receipts/) · [Recomputed estimates](receipts/results.json)

![Paired time savings and uncertainty on table and other prompts](receipts/latency.svg)

## What changed

The decoder observes a repeated layout in the user message. Once the model has emitted part of its answer, the decoder identifies which cells were copied, in what order, and which literals connect them. It substitutes fields from the next rows, retokenizes across the join and stops where equally supported proposals disagree. For example, after seeing `Phoenix/Arizona` followed by a newline, it can propose `Hartford/Connecticut` from a table whose columns are in the opposite order. It needs no prepared format library or stored completions.

The standard greedy target verifies up to seven draft tokens and one more decision on each call. It returns only target choices. A failed prediction discards the corresponding unverified cache entries. Without a usable template the decoder falls back to the short suffix method from 04. [The ablation](propose.py) runs that fallback alone.

[Replaying every paired run](receipts/replay.json) from committed prefixes reconstructed all 200 sets of proposal counters. In a primary pass, 35 template proposals supplied 213 draft IDs, of which 184 were accepted. The remaining 43 accepted IDs came from the suffix fallback. Of the 31 template drafts with at least two accepted tokens, **21 accepted sequences had never occurred as a contiguous span anywhere in the available history**. In the capital example all seven IDs for the second line were accepted. A single copy from any starting point in the same history could supply only the first ID. This diagnostic does not limit algorithms allowed to combine spans or use a different draft schedule.

A second [post-hoc test](ALGORITHM.md#how-much-can-one-literal-copy-do) gave an oracle the entire answer, free choice of any single historical substring, and the same width and bonus rule. On capitals the fewest possible calls were **22**, versus **9** observed for transfer. On industry counts the figures were 10 and 9. On the other ten prompts the oracle was better, for **113** calls overall against transfer's **157**. This is a call bound for a restricted proposal family. It is neither a runnable competitor nor a latency bound.

Template-based drafting already appears in PROMTEC. Lookup, speculative verification and programming by example all have precedents. The contribution tested here is inferring adjacent-row substitutions from the current verified prefix and checking token-level agreement across plans. The [prior-work review](PRIOR_WORK.md) and comparisons support a specific implementation difference. They cannot establish priority across the field.

## Frozen test

The [primary protocol and executable fixtures](https://github.com/patrickdugan/TranscendgramReals/tree/82c39538cbee3607ad0c1729232352d3734e7f5d/research/certified_token_readout/readout05) were committed before running the panel. There were 12 different tables, each with 10 source rows, 154–359 framed input tokens and a cap of 32 new tokens. Eight other requests, including filtering, comparison, code and translation, had a 24-token cap. All reached their caps. Each method produced 384 primary and 192 other tokens per pass. [Source records](cases.json) include row indices and license tags. [Source verification](sources.py) reproduced all 14 tables from the pinned Vega collection.

All matched runs used the same Qwen3-1.7B checkpoint, BF16 packed verifier, chat template, full output head, greedy stopping rules, four threads on one AMD EPYC 9V74 and batch size one. Each prompt was run twice with randomized method order reversed on the second pass. Positive savings mean less total wall time for the proposed method.

| Primary method | ms / output token | Median / p95 request, s | Target calls per pass | Draft IDs accepted / proposed | Time saved by transfer, 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Row transfer** | **90.62** | **2.74 / 3.90** | **157** | 227 / 307 | — |
| First matching 2- or 1-gram | 110.99 | 3.28 / 5.28 | 189 | 195 / 865 | 18.35% [5.10, 30.07] |
| Short suffix only | 122.56 | 3.82 / 4.87 | 272 | 112 / 253 | 26.06% [17.94, 33.77] |
| Longest recent suffix, overlap allowed | 125.98 | 4.00 / 5.24 | 244 | 140 / 683 | 28.07% [18.61, 36.55] |
| Serial, packed | 155.34 | 4.95 / 5.61 | 384 | 0 / 0 | 41.66% [36.84, 46.63] |

The primary statistic uses total transfer time divided by the minimum total control time. We resampled whole prompts 10,000 times, retaining both rounds and all methods together and selecting the fastest aggregate control again on each draw. The reported intervals are percentile intervals. Transfer took **69.60 s** against **85.24 s** for first-match lookup over both passes. Savings were 17.94% and 18.76% by round. It beat all controls on 8/12 prompts. Even choosing the cheapest control separately for each prompt after timing left 16.81% savings [4.47, 27.68]. Transfer took 25.5% longer than the best control on the electricity table. These intervals describe variation among selected prompts. They do not estimate variation across machines, versions or customers.

**Other prompts.** First-match lookup used 87.01 ms/token versus transfer's 98.49. The interval for time saved was −28.06% to −6.45%. No row-transfer draft was used on these eight prompts. The inherited short suffix fallback was itself slower than first-match lookup. On all 20 prompts combined the estimate was +9.47% [−2.83, +20.16]. There is no reliable broad win.

### Independent controls

The [supplement](https://github.com/patrickdugan/TranscendgramReals/blob/892adc7d28e55a253f98296dde27adec07c4b4ee/research/certified_token_readout/readout05/SUPPLEMENT.md) was specified during the stock run before observing timed row-transfer results. The [later code](https://github.com/patrickdugan/TranscendgramReals/tree/4cb6b5486934918044d480fc8647dc9a21510f1b/research/certified_token_readout/readout05) adds an external draft adapter. The primary run used the original frozen implementation.

- The [upstream Arctic suffix tree](arctic.sha) ran with default depth 64 and default probability and length settings, a seven-token ceiling and no cross-request reuse. In one separate randomized round of 12 pairs it took 41.70 s (225 calls) against 33.09 s (157 calls) for transfer. Transfer won 10/12. Both used the same packed target. This tests the upstream local chain policy, with no claim about its distributed serving system or tree verification.
- Stock serial Transformers took 285.74 ms/token on the primary prompts. Its built-in prompt lookup took 191.22 ms per emitted token, including excess output. It exceeded the selected budget on 4/12 primary and 2/8 other prompts, by 13 tokens in total. All shared prefixes agreed. These separate one-pass timings use different execution paths and are excluded from the primary comparison. The built-in assisted path did not retain logits. The serial reference did.

## Cost and fidelity

Elapsed time covers chat formatting and encoding, prompt inspection, prefill, every draft and verification, cache trimming, greedy selection and text conversion. Checksums are computed after timing. Setup and transport are separate. Mean time to first logits on the table panel was 1.110 s for transfer versus 1.096 s for first-match lookup. Planning including encoding averaged 6.97 ms versus 1.62 ms per request. Request percentiles come from just 24 measurements per primary arm.

**Every scored position computes all 151,936 logits.** Transfer evaluated 464 output vectors for 384 emitted tokens per pass, including 80 discarded positions. First-match lookup evaluated 1,054. Serial evaluated 384. The kernel shares weight reads over several positions. Proposal quality determines how often those extra positions help. The speed result concerns end-to-end greedy decoding. It does not demonstrate sublinear vocabulary search. No retraining or QPU was used.

The [04 run](../readout04/REPORT.md) changed some stock decisions. Here, short projections follow the single-position BF16 accumulation order and each attention query sees its own causal prefix. Across 200 paired runs and 24 Arctic comparison runs, all IDs and SHA-256 digests of the ordered BF16 logit vectors matched the stock serial reference. The primary and secondary panels together contain 576 reference positions. Repeated checks on those positions are dependent. Equality is empirical on this host.

## Does the output do the job?

The [post-hoc rubric](replay.py) builds a canonical answer for each table. Only the capitals and industry-count responses were exact prefixes (2/12). For flights, Qwen included an extra origin. For migration, it returned longitude before latitude. A character-exact score is sensitive to spacing, and a correct prefix still leaves the rest untested. On the two matching prompts, transfer saved 49.85% against first-match lookup. On the remaining ten, savings fell to 9.25%. These are descriptive subsets identified after the run.

After seeing the prefix failures we [fixed six additional jobs](https://github.com/patrickdugan/TranscendgramReals/blob/24bcd6ce97823a7aea474a42c87353cb813c5eb6/research/certified_token_readout/readout05/COMPLETE.md) with five new synthetic rows and one worked example each. All six reached EOS, totaling 155 IDs per method. [Every response](receipts/complete.jsonl) matched stock in text, IDs and BF16 logit hash. The single randomized pass took 8.57 s for transfer, 19.02 s for Arctic, 19.43 s for the short suffix and 34.54 s for stock. These are exploratory totals.

**Strict task success was 0/6** after stripping whitespace only at the end of the response. Five answers contained extra spaces at line endings and one inserted blank lines. A post-hoc check ignoring blank lines and trailing spaces on individual lines found all five records correct and in order on all six jobs. We did not normalize the generated text or revise the strict score. For a known deterministic conversion a direct formatter is preferable.

## Operating evidence and limits

Packing plus preflight took 4.06 s after model loading. Peak process RSS in the matched benchmark was 6.90 GiB against 4.30 GiB for the separate stock process. The local worker verifies checkpoint files, bounds requests, uses isolated caches and has a stock-only rollback switch. In optional shadow mode it returns stock on a mismatch and disables acceleration for subsequent requests. Checking every request incurs an additional reference generation.

All [17 tests](receipts/tests.txt) passed, including synthetic cache rollback at every rejection position, early EOS, cancellation, invalid input, forced shadow divergence and native projection tests. [Full-model stress checks](receipts/stress.json) showed zero changed BF16 elements in prefill states, hidden states and logits for 16 forced positions at each block width 1–8. Six further generations, including Unicode, a 1,528-token input, a one-token output cap and a repeated request, matched the reference across 25 positions. Peak RSS in this stress process reached 7.73 GiB.

The [process smoke test](receipts/smoke.json) exercised two fresh processes, full shadowing and explicit stock mode. Both rejected invalid records and served subsequent valid ones. Startup through the ready message took 10.59 s accelerated and 6.66 s stock, including checkpoint verification.

In a separate [worker process](receipts/service.json), a client sent the 12 table jobs in forward and reverse order with shadowing off. All 24 returned stock-identical IDs without falling back. Client timing, from request serialization through reply parsing, averaged **93.85 ms per output token**. Median request time was 2.97 s and p95 was 4.25 s. Process startup took 12.42 s. RSS after each pass was 6.89 and 6.88 GiB, with 6.90 GiB peak. This short sequential check cannot establish a service-level objective or rule out slow memory growth.

**Deployment boundary.** These results support a local, single-consumer trial on the tested CPU and immutable software stack. Apply output validation and keep rollback enabled. Production traffic, long-duration stability, concurrency under load, GPU throughput, sampling distributions and other model families remain untested. The work does not establish general production readiness or a universal advantage over existing decoders.
