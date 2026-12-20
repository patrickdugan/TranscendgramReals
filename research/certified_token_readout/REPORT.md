# TGR-READOUT-01 · Can certification skip token rows?

**Verdict — expands beyond 512, with modest row savings.** On StoryLM's 10,000 × 512 head, the configuration chosen for low logical traffic skipped **688 weight rows per query (6.88%)** on average. It returned the exact winning token on all 448 fresh states. Its median was **85.83 µs** versus **272.80 µs** for native float32 and **90.27 µs** for int8 screening of every row. Most of the 3.18× head speedup came from compression. Grouping lowered the all-row screen's median by 4.93% and was faster in each of seven rounds. Over 93% of token rows still needed a score.

[Code, fixtures manifest and dev choices before held-out timings](https://github.com/patrickdugan/TranscendgramReals/tree/a8cb4d97070deaeb2afe13d59ef762f3d833c216/research/certified_token_readout) · [Methods and reproduction](README.md) · [Numerical audit](AUDIT.md)

## Results

One pinned CPU thread with 64 warmups before each method in each of seven shuffled rounds. Latencies are pooled single-query quantiles. Counts and logical reads are means. “Rows” counts distinct token weights touched at either precision. “Full” counts original-row dot products, including refinement. “Read” gives logical row KiB followed by KiB including summaries, ID map and priors. RSS and peak include the isolated harness and fixtures. Build includes weight validation, packing, sorting and summary construction as applicable.

### StoryLM · 448 unseen states

| Method | p50 / p95 µs | Pruned groups | Rows | Full | Read KiB | RSS / peak MiB | Build ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native float32 | 272.80 / 384.10 | — | 10,000 | 10,000 | 20,000 / 20,000 | 52.3 / 52.3 | 2.08 |
| Bounded binary64 | 956.13 / 1149.22 | — | 10,000 | 10,000 | 20,000 / 20,000 | 50.9 / 50.9 | 1.94 |
| All-row adaptive | 90.27 / 225.23 | — | 10,000 | 147.44 | 5451 / 5451 | 55.8 / 55.8 | 10.30 |
| Token order, 8 | 208.74 / 373.09 | 9.42/1250 | 9924.7 | 145.62 | 5409 / 7918 | 59.7 / 59.7 | 17.74 |
| Norm order, 8 | 201.30 / 364.52 | 107.43/1250 | 9140.5 | 116.98 | 4947 / 7493 | 58.2 / 58.2 | 18.19 |
| Norm order, 128 | **85.83 / 181.48** | 6.13/79 | 9312.2 | 122.97 | 5048 / 5243 | 57.5 / 57.5 | 24.04 |

The initial center-radius bound skipped at most 0.72% of StoryLM rows on dev. The single alternative sorted packed rows by weight norm offline to put similar high-norm rows together. Blocks of eight skipped the most test rows (8.59%), but 1,250 summary dots and 2.57 MB of summaries per query made them slower than plain adaptive. Blocks of 128 paid 79 summary dots and 162,424 summary bytes. Including refinements, that is about **9,514 dot products** per query. The full matrix stays resident. Setup for this arm took 13.74 ms longer than adaptive, so the timing advantage matters mainly with repeated use.

### QTP-10 · 896 unseen states, 512 × 64

| Method | p50 / p95 µs | Pruned groups | Rows | Full | Read KiB | RSS / peak MiB | Build ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native float32 | 2.41 / 2.58 | — | 512 | 512 | 128 / 132 | 33.7 / 33.9 | 0.046 |
| Bounded binary64 | 7.96 / 8.31 | — | 512 | 512 | 128 / 132 | 32.2 / 32.3 | 0.046 |
| All-row adaptive | 2.64 / 2.82 | — | 512 | 0.50 | 40.1 / 44.1 | 33.8 / 34.0 | 0.082 |
| Token order, 8 | 3.18 / 3.82 | 16.21/64 | 382.3 | 0.50 | 30.0 / 50.0 | 33.7 / 33.9 | 0.117 |
| Norm order, 8 | 3.02 / 3.24 | 21.72/64 | 338.3 | 0.50 | 26.6 / 47.7 | 32.2 / 32.4 | 0.218 |
| Token order, 128 | **2.13 / 2.66** | 0.93/4 | 393.6 | 0.50 | 30.9 / 35.4 | 33.8 / 33.9 | 0.125 |

**Checks.** The [original replay](receipts/replay.json) reproduced the 355,059 routed decisions, every survivor histogram and the 76.5788% int8 decision rate. The independent integer oracle found zero disagreements. On both fresh heads, all certified methods had **zero oracle disagreements and zero exact fallbacks**. Rounded native float32 separately matched the oracle on all measured states. A synthetic near tie in the tests changes the float32 winner, demonstrating why this agreement is insufficient for certification.

## Whole selective decoder

On the seven original QTP-10 test books, each arm processed 53,760 tokens with 5,376 calls and 43,188 local projections including catch-up. All used the same resident 18,619,876-byte suffix table. Every lookup still computes all 512 priors. The timed path includes routing, hidden-state work, calibration and greedy ID, plus amortized whole-book encoding. All methods matched the independent oracle at every routed position and agreed elsewhere.

Mean µs/token was **21.59 dense**, 21.71 bounded, 20.99 adaptive, 21.08 token order 8, 22.45 norm order 8 and **20.95 token order 128**. The paired book bootstrap 95% interval for the last arm's time ratio to dense was **0.9332–1.0006**. The small stream gain is inconclusive. StoryLM timings cover its head only. Exact top-1 gives no guarantee about probabilities, sampling or log-loss.

[Head summaries](receipts/heads.json) · [StoryLM raw](receipts/story.csv.gz) · [Tiny raw](receipts/tiny.csv.gz) · [Stream windows](receipts/stream.json) · [Dev sweep](receipts/dev.json) · [Environment](receipts/environment.json)
