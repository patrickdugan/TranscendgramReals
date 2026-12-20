# TGR-READOUT-02 · A tighter bound skips 28% of StoryLM rows

**The 25% target held on fresh passages.** The new search skipped **2,843 of 10,000 token rows** on average, or **28.43%** (paired-book bootstrap 95% interval 27.79–29.13%). Every book averaged at least 27%. Of 448 individual queries, 306 skipped a quarter or more. All certified decisions matched the integer oracle. The main cost was higher index construction time and peak memory.

[Protocol frozen before scoring](https://github.com/patrickdugan/TranscendgramReals/tree/05ddcb09d1116ecd1753b42183495042d315835b/research/certified_token_readout/readout02) · [Arithmetic audit](AUDIT.md) · [Reproduction](README.md)

## The measured difference

The old index tested a sphere for each group. The new one sorts rows once by distance from a common center in a coordinate system chosen on dev states. Each successive block has a smaller enclosing ellipsoid. Once the bound falls below a known token score, the entire remaining tail can be skipped. One early high-precision dot tightens that score. The [dev sweep](receipts/dev.json) chose a 40% subset to construct the StoryLM index and 50% for the tiny head.

**StoryLM, 10,000 × 512, single CPU thread, 448 fresh states.** “Full” counts original-row dots including any early dot. KiB includes summaries and mapping. Times include search and refinement. All comparators ran again on this host.

| Method | Rows touched | Full | Logical KiB | p50 µs | p95 µs |
|---|---:|---:|---:|---:|---:|
| Native float32 | 10,000 | 10,000 | 20,000 | 348.03 | 473.16 |
| Bounded binary64 | 10,000 | 10,000 | 20,000 | 963.46 | 1,165.42 |
| All-row adaptive | 10,000 | 122.20 | 5,401 | 91.90 | 245.68 |
| 01 norm order, 128 | 9,301 | 99.75 | 5,190 | 96.32 | 207.20 |
| New order and early dot, pruning off | 10,000 | 17.78 | 5,231 | 93.76 | 145.18 |
| New bound, early dot off | 7,616 | 89.47 | 4,716 | 80.56 | 182.97 |
| **New bound and early dot** | **7,157** | **12.06** | **4,322** | **69.91** | **99.51** |

The new bound plus early dot pruned 89.34 of 313 groups on average. It beat the matched pruning-off control in seven of seven rounds. The ratio of mean round medians was **0.748** (paired round bootstrap 95% interval 0.741–0.757). Without the early dot the bound skipped 23.84%. On the original 01 passages, the combined search skipped 28.03% with a median of 71.24 µs. This comparison covers only the head.

**Setup matters.** StoryLM index setup took 902 ms versus 19 ms for all-row adaptive. The new process used 144 MiB resident and 207 MiB peak versus 54 MiB for adaptive. Its persistent array payload was 25.32 MiB including the full weights. Python workspace and allocator retention contribute to the process figures. These measurements favor repeated queries against a resident index. No model training took place.

## Tiny decoder

The 512 × 64 head skipped **36.38%** of rows (95% interval 36.06–36.74%) on 896 fresh states, yet its median matched dense at 2.344 µs and trailed 01's 2.284 µs. The original selective decoder took **20.76 µs/token** with the new method and **20.91** with dense. The time ratio interval of **0.968–1.018** includes parity. Each method used the same 53,760 tokens, 5,376 routed calls, 43,188 local projections including catch-up, and resident 18,619,876-byte suffix table. The stream still computes every suffix prior. No whole-decoder speedup is established.

Across the fresh and replayed heads there were **zero certified disagreements and zero exact fallbacks**. Rounded float32 separately agreed on these cases. The tests include examples where it differs. Exact top-1 does not guarantee sampling, probabilities or log-loss. Intervals describe seven books or seven timing rounds on this machine. The fresh passages are in the same works used in 01.

## Independent IBM gate

On 3,072 new compass states, each evaluated at 32 paired frozen starts, ideal phase scored **85.98%**, matched sine **86.24%** and local-phase refit **85.32%**. Phase minus sine was **−0.27 percentage points** (crossed 95% interval −1.11 to +0.58). Phase trailed sine on all three panels and won 11 of 32 starts. Phase minus local refit was +0.66 points (−0.05 to +1.46). These new continuations share the held-out six-step roots with the earlier experiments. Neither comparison cleared the gate. **No IBM query, jobs, shots or QPU seconds.**

[StoryLM results](receipts/story-fresh-heads.json) · [Tiny results](receipts/tiny-fresh-heads.json) · [RAM and build](receipts/story-ram.json) · [Stream](receipts/stream.json) · [Phase](receipts/phase.json) · [All raw receipts](receipts/)
