# Algorithm and correctness boundary

## How a draft is built

The [proposal code](propose.py) has no access to the target's uncommitted predictions. It receives the user string, committed response IDs, tokenizer and remaining proposal budget.

1. Split the user text on each of four candidate column separators. Take the longest run with constant arity, 2–16 fields and 3–128 lines. Keep the header as a possible row. Count exact cell frequencies. This heuristic does not parse quoted CSV or require a supplied schema.
2. Decode the committed answer. A completed line is one possible repeated unit. For an inline format, the occurrence of the following row's value from the same column can mark a new cycle. Require an anchor unique in the input table, and prefer nonoverlapping longer whole-cell matches. Literals between matched fields stay intact. Ignore partial Unicode and unsupported spans.
3. Substitute the following rows into these slots, in order, for up to four rows. Only keep hypotheses compatible with every character already emitted. Prefer recent boundaries, then more slots, then greater matched length. Consider at most 64 consistent plans. Retokenize the combined text. Reject a changed prefix, a tokenization seam that invalidates a committed ID or a proposed EOS. Take the shared token prefix of equally scored, viable plans.
4. When no plan survives, use the earlier short suffix policy. On each call cap the draft at seven tokens and reserve a final correction or bonus position. The matched ablation uses only this fallback.

The header and ambiguous fields can yield bad plans. They cost time and verifier work, and never bypass the target. Examples and traces in [replay.json](receipts/replay.json) are derived after the fact. No prompt is looked up by its fixture index at inference.

## Why speculative errors can be discarded

After prefill, emit the first target choice. At the next iteration the KV cache represents all committed tokens except the most recent one. Feed this last token followed by a draft of length m. Prediction j is computed causally from the committed history and only the first j draft IDs. If the first j IDs match the target's greedy decisions, that prefix is exactly the serial prefix. Commit the matching run, then commit the target correction at the first disagreement, or one bonus choice when every draft token matched. Stop immediately at EOS. Crop the cache to exclude the correction and any rejected or unexamined draft, which restores the invariant. This also works for an empty draft. Every call makes progress and the reserved position prevents budget overflow.

This induction assumes each verifier position gives the same greedy decision as running the target separately. It does not prove equivalence between arbitrary floating-point kernels. The original 04 implementation failed that stronger condition on some BF16 outputs.

## Numerical boundary

- The original weights, tokenizer and stock model stay available for reference and rollback. [backend.py](backend.py) builds a separate inference module hierarchy sharing the immutable parameters. It packs 196 bias-free trunk projections plus the tied output head. It delegates long prefill matrices to the original linear layers.
- For short inputs [packed.cpp](packed.cpp) computes every row, with 64 output rows per tile. It reuses each pair of BF16 weights across up to eight positions, accumulates BF16 dot products into float32 in groups of 512 input coordinates, adds the partial sums in order and rounds to BF16. This was calibrated against oneDNN 3.7.1 single-position projections on the named CPU. No vocabulary shortlist, head pruning, weight quantization or probability approximation is used.
- After prefill, attention uses one query at a time with keys and values truncated to that query's causal prefix. This avoids a different softmax shape and accidental exposure to later candidates. The remaining Qwen operations and rotary positions come from the pinned Transformers implementation.
- Startup compares a calibration sequence at widths 1, 2, 4 and 8. [stress.py](stress.py) separately checks every width, including irregular final blocks. [bench.py](bench.py) hashes the raw BF16 bit patterns of every committed 151,936-way logit vector, in position order, and checks the stock argmax. Rejected logits are charged to runtime and are outside the equality test. The worker's optional shadow mode repeats the stock check for actual requests.
- Treat changed CPUs, kernel builds, model weights, thread layouts, numerical modes, attention implementations and generation settings as new targets. Preflight and finite tests are empirical safeguards. The decoder makes no sampling, downstream accuracy or universal bitwise guarantee.

## How much can one literal copy do?

[copy_bound.py](copy_bound.py) is a post-hoc diagnostic on the capped primary trajectories. Give an oracle the entire stock answer. At each committed length i, let L(i) be the longest prefix of the remaining answer appearing contiguously anywhere in the current history. Cap this at seven and reserve one bonus position. Unlike ordinary n-gram lookup the oracle needs no matching context, pays nothing for the search and can select a different source at every call.

For an answer of length n, use F(n) = 0 and F(i) = 1 + min F(i + k + 1) over k from zero through L(i). The cheapest possible path costs 1 + F(1) calls, counting prefill. Every allowed block can commit at most one copied run plus a target correction or bonus, and any shorter prefix is also available. This covers every legal choice and proves the minimum by backward induction. [audit.py](audit.py) checks it independently via forward shortest paths.

This bound is only on **calls** for a single non-overlapping history substring per draft with the stated width, starting after prefill. It imposes no time bound on a kernel. It does not cover periodic overlap, multiple spans, token trees, transformed text, learned drafts or any other proposal outside that class. Actual transfer uses a short periodic fallback, so exceeding the bound on a prompt is evidence about the combined decoder. The separate trace test checks the template drafts alone.
