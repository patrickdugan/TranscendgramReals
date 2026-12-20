# Exact screen and causal verification

[Experiment](REPORT.md) · [Kernel](tiles.cpp) · [Decoder](decoder.cpp) · [Tests](test_tiles.py)

## Projection contract

For immutable binary32 rows wⱼ and a binary32 hidden state x, return the lowest original ID maximizing the exact dot product. This specializes the [01 arithmetic contract](../AUDIT.md) to a bias-free projection with no prior. Width d is a multiple of 64 up to 512, with 1–100,000 rows, |wⱼᵢ| ≤ 2 and |xᵢ| ≤ 32. The same floating-point checks, round-to-nearest, gradual underflow, serial scratch ownership and compiler constraints apply here. The C interface assumes valid buffers of the sizes supplied by the Python wrappers. In particular, weights must stay alive and immutable for the lifetime of the index.

## One upper endpoint per row

Quantize wⱼ and x independently on power-of-two scales pⱼ and t as in 01. For integer vectors Aⱼ and B with entries in [−127,127], write wⱼ = pⱼ(Aⱼ + ε) and x = t(B + η). Both coordinate errors are at most ½ in integer units. Expanding the dot and bounding its three error terms gives

    zⱼ = Aⱼ · B
    wⱼ · x ≤ (pⱼ t / 2) (2 zⱼ + ‖Aⱼ‖₁ + ‖B‖₁ + d / 2).

The integer in parentheses has magnitude at most 2 × 512 × 127² + 2 × 512 × 127 + 256 = 16,646,400, below 2²⁴. Converting to binary32 is exact. Scaling by pⱼ t / 2 is also exact. The scale lies between 2⁻⁴⁹ and 2⁻⁷, with no underflow or overflow even for the smallest nonzero or largest admissible integer. The same argument covers the midpoint using 2 zⱼ alone. This exact representation of an **upper bound** does not require the quantized dot to reproduce the original score.

Each tile interleaves 64 rows in four-byte coordinate groups. Four 16-lane integer accumulators share one broadcast of four unsigned bytes of B + 128. Start each lane at −128 Σ Aⱼ to compensate. Even the sum of the absolute correction and all the shifted products fits int32. Every lane accumulates a distinct row, avoiding a separate horizontal reduction per row. Padding is zero-initialized and cannot enter selection. The portable screen uses the same layout and arithmetic.

## Why the rejected rows are safe

Select one row with a large midpoint in the first 96 tiles. Its guarded binary64 lower bound is L = computed dot − 2⁻²³. The choice of row only affects work. The [02 reconstruction audit](../readout02/AUDIT.md) bounds every score in the suffix beginning at tile g by

    c · x + E ‖x‖₂ + R_g ‖U x‖₂

with the same norm paddings and 2⁻¹⁸ outer guard. R_g is nonincreasing and the projected length is nonnegative. The guarded expression stays monotone in the radius under the stated arithmetic. Binary search can therefore discard a whole suffix at the first strict bound below L. A disabled-cutoff control scans every tile.

For all rows scanned, compare the stored upper endpoint to the binary32 conversion of L stepped once toward negative infinity. This threshold cannot exceed L. Every row discarded here has a score strictly below a known incumbent. Recompute the remaining original scores in binary64, reusing the anchor dot. A lead greater than 2 × 2⁻²³ certifies the top ID among the survivors by the 01 error budget. Any ambiguous result at full budget invokes the original GMP rational comparison over all rows in ascending ID order. Budget 1 returns unresolved, budget 2 may stop before the rational pass, and budget 3 allows it. An independent [integer oracle](../oracle.cpp) audits the actual generated states.

## Why drafts cannot change the committed history

Given the last committed token at position p, find the longest previous matching suffix up to 12 tokens, favoring the latest match on ties. If its length m is less than two, process one position. Otherwise process min(m, 4, remaining outputs) positions. The fixed control uses up to four regardless of m once a bigram matches. For the earlier endpoint j and period P = p − j, propose input i > 0 from history[j + (i mod P)]. Even overlapping matches use only committed history.

A batch starts with the correct token. Each position attends through its own index only. Matrix loads may be shared while each position keeps the serial reduction tree. The first output thus matches the serial computation. Continue only when that output equals the next proposed input. Inductively every committed prediction uses the serial prefix. On mismatch emit the verified correction and abandon the remaining positions. The next batch overwrites the stale keys and values before any attention can read them. EOS and the generation cap terminate processing.

The audit compares native states across the certified arms for every emitted position, reruns the original PyTorch model on those same histories and compares greedy IDs with the integer oracle on the native states. Only the projection is certified. Differences in upstream floating-point arithmetic can change inputs on another host.

## Accounting

The isolated timer charges quantization, the padded triangular transform, radius probes, packed scoring, filtering, full dots and any fallback. Each scanned tile costs 64 × (512 + 12) logical bytes including padding, zero-point corrections, radius terms and scales. Add four bytes of mapping per refined ID, 2,048 bytes per original row scored, and the [02 projection summaries](../readout02/AUDIT.md#cost-boundary) when enabled. These are payload counts. Scratch and cache traffic are excluded. The process RSS includes Python and allocator retention. Setup includes geometry construction, validation and packing from frozen inputs. Obtaining the checkpoint, collecting the calibration states and choosing the tile count are offline steps.

The [online timer](online.py) starts with prompt text and ends with decoded text. Native time is split into prefill and generation. The full timer additionally captures BPE, wrapper calls and returning the result. Speculative work is paid even when discarded. The [search control](quantum.py) is an offline diagnostic with classically precomputed marks, outside the decoder. No hardware service is called.
