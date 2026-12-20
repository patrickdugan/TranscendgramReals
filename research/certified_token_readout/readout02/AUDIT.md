# Why one comparison can exclude a suffix of the weight matrix

The [01 contract](../AUDIT.md) still applies to all inputs, original dot products, int8 intervals, exact fallback, tie-breaking and the floating-point environment. A suffix here means a contiguous tail of the **reordered weights**. The QTP text suffix table is unchanged.

## Offline proposal

[geometry.py](geometry.py) proposes one center c and one upper triangular matrix U. Let H be the second moment of dev states and W the second moment of a subset of rows about c. Each moment receives a diagonal ridge of 0.003 times its mean diagonal. With B = W¹ᐟ², take U as an upper Cholesky factor of

    S = B (B H B)⁻¹ᐟ² B,      Uᵀ U = S.

This balances the average squared transformed input length and the average squared transformed weight radius. The unrounded positive definite solution satisfies S H S = W. The initial subset contains the largest weight norms. A second pass selects the smallest transformed radii from the first pass. The center, U and each coefficient vector βⱼ approximating U⁻ᵀ(wⱼ−c) are rounded to binary32. This only changes the index. The decoder, weights, inputs and scoring function remain fixed.

## Certificate

The proposal may be inaccurate. [metric.h](metric.h) independently checks its shapes through the wrapper, finite ranges, triangular structure, norms and actual reconstruction errors. For **any** supplied coefficients define

    eⱼ = wⱼ − c − Uᵀ βⱼ.

Compute a global upper bound E on all ‖eⱼ‖₂ and an upper bound on each ‖βⱼ‖₂. Sort rows in descending order of these padded radii and retain just the first radius R per block. Every row from that block to the end then obeys

    a wⱼ·x + b qⱼ ≤ a c·x + |a| (R ‖U x‖₂ + E ‖x‖₂) + prior_upper.

The last term uses the same declared prior range as 01. No per-query weight or projected-token scan is required to form this bound. The shared map reads one triangular matrix, padded to 64-coordinate blocks. The first strict upper bound below the best lower endpoint excludes the entire remaining tail. Equality keeps the block. The skipped count includes that boundary block, and the groups counter charges reading its radius.

For the primary method the best lower endpoint's row receives one binary64 score at the first block boundary at or beyond halfway, if reached. Its lower endpoint can only increase the incumbent. Fuel level one disables this extra dot. The ID map restores original IDs for priors, fine dots and the result. All other candidates pass through [the same intersection and exact fallback](../readout.cpp) as 01. The full budget compares exact rationals when intervals still overlap. Exhaustion returns −1. The oracle independently decodes binary32 bits as integers.

## Roundoff

The bounds below hold for widths through 512 under the [01 rounding assumptions](../AUDIT.md). The compiler flags are recorded in [environment.json](receipts/environment.json). Use γₙ = n u / (1 − n u) with u = 2⁻⁵³ in binary64 and u = 2⁻²⁴ in binary32.

- The constructor checks |cᵢ| ≤ 2, padded ‖U‖F ≤ 64 and padded ‖βⱼ‖₂ ≤ 512. A double-precision norm of at most 512 binary32 entries has relative error below γ₅₂₀ after the square root. A 512²-entry Frobenius norm has error below γ₂₆₂₁₅₀. The respective paddings 2⁻²⁸ and 2⁻²⁴ cover these errors over the admitted ranges. The input norm uses the original 2⁻³² padding.
- Each reconstructed coordinate has sum of absolute products ≤ 64 × 512. The two subtractions add at most four to the absolute sum. The binary64 error is below γ₅₂₀ × 32,772 per coordinate. In Euclidean norm that is below 4.4 × 10⁻⁸, and computing the final residual norm contributes less than 2 × 10⁻⁹. E includes 2⁻²⁰ padding.
- The native single-precision projection has at most 40 rounding steps per term, including reductions in the non-AVX fallback. The vector of dot errors has norm at most γ₄₀ ‖U‖F ‖x‖₂ plus gradual-underflow error. The implementation adds 2⁻¹⁶ ‖U‖F ‖x‖₂ + 2⁻⁶⁰ to the binary64 norm of the computed vector. This covers γ₄₀, the norm calculation and the tiny absolute errors from subnormal arithmetic. There is no overflow at these scales.
- Each scaled radius or residual term is below 2 × 10⁸ even at maximum admissible norms. The double-precision products and additions, including the 01 center-dot error, cost less than 10⁻⁶ in absolute error. The extra 2⁻¹⁸ guard exceeds that bound.

These are analytical enclosures. Tests include a deliberately incorrect proposal that would skip the winner without the reconstruction term, signed priors, subnormal differences, reordered ties, incomplete final blocks, invalid inputs and budget exhaustion.

## Cost boundary

The timer includes validation, the shared matrix-vector product, summary comparisons, mapping, int8 scores, any incumbent refresh, full refinement, final comparison and fallback. For StoryLM the padded matrix has 147,456 entries, equivalent in dimension to 288 original dots. The center is one more. Add 7,156.96 coarse and 12.06 full dots for about 7,458 row lengths of dot arithmetic per query. The arithmetic precisions differ, so actual timings and payloads are reported separately.

The logical byte count includes the map, all padded projection coefficients, center, two scalar metadata fields, every visited radius, any prior validation and lookups, and the original and compressed rows actually scored. It excludes scratch traffic, register reuse, code and cache effects. The RAM measurement starts a fresh Python process for each method and includes index construction and allocator retention. The packed arrays stay resident alongside the complete float32 weights. Offline setup starts from frozen weights and calibration states. It includes loading the dev state file, matrix proposal and native validation and packing for the chosen model. It excludes model inference to collect states and the dev sweep.
