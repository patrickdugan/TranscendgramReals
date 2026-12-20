# What the wider decoder guarantees

[Implementation](head.cpp) · [Batched projections](project.cpp) · [Independent check](audit.py) · [Frozen protocol](PROTOCOL.md)

## Scope

Given an actual final hidden vector x and original projection rows wⱼ, maximize their real inner product and resolve ties by the lowest original token ID. The inputs are the exact binary32 widenings of BF16 values. This contract starts at the final projection. It does not specify a probability distribution or require the same token as a rounded BF16 logit matrix. The test uses one unpadded sequence, a nonsliding causal cache, no prior, no temperature and no logits processors.

The native screen is specialized to 151,936 rows and 2,048 columns. Geometry construction checks finite weights with |w| ≤ 2 and each query checks |x| ≤ 512. Immutable arrays and serial ownership of scratch are required. The driver checks array hashes, shapes, dtypes and the permutation before constructing borrowed native views. Model artifacts and the index producer are trusted inputs. Do not use the raw C interface with arbitrary arrays. The [01 arithmetic environment](../AUDIT.md#preconditions) still applies, including round-to-nearest, gradual underflow, no reassociation or implicit contraction and IEEE formats. The float32 projection of U uses explicit FMAs. All four OpenMP workers inherit the normal floating-point environment.

## Integer screen

Use the same independent dyadic quantization as [03](../readout03/AUDIT.md). For integer row A, query B, scales p,t and z = A·B, the upper bound is

    (p t / 2) (2 z + ‖A‖₁ + ‖B‖₁ + d/2).

All entries have magnitude at most 127. Even accumulating the shifted query with the zero-point correction costs under 100 million in absolute integer magnitude, safely inside int32. The parenthesized quantity is bounded by 66,585,600. The 512-wide proof of exact binary32 representation no longer applies. The tiled kernel explicitly rounds the signed integer toward positive infinity using AVX-512 before scaling. The power-of-two multiplier between 2⁻⁴⁹ and 2⁻³ introduces no new rounding or underflow. The midpoint may round in either direction because it only selects an anchor. A lower threshold cast to float is moved one step toward negative infinity. Equality always survives.

The row-oriented control calculates both interval endpoints in binary64. Its midpoint and radius use the same small integers and powers of two. Both control and tiled kernels refine in binary64. The sum of absolute products is at most 2,097,152. Even a serial reduction with γ₂₀₅₀ = 2050 u / (1 − 2050 u), u = 2⁻⁵³, has error below 5 × 10⁻⁷. The guard g = 2⁻¹⁶ covers this and final endpoint arithmetic. An unresolved lead of at most 2g triggers exact GMP rational comparison of the anchor and survivors within 4g of the computed leader. Any actual maximizing row is within 2g. The extra allowance covers comparisons and equality. The synthetic test exercises this case with a subnormal deciding a tie.

## Shared geometric pruning

[Offline construction](geometry.py) uses the [02 two-pass estimator](../readout02/AUDIT.md) with the original 0.4 portion and 3,072 dev vectors. For the rounded arrays, let E bound all reconstruction errors ‖wⱼ − c − Uᵀβⱼ‖₂. Sort rows by decreasing padded coefficient norm. The bound for every remaining row from the beginning of a tile with radius R is

    c·x + E ‖x‖₂ + R ‖U x‖₂.

Both controls use two waves of parallel scoring with one binary search for a strict suffix exclusion between them. The 02 port uses the best lower endpoint at halfway, one full anchor, and a possible further lower-bound update in wave two. The 03 port uses the largest approximate midpoint after 1,453 tiles, one full anchor and upper endpoints only. Both charge padding, screening and every refinement in wall time. This shared two-wave implementation changes the original sequential 02 traversal. The prefix was frozen at 1,453. The protocol's parenthetical rounding description is off by one. The ceiling of 2,374 × 96 / 157 is 1,452. The code and all runs use the precommitted count.

The [geometry record](receipts/geometry.json) contains actual norms and hashes. The following conservative error allowances use the larger supported limits.

- Each coefficient norm and the Frobenius norm of the map are below 1,024. With at most 2,048 and 4,194,304 terms, respectively, their binary64 norm errors fit the 2⁻²⁴ and 2⁻¹⁸ paddings. The query norm is below 23,171 and padded by 2⁻²².
- Each coordinate of the reconstruction has absolute sum below 1,024² + 5. A γ₂₀₅₅ bound over 2,048 coordinates gives a Euclidean error below 1.2 × 10⁻⁵. Computing the residual norm adds less than 10⁻⁹ for the observed residuals. E includes 2⁻¹⁴ padding. Precision of the proposed inverse or covariance estimate is irrelevant after checking reconstruction.
- The float32 matvec uses at most 32 FMAs per chain and six reduction levels. Its norm error is at most γ₄₀ ‖U‖F ‖x‖₂ with single-precision unit roundoff 2⁻²⁴, plus gradual underflow. The added 2⁻¹⁴ ‖U‖F ‖x‖₂ + 2⁻⁶⁰ also covers the binary64 norm reduction. The center dot and final sums and products, even at a scale of 2.5 × 10¹⁰, fit the outer 2⁻¹⁰ allowance. Positive scale and sorted radii preserve monotonicity.

## Causal batches and numerical compatibility

The frozen Qwen3 weights, tokenizer, RMS normalization, rotary positions, gated feed-forward blocks, and KV management come from Transformers. At prefill the regular kernels process the whole prompt. For decode widths one through four, the [linear kernel](project.cpp) loads each BF16 weight vector once and reuses it across positions, accumulating with the same dot-product reduction tree for every width. Each position separately invokes attention on the allowed cache prefix. The [driver](bench.py) compares greedy outputs with the proposed inputs, commits the correction on the first mismatch and crops the cache back to the number of consumed inputs. The next pass reads the corrected token. See the [03 induction](../readout03/AUDIT.md#why-drafts-cannot-change-the-committed-history).

The [width test](receipts/drift.json) uses twelve teacher-forced dev positions. Default batched Transformers produced different BF16 values. Identical short projections and attention calls removed those differences on this fixture. The online test checks complete native state hashes and ID lists for every certified arm, round and prompt. This empirical check is separate from the analytic final-layer guarantee. The dense control uses the common trunk and a native BF16 weight dot with FP32 output.

[The independent audit](audit.py) scores every row of the original matrix with binary64 matrix multiplication and no index. It takes all candidates within 2⁻¹⁴ of or above the second score. The error bound above ensures this includes both true leaders. Their products are compared as Python integers in units of 2⁻²⁹⁸, breaking ties by original ID. Every oracle winner and runner-up, its margin, native dense ID, stock head ID on the same x and stock serial BF16 ID on the same token history are recorded. The stock check feeds the recorded prefix after each mismatch. The [separate generation check](stock.py) lets the unmodified model follow its own predictions.
