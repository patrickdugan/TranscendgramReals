# Readout arithmetic and cost boundary

For each immutable binary32 weight row Eⱼ, maximize

    sⱼ = a ⟨Eⱼ, x⟩ + b qⱼ

as an exact dyadic, breaking exact ties by lowest original token ID. The contract starts after the model, lookup and calibration have rounded their outputs. The StoryLM head has no prior and uses (1, 0). This is an analytical error audit, without a machine-checked proof.

## Preconditions

The serial harness accepts contiguous binary32 with 1–100,000 rows and widths 64 through 512 in multiples of 64. It rejects nonfinite data and enforces |E| ≤ 2, |x| ≤ 32, |a| and |b| ≤ 8. The generic prior has range [−32,32]. The QTP stream and tiny benchmarks declare [−32,0] and validate that range at each call. An absent prior requires b = 0. Weights are validated before packing and must remain immutable. The benchmark shares one read-only weight array across arms. The C ABI assumes buffers and sizes supplied by the harness. Scratch belongs to one serial caller.

The recorded Linux x86-64 build uses GCC 14.2 at -O3 -march=native -fno-fast-math -ffp-contract=off. The native float32 comparator explicitly uses AVX-512 FMAs and a tree reduction. The other paths use binary64 operations with contraction off, round-to-nearest ties-to-even, gradual underflow and correctly rounded square root. The wrapper checks rounding before pilot packing and queries. The new implementation checks on construction and each call, including the x86 SIMD rounding, flush-to-zero and denormals-are-zero bits. The preserved upstream code alone checks fegetround at ranking time and assumes the default environment during packing. Its original proof and 2⁻²⁸ guard apply only at width 64. None of these checks certify input-generation arithmetic.

## Groups

At setup, store a rounded binary32 arithmetic center c for each block, then compute the maximum Euclidean distance r to **that stored center** in binary64. Original token order and one alternative, ascending squared weight norm with ID tie-break, use the same proof. Sorting happens once, and only the packed rows move. Token order needs no map. The last group may be short.

The online upper bound for every member follows by Cauchy–Schwarz.

    U = a ⟨c,x⟩ + |a| r ‖x‖₂ + max(b q_min, b q_max) + guard

The prior term uses only the declared interval and sign of b. Without a prior it is zero. No query scans weights or computes candidate logits to construct U. A domain check still visits every supplied prior, and QTP's suffix lookup produces all 512 prior entries. We claim savings only on **weight rows**. Visit each summary once and skip a group only if U is strictly below the running maximum of certified lower endpoints. The first group must be opened. An equality can never eliminate a lower-ID tie.

## Error budget

Let u = 2⁻⁵³ and γₙ = nu/(1−nu). All nonzero intermediate products of the input dyadics are far above binary64 underflow, including binary32 subnormals. A product of two binary32 values is exact in binary64. For the exhaustive and refinement dots the sum of absolute scaled terms including the prior is at most 8 × 512 × 2 × 32 + 256 = 262,400. Even γ₅₂₀ times this bound is below 1.6 × 10⁻⁸. The stored centers remain within [−2,2].

For residual norms, include subtraction, squaring and at most 512 nonnegative additions. The relative sum-of-squares error is bounded by γ₅₂₀ including the two factors of subtraction error. The input norm is at most 32√512 and a residual norm at most 4√512. Even a full γ₅₂₀ relative error plus square root rounding costs less than 4.3 × 10⁻¹¹ in either norm. Zero is exact. Adding 2⁻³² to each computed norm, including the rounded addition, encloses it from above. Multiplying those padded norms and combining the three group terms costs under 10⁻⁹ additional absolute rounding error at magnitudes below 2²⁰. The final guard of 2⁻²³ exceeds these errors combined.

For the int8 screen, independently round weights and inputs to nearest signed integers A and B on binary scales p and t, each at least 2⁻²⁴. Nearest errors in integer units are bounded by ½. Expanding both errors yields

    midpoint = a p t ⟨A,B⟩ + b qⱼ
    radius   = |a p t| ( (‖A‖₁ + ‖B‖₁)/2 + d/4 ) + 2⁻²³.

Both integer magnitudes are ≤127. The VNNI implementation shifts B by 128, multiplies unsigned by signed, then subtracts 128 ΣA. Even 512 × 255 × 127 plus the correction fits signed int32. Binary scales are at most 1/32 and 1/2 respectively. The unshifted integer dot needs ≤23 bits and the product with a ≤47 significant bits. The radius factor is at most 65,152. Floating endpoint additions at these magnitudes contribute less than 10⁻⁹, covered by the guard. Both levels retain equality and all intervals overlapping the maximum lower endpoint.

One survivor certifies a winner. Otherwise, refine the survivors using the original rows. Accept a fine winner only for a lead greater than twice the guard. Exhaustion at either level returns −1. The full budget resolves overlap with GMP rational arithmetic over **all** original rows in ascending ID order. Invalid input returns −2 at the native boundary and raises in Python. The separate dense arm makes no certificate claim.

## Independent checks

[oracle.cpp](oracle.cpp) decodes IEEE bit fields and compares integer scores in units of 2⁻⁴⁴⁷. A dot with combined exponent spread at most 69 uses a signed 128-bit accumulator with at most 48 + 69 + 9 = 126 magnitude bits. Larger spreads take a multiprecision integer path. All affine combinations use arbitrary-size integers. The search fallback instead widens binary32 exactly and constructs GMP rationals. Python Fraction supplies an additional check on synthetic fixtures, including a deliberate rounded-float disagreement and a product of two minimum positive subnormals.

## Accounting

The clock encloses validation, input quantization, all bound work, filtering, scratch accesses, scoring, comparison and any exact fallback. A separate fresh process measures setup and resident/high-water RSS per head including Python, NumPy, loaded fixture and working storage, excluding the oracle. The process values fluctuate with allocator and library residency. The payload breakdown in [heads.json](receipts/heads.json) isolates the retained full weights, packed rows, ID map, summaries and 16-byte scratch slots.

Logical row reads charge d + 16 bytes per compressed visit and 4d per full dot, including a repeated full scan on fallback. Total logical reads add 4d + 8 per group, four bytes per mapped ID and four per prior validation or scoring read. These are payload counts. They omit cache effects, temporary writes, instruction traffic and repeated access to the same input vector. They do not measure DRAM traffic. Distinct weight rows count refinements once and charge all rows on exact fallback. The full weights remain resident.
