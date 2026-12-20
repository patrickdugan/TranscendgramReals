# What the greedy decision certifies

The optional reader treats finite **binary32** values as exact dyadic numbers. It certifies the index maximizing the following real-valued score for those inputs, with the lowest token ID winning an exact tie.

    s(j) = a × sum over i of E(j,i) h(i) + b × q(j)

E contains the frozen 512 × 64 output weights, h is the transformed 64-vector, q is the vector of stored log priors, and a and b are the rounded mixture weights. It does not enclose errors made earlier by attention, log, calibration or table interpolation. The upstream log priors and weights are inputs. It does not certify an ideal real Transformer, heat dissipation or a sampling distribution.

## First precision level

For a row E and for h independently choose power-of-two scales u and v large enough to store nearest integers A and B in −127…127. The implementation floors the scale at 2⁻²⁴. Scaling a binary32 input by these powers of two in binary64 is exact under the checked limits. With round-to-nearest, the coordinate errors in the integer units have absolute value at most ½. The exact integer dot product has magnitude at most 64 × 127², fitting int32. Expanding the two rounding errors gives

    |E·h − uv A·B| ≤ uv × (½ ‖A‖₁ + ½ ‖B‖₁ + 16).

Multiply by |a| and add a conservative numerical guard of 2⁻²⁸ to this radius. Use center a uv A·B + b q(j). Keep every candidate whose upper endpoint reaches the largest lower endpoint. A sole survivor wins. For any discarded token there is another token with a strictly higher certified score. With one unit of fuel the reader returns −1 if a winner cannot yet be separated.

## Higher precision and ties

For overlapping candidates, evaluate their original dots in binary64. Accept the best only if its lead over the runner-up exceeds twice 2⁻²⁸. A two-level fuel budget returns −1 on remaining overlap. The third level compares all scores with Python Fraction arithmetic using the exact stored binary32 values. This last step also settles true ties. Tests force exhaustion, near ties and exact equality. The production float32 reference is compared separately since its rounded ordering need not coincide with the real-valued ranking.

## Numerical guard

The validated ranges are |E| ≤ 2, |h| ≤ 32, |q| ≤ 32 and |a|, |b| ≤ 8. The build uses IEEE binary64 round-to-nearest without contraction or fast-math. Each product of two binary32 numbers is exactly representable in binary64. For the fine score the sum of absolute products is at most 4,096. At most 64 additions and two final arithmetic steps on magnitudes bounded by 33,024 give an error below 3 × 10⁻¹⁰ using the standard factor n·2⁻⁵³/(1−n·2⁻⁵³). For the coarse score, the scales are powers of two, the integer accumulator has at most 20 significant bits, and its product with a binary32 factor takes at most 44 bits. The radius factor before the guard uses at most 15 significant bits. The remaining endpoint operations at magnitudes below 2¹⁷ cost less than 10⁻¹⁰ in aggregate. The 2⁻²⁸ guard (about 3.73 × 10⁻⁹) covers this rounding including the endpoint additions. Inputs outside the limits are rejected. These are analytical finite-domain enclosures, not a formal proof checked by a theorem prover.

## Cost boundary

Each coarse read visits all 512 compressed weight rows and 512 priors. Fine refinement reads the original rows for the surviving candidates when more than one remains. Logical weight bytes count the packed array plus 256 bytes for every refined original row. This is a data-volume calculation, not a measurement of physical memory bus traffic. Original weights remain resident. The kernel timer measures repeated native batches on the first held-out routed batch. The separate greedy stream timings include dispatch, deferred context, a checked single-example readout and final ID. Probability-quality comparisons use the standard full distribution throughout.
