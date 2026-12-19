# Thin-projection qualification protocol

## 1. Baseline: find the bottleneck first

Use a fixed, public or synthetic rollout load; start from one checkpoint, server build, context distribution, and concurrency sweep. Separate prefill, decode, projection kernels, KV/cache traffic, tool waits, grading, and deduplication. Report usable output tokens per wall-clock GPU hour separately from raw decode TPS. Identify same-weight projections with multiple states already ready in the same precision and layout. If they contribute less than 20% of end-to-end wall time, stop at a profiling receipt rather than building a solver for the rollout path. A second, explicitly labeled microbenchmark can still be useful as arithmetic research.

## 2. Freeze the small panel

Run X * Y for synthetic N×N matrices and N×B panels at the sizes in the manifest. Use stable pseudorandom, structured low-rank and cancellation-heavy cases; freeze seeds and layouts before tuning. Widths 32/64 around the tested square-root boundary are controls, not a promise that the theorem covers exact boundary widths. Add observed rectangular shapes from profiling as a separately labeled follow-up; never silently pad away the cost.

Compare:

1. Repeated single-vector GEMV, with all output columns accounted for.
2. One conventional same-weight GEMM on the packed panel, with packing and scatter timed.
3. The server's existing projection implementation at matched precision and residency.
4. A source-derived thin implementation only if a tractable finite-size schedule is available. Charge construction, layout conversion, packing, scratch, and any preprocessing; report cold and reused-weight cases separately.

Use an independent CPU FP64 matrix product as a numerical reference for the same represented inputs. Record relative Frobenius error, maximum absolute error, non-finite output counts, and normalized cancellation error when the reference norm is near zero. A candidate must satisfy a prospectively recorded error budget no looser than the matched conventional path for that dtype; record the tolerance before evaluating it. BF16/FP32 dot products are not field operations, so do not infer numerical parity from exact algebra.

## 3. Timing and stop rule

Report median and p95 end-to-end operation latency, cold setup time, throughput, and peak workspace. Fix warmups/repeats, synchronize around the measured operation and record actual dtype/accumulation, clocks and server flags. Preserve the conventional GEMM measurements if the candidate cannot be implemented, fails correctness, or does not beat that baseline.

Continue to an end-to-end rollout A/B only if matched numerics pass and the candidate improves median full-cost latency by at least 10% against conventional packed GEMM on two observed, relevant shapes without a p95 regression. Charge packing, waiting for a ready panel, and scatter in the serving A/B. No provider compute or training is authorized by this protocol.
