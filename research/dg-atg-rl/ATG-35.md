# ATG-35: RTX 3050 CUDA qualification

**Decision: CUDA_RESOURCE_BLOCKED.** The connected Windows host exposed only an RTX 5080 Laptop GPU (16,303 MiB, 340 MiB free and 100% utilization at preflight; driver 621.47, compute capability 12.0). Installed PyTorch was 2.15.0+cpu. No CUDA context or GPU job started. No training, paid compute, 5080 continuation, QPU job, or production optimizer change.

Source baseline: `6b2c88af77fcff872c323feb3ee07326026220f2`. The pinned tree had no AGENTS.md. ATG-32/33/34 reports and the ATG-34 source/receipts were reviewed. All six ATG-34 manifest hashes matched; all five CPU test functions passed on Python 3.12.10, NumPy 2.5.4 and SymPy 1.14.0. The functions ran unmodified from hash-checked source, with a Windows placeholder for the unused Unix-only RSS module; this was not the exact pytest CLI invocation. No ATG-34 timing was requalified.

## Frozen inputs and reference

The fixture manifest fixes 64 independent seeds, both requested orientations, all eight families and r=128, before any CUDA tuning. Rank-deficient fixtures are exactly rank 64 by construction: nonzero values in distinct rows and columns. They cannot attain the target with a positive damping root. Do not classify a numerically small singular value as exact rank zero for other cases.

`atg35_qualify.py` reproduces the panel and computes a numerical FP64 SVD oracle independently of the ATG-34 block/Gram certificate. Hash the generated represented FP64 bytes once and pass those same bytes to every arm. BLAS changes can affect QR/SVD rounding; use the local hashes and environment fingerprint, not cross-host bitwise equality as an acceptance condition. The executed CPU replay generated all 64 input hashes, 56 numeric oracle directions, and eight exact-rank infeasible cases. The oracle norms were within 6e-14 of 128 (tiny FP rounding on either side); the strict represented-output acceptance constraint still applies to the candidate. CPU oracle agreement is a separate check; it does not establish bounds for CUDA arithmetic.

From this folder:

```text
python atg35_qualify.py --preflight
python atg35_qualify.py --cpu-reference
```

Use a single CPU BLAS thread for replay. Preflight is read-only, does not import PyTorch or allocate CUDA, and merely identifies the target, never a lease. CUDA implementation, GPU raw timing/VRAM receipts, and validation of FP32/BF16 device assumptions are outstanding.

## First CUDA milestone once the correct host is available

1. Claim the RTX 3050 through the machine's existing lease mechanism and verify its device UUID, available VRAM, driver and CUDA-enabled PyTorch first. Record device and precision settings. Disable TF32 and reduced-precision reductions initially, pin versions and audit the actual kernels; a requested dtype alone does not establish accumulation semantics.
2. Use one represented input per case across arms. Try FP64 checked-Gram and the FP64 cascade first. Put FP32 and BF16 behind a proposal interface; re-evaluate basis defects and all relied-on residuals using a separately qualified check path. For any cast from X to Xhat with an outward bound d on their Frobenius difference, bound the representation-only Gram change by `2||Xhat||op*d+d*d` before adding matmul/reduction and normalization errors. Track Gram scale and coefficient cancellation, polar-basis correction, moment/tail and root bounds, final emission rounding, and any post-emission norm shrink. If a precision-specific arithmetic assumption cannot be justified, reject that arm. Do not silently treat CUDA FP64 as having the CPU reference's arithmetic contract.
3. Preserve strict accepted output norm <=128 and the full-direction <=5% gate; independent CPU references must see zero false acceptances. Log failed attempts and every fallback. Checked Gram and checked SVD are direction-matched; Prime v0.12 and vanilla Muon are computational references only. No direction or learning-superiority claim follows from differing transformations.
4. Freeze any threshold tuning on a separate development panel, never on these 64 cases. For timed qualification, keep inputs resident; charge synchronization, casts, dispatch, certificates, emissions and fallback, including actual host-side work. Record cold/warm medians and p95, peak allocated and peak reserved memory, and speed versus checked Gram. Keep numerical failures separate from qualified-but-too-expensive. No 5080 work unless separately requested.

Prime v0.12 remains the incumbent. The current bundle is a CPU-tested setup and resource-blocked handoff, not a CUDA kernel or benchmark result.

## Offline final-output norm oracle

Use `atg35/norm_oracle.mjs` on the final little-endian FP32, BF16 or FP64 bytes, after the last cast or shrink. Each finite IEEE word is a signed integer significand times a power of two; squaring and accumulating in units of the squared minimum subnormal gives an exact integer comparison. Nonfinite outputs reject. Run `node test_norm_oracle.mjs` in the atg35 folder. All 18 control cases passed in a JavaScript runtime: equality, just-above, below, infinity, NaN and minimum subnormal, each in three formats. In particular, 128 ones plus 2^-27 has exact norm squared 128+2^-54 although a normal FP64 accumulation yields 128.

This independent check belongs outside the timed device path. The deployed certificate and any norm correction still count in timing, and the full direction certificate must apply to the final emitted output. The stored CPU floating norm estimates are not exact norm verdicts. Hardware status and production settings are unchanged.
