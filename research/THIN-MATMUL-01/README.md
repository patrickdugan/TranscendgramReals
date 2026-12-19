# THIN-MATMUL-01: thin projections for recurrent inference

**Status: research lead and benchmark protocol. No implementation, Lean replay, or performance measurement here.**

Przemysław Uznański's [Thin Matrix Multiplication in O(N²) Time](https://github.com/izulin/thinmatmul/blob/e922bf6c181bb0025560e58036aafc817cf1a327/main.pdf) ([source README](https://github.com/izulin/thinmatmul/blob/e922bf6c181bb0025560e58036aafc817cf1a327/README.md), [Lean statement](https://github.com/izulin/thinmatmul/blob/e922bf6c181bb0025560e58036aafc817cf1a327/formalization/lean-real/Theorem11.lean)) shows that an N×N matrix times an N×N^β panel can be computed in O(N²) field operations for every fixed β < 1/2. The constants may depend on β. At β = 1/2 the stated operation bound is N^(2+o(1)), not O(N²). The separate border-rank bound does not itself give a kernel or an operation count.

## Why it belongs here

A repeated transformer core applies the same projection weights to several ready states. That is a plausible source of thin panels. The first systems question is whether ordinary GEMM already captures the benefit, before testing a different arithmetic schedule. Requests at independent rollout roots can be packed when ready. Consecutive visits to the same state cannot be treated as a ready batch if each visit depends on the previous output.

This is relevant to the DataGoblin serving benchmark, not a modification to Prime Muon. The exact arithmetic theorem says nothing by itself about BF16 error, bandwidth, Tensor Core utilization, allocation, or end-to-end rollout time. Keep standard serving as the baseline.

- [Benchmark protocol](PROTOCOL.md)
- [Locked source and synthetic panel](MANIFEST.json)
