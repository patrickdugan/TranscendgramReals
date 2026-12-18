# TGR-CONTEXT-OPERATOR-02: learned context-conditioned semigroups

Status: SMALL_MODEL_QUALIFIED; GRAPH_DISJOINT_OPERATOR_PASS; QUANTIZED_CHAIN_CERTIFICATE_PASS; REAL_MODEL_AND_GENERAL_TRANSITION_VERIFICATION_OPEN.

Parent ecdd16a22ca837435c4d8cc35070af147487c056. AGENTS.md checked, absent. Public synthetic CPU work only. No checkpoint or accelerator use.

## 1. Frozen-core operator distillation

The preceding fixed-frequency shortcut failed on random pointer graphs. Here retrain the width-64 tied cross-attention core in spectral_jepa.py on graph-identity-disjoint pools. Per root (3100, 3101) and family, draw 4,096 unique training, 256 development and 512 test graphs; permutation and nonbijective map pools are also disjoint within a root. Train the 34,312-parameter core for 320 minibatches of 64, with intermediate task supervision up through depth 8. Require at least 98% task accuracy at every development horizon 1/2/4/8/16/32 and both families before fitting a shortcut. Both roots obtain 100% on all these development cells. This fixes the weak-reference promotion hazard in the prior study. This is a task-specific small model, not the incomplete 5M run.

Freeze the core. Collect teacher one-step and multi-step labels from all eight canonical start states on training graphs. The surrogate sees the frozen per-node value memory (which encodes the supplied destination) and teacher labels only; the raw graph relation is not passed as a surrogate training target. Compare a row-local shared MLP (64->32->8, 2,344 parameters), a joint MLP over the flattened context (36,992 parameters), and a same-size joint direct endpoint head. The operator models fit a row-stochastic matrix A_x via softmax with loss CE(A_x,y_1) plus .25 times CE(A_x^k,y_k) for k=2,4,8. Both operator models use 320 minibatches of 128, AdamW .003. Direct endpoint head fits depth 8 only, so the supervision is not identical. Evaluate soft powers, hard row argmax composition, projection onto the fixed cyclic Fourier algebra, and nearest permutation (Hungarian assignment). The latter restricts the dynamics to a permutation, not arbitrary orthogonal matrices.

All two roots/families combined: 2,048 held-out graph records, eight queries per graph and six horizons = 98,304 endpoint records. Horizons 16 and 32 were never used as training targets, although teacher qualification uses development examples at those horizons. Both row and joint operator models, soft and hard, match the full core and true task on all 98,304 test records. The row model is 15.78x smaller than the joint generator. The full core also attains 100% on the panel. The fixed Fourier projection and nearest-permutation restriction have substantial negative results:

| Family / method | Depth 8 accuracy | Depth 32 accuracy |
|---|---:|---:|
| Perm / row operator (hard or soft) |100%|100%|
| Perm / fixed Fourier projection |26.44%|28.54%|
| Perm / nearest permutation |100%|100%|
| Perm / direct depth-8 head |47.39%|not tested|
| Nonbijective map / row operator |100%|100%|
| Nonbijective map / fixed Fourier projection |14.73%|17.36%|
| Nonbijective map / nearest permutation |30.26%|32.56%|
| Nonbijective map / direct depth-8 head |53.50%|not tested|

Uniform cyclic Fourier coordinates are inappropriate for arbitrary graph relabelings. Adaptive cycle coordinates diagonalize the permutation operator exactly: on a cycle of length l, the eigenvalues are exp(2 pi i j/l). Numerical checks of context-specific Fourier diagonalization at horizon 32 have maximum element error 1.057e-14. Exact integer composition remains cheaper and needs no trigonometric approximation. Test a further 128 fresh conjugated graph identities per family/root, rejecting identities already in the root's pools. All 4,096 transition entries satisfy label-equivariance and all 4,096 horizon-32 answers match teacher and task. These are structured, known-graph tasks. The frozen values expose node identity; the row MLP learns a simple decoding rule. No result on discovering a general latent reasoning relation in a real LM.

## 2. Exact rational chain guard

Quantize each positive learned row to nonnegative integers q_ij summing to D=65536 (normalization and rounding use FP64; final integer simplex is checked). This defines an exact rational executed chain Q=q/D, distinct from the pre-quantization softmax and from the neural recurrent core. Fix its deterministic row-argmax map f. For a start x, let c_j count departures from state j along the deterministic path of length k. The chain places at least

    w = product_j (q[j,f(j)] / D)^c_j

on the deterministic endpoint f^k(x), since following that path is one event leading there. If 2*w>1, this endpoint is the unique argmax of the entire chain distribution. The even cheaper sufficient test follows from 1-product(1-delta_i) <= sum(delta_i):

    2 sum_j c_j (D-q[j,f(j)]) < D.

Both tests are exact integer comparisons. Compute the c_j and endpoint by walking until the first repeated node, then dividing the remaining horizon into cycle quotient and remainder. This uses O(N) graph steps, and counter bit lengths grow logarithmically in k. If the union test fails, exact product test is allowed up to k=4096; beyond that return unqualified rather than allocate very large integers. The strict inequality protects equality cases. This certificate concerns the rational chain argmax, not the truth of the extracted transition map, the neural model's output, or a quantum state.

Row generator: all 98,304 endpoint records pass even the cheap integer union test, and all agree with the FP64 power audit, task and full model. Joint generator: 98,291 pass the exact chain guard (13 abstain), with zero accepted mismatches. Independent tests compare the certificate with arbitrary-precision integer matrix powers over random chains, covering product-only successes, refused cases and exact ties. A 10^12-step fixture exercises the cycle-count shortcut and bounded abstention policy. No formal Lean proof was executed.

If the true task relation is available, it suffices to verify only the distinct transition entries visited by the candidate trajectory. Induction guarantees its endpoint; errors on other vertices are irrelevant. Deliberately corrupt one learned entry in each of 2,048 test graphs. Whole-table guard accepts zero queries. Reachable verification accepts 8,495/16,384 horizon-32 queries, with zero wrong accepted endpoints (permutation 3,692/8,192; mapping 4,803/8,192). This is an oracle-assisted fixture, not a deployment verifier for unknown neural dynamics. Directly composing the task table is the strongest baseline and wins.

## 3. Geometry of unitary and irreversible updates

For a deterministic row operator P_f, P_f^T P_f is diagonal with entries d_j=|f^{-1}(j)|. Its singular values are sqrt(d_j). Therefore

    min_{U unitary} ||P_f-U||_F^2 = sum_j (sqrt(d_j)-1)^2.

The formula is the standard polar/Procrustes identity and is zero precisely for permutations. Independent SVD tests verify it numerically on random maps. Mean squared distance is 3.34186 for the nonbijective panel. A unitary on the node register alone cannot implement an irreversible mapping on all basis states. For exact basis-state dilation |x>|0> -> |f(x)>|g_x>, orthogonality within every preimage implies environment dimension at least max_j d_j. Assigning distinct environment labels within each preimage suffices for an isometry on the input subspace, which can be extended to a unitary. This is a dimension bound, not a gate-cost claim. The companion QPOWER-01 study handles the permutation case only. Transient paths should remain classical or have an explicit reversible environment/reset cost.

## 4. Measured CPU timings

Time actual full recurrence versus frozen value projection + row generator + hard table power, and a task guard which checks whole-table equality and falls back on failure. The timed path uses raw-logit argmax, not the rational chain certificate; oracle table equality is the guard. Include memory projection, all table operations and guard. Two threads, 64 graphs per batch, 12 repetitions after one correctness/warmup run, rotated arm order; mean of four root/family medians. All timed answers agree with the known task. No nonempty fallback was exercised in this timing panel. Direct symbolic table composition is included.

| Horizon / queries per graph | Full ms | Learned + task guard ms | Direct symbolic ms | Ratio full / guarded |
|---|---:|---:|---:|---:|
|8 / 1|2.4933|.2340|.01853|10.65x|
|8 / 8|8.6917|.2670|.01986|32.55x|
|32 / 1|9.6833|.2584|.02291|37.47x|
|32 / 8|33.0395|.2885|.02452|114.53x|

Independent replay timing ratios 10.59x, 31.35x, 32.15x, 115.63x respectively. Timing is a small CPU microbenchmark with very cheap explicit graph decoding; no accelerator or general transformer speed claim. Calibration/training costs excluded; direct symbolic baseline remains substantially faster.

## 5. Reproduce and limits

    OPENBLAS_NUM_THREADS=1 python -m pytest -q experiments/test_contextual_operator.py
    OPENBLAS_NUM_THREADS=1 python experiments/contextual_operator.py --output contextual.json

Four test functions passed, py_compile passed. Full local runs match every non-timing value (excluding output filename); the first completed before adding the k>4096 product cap, which is inactive on the panel. The replay with final source wrote its complete receipt, although the enclosing execution call timed out afterward. Receipt comparison and hashes were independently checked after that. Executed Git blobs contextual_operator.py de1ef47f3f6d08b6fd087e5d2c2bda39d35b86bb, test_contextual_operator.py 0414657704b33fae1b7910b4155e1022e7900746, dependency spectral_jepa.py f375c67e1e2fb3091fb6d456e2be5f16802d8a23. Compact receipt summary.json records full raw receipt hashes, all endpoint count arrays and sample extracted tables. No full raw model weights needed. PyTorch 2.10.0+cpu, NumPy 2.3.5, SciPy 1.17.0, Python 3.13.5. Git transport fails DNS; connector commits and remote blob verification used. CI absent, Qiskit unavailable, no QPU submission. Architecture, task accuracy floor, training budget, quantizer denominator, test graph distributions, horizon choices and timing settings are research choices, not qualified deployment parameters.

Next: recover a useful transition abstraction where the task relation is not given in the input, with mechanistic interventions rather than a simple embedding decoder. Hold out graph size and structural families, compare to strong direct heads with matched supervision and actual compute. For arbitrary real hidden states, require a justified transition simulation relation or interval residual bound before claiming model equivalence. Use exact spectral/cycle compilation for verified reversible subspaces and price the classical/transient or dilated portion separately. 
