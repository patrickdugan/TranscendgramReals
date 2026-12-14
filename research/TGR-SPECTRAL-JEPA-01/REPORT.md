# TGR-SPECTRAL-JEPA-01: tied attention, spectral forecasting, and context-conditioned lazy composition

Status: SMALL_TIED_CORE_CPU_PASS; FIXED_SPECTRAL_SHORTCUT_FAIL; FIVE_MILLION_PARAMETER_TASK_QUALIFICATION_FAIL; TASK_SPECIFIC_GRAPH_SIEVE_PASS; NO_GENERAL_MODEL_OR_QPU_PROMOTION.

Parent 831b3ddcb8d0849e07418f6bbfefca37d91d4585. No AGENTS.md existed at the parent. Public synthetic research, no checkpoints or downloads. Source files were executed locally with PyTorch 2.10.0+cpu and their exact Git blob hashes were verified after connector push.

## 1. Experimental architecture

An eight-node pointer-chasing task replaces the constructed oscillator teacher. Each context is a permutation or a general functional graph given explicitly as eight destination indices. A model starts from a learned node embedding. Four-head cross-attention to static key/value memory, a two-layer GELU MLP, and two layer normalizations form a tied recurrent core, applied eight times. Supervise each intermediate pointer label. This is a small tied attention model with an explicitly structured memory and intermediate supervision, not an ordinary pretrained language model.

Compare the same initial weights, context streams and AdamW schedule with and without a damped-rotation auxiliary predictor. In complex paired coordinates the predictor is

    z_(t+j) = exp((-softplus(gamma) + i omega) j) z_t.

Train it at cut depth four against detached subsequent hidden states (.15 MSE weight) and future task labels (.25 cross-entropy weight). The decay ensures the predictor itself is nonexpansive in Euclidean norm, but does not certify the actual recurrent core's dynamics or prediction residual. Frequency and decay are trainable per pair and shared across contexts. This is a JEPA-inspired supervised auxiliary loss, not an independent target encoder. Full recurrence training loss is also retained. Baseline has dormant predictor parameters for matched initialization. The model sees the edge table; the task is intentionally a clean test of context-dependent computation.

Small panel: width 64, 34,312 parameters, two paired roots (1700–1701), 240 steps of 64 contexts per arm, alternating graph family. Per family/model: 256 development, 2,048 calibration, 512 test contexts from separate PRNG seeds. Random graph samples can recur across splits; no graph-identity-disjoint split. Same evaluation seeds across paired arms. Fit an affine ridge endpoint map from h_4 to h_8 on development contexts. Compare ordinary depth-4 readout, fitted linear surrogate, and trained spectral prediction. For statistical early exit use the fixed 8 confidence thresholds with Bonferroni-corrected one-sided binomial CDF at 1% conditional model-mismatch risk. As in LOOP-03, this is conditional on iid sampling of contexts, frozen predictions and rules; numeric SciPy CDF, not exact rational inversion. It does not certify task correctness of the reference.

| Family / arm | Full endpoint accuracy | Early readout | Fitted linear | Damped spectral | Routed coverage |
|---|---:|---:|---:|---:|---:|
| Perm / baseline |100%|37.109%|33.984%|--|0%|
| Perm / spectral |100%|37.109%|32.813%|37.109%|0%|
| Mapping / baseline |100%|78.906%|78.906%|--|0%|
| Mapping / spectral |99.805%|78.906%|75.293%|78.906%|0%|

The raw endpoint spectral prediction has exactly the early-readout task accuracy in each of the four trained spectral-family cells; it offers no observed shortcut advantage. All eight small-model calibration cells abstained. Relative to full recurrence, the spectral auxiliary training loses two endpoint labels across the two mapping cells and increases intermediate cross-entropy. Only two roots; no statistical learning-superiority claims. Final loss differs by objective and is not a matched metric.

## 2. Fourier mechanistic diagnostic

rFFT over h_1,...,h_8, grouped with its real conjugates, exact reconstruction checked to FP32 tolerance. Select one group with largest development ablation effect on intermediate label CE, one by energy, and a sham with smallest ablation effect. Freeze masks for test. Ablate and sign-flip through the linear readout. All eight small-model cells select the same dominant DC group by both energy and causal effect. Example root 1700 baseline permutation: held-out CE .001831 original, .255366 DC ablation, 1.676018 DC sign reversal, .727883 sham sign reversal. This is a readout intervention on already computed trajectories. It neither shows a low-energy causal-frequency advantage nor demonstrates that removing a Fourier mode during recurrence preserves computation. DC dominance is a negative result for direct transfer from the oscillator studies.

## 3. Five-million-parameter gate

Width 800 gives 5,139,208 parameters. A two-step smoke using .002 LR initially had rising loss (2.895 -> 12.020); this historical variant used an unconditional .002 LR. The committed implementation uses .0003 for widths above 128. Completed one paired root with 120 steps, batch 16, four CPU threads, same evaluation sizes. Per-arm training times approximately 7.54 and 7.57 s, excluding evaluation and initialization. Full endpoint test accuracy baseline 12.89% permutation / 27.15% mapping; spectral 12.11% / 31.05%. Three of the four cells select a high-coverage early readout because agreement with a weak reference can be easy. This is a false promotion hazard; **reject shortcut qualification until a separately predeclared task-accuracy floor is met**. The current script records both metrics but does not enforce that floor in the confidence selector. A 600-step batch-32 extension hit the tool execution timeout and produced no complete receipt. Do not claim a completed 5M training campaign. Next qualify a functioning model on smaller warmup LR, initialization and batch schedules, then repeat fresh roots. A fully validated model of this size remains open.

## 4. Context-conditioned operator as a better shortcut

The failure is consistent with the data-dependent dynamics: the same current node under two different edge tables can have different futures. An input-independent rotation or fitted map cannot resolve that information if it is not in the state. Expose the context explicitly to the surrogate.

For a graph f on N nodes define (P_f u)(x)=u(f(x)). Then P_f^k u evaluates the requested observable k steps ahead. For permutations, P_f splits into cycle blocks; each length-l block is diagonalized by the DFT over the l-th roots of unity. For general functional graphs, transient paths feed directed cycles. An exact lazy compiler can follow the transient and use a cycle index, or use integer pointer doubling. No approximation to pi or general transcendental zero oracle is required. For arbitrary horizons, binary composition takes O(N log k) table operations, reusable across requested readouts.

A separate script graph_sieve.py queries the trained tied attention core once, in parallel from all eight canonical node embeddings, yielding a candidate discrete transition table. It compares the table to the known explicit task relation. If every entry agrees, integer repeated squaring of the table yields the exact task answer for every start/horizon; otherwise fall back to the original recurrent model. The task relation is an oracle available in this synthetic problem. This proves task-level correctness of accepted outputs, not equality of every latent activation or the full network output on unknown contexts. An exact symbolic baseline uses the given edge table directly and is much cheaper. Extracting a learned table is a prototype for mechanistic compilation of an unknown transition; here the oracle makes verification and bypass trivial.

Two baseline small roots, 512 fresh sampled graphs per family and root. Test all eight starts: 2,048 graph records and 16,384 endpoint queries. All predicted transition entries equal the true relation; all 2,048 graphs qualify and all 16,384 queried endpoints match the full trained model and exact task. Four corruption fixtures correctly fail the table-equality check. Actual fallback branches on the evaluation graphs are empty, so this is not an empirical test of nonempty fallback execution. Exact jump agrees with iterative composition through depth 64 on a separate 512-graph panel, including transients and cycles. 142 assertions passed.

Actual CPU timing, mean of four case medians (9 repeats per arm after one warmup, fixed order, 64 graphs per batch, no training or graph generation inside timing):

| Queries / graph | Full recurrence ms | Probe + check + jump ms | Direct symbolic ms | Full / probe speed ratio |
|---:|---:|---:|---:|---:|
|1|2.759|1.426|.0111|1.93x|
|2|3.295|1.432|.0113|2.30x|
|4|5.360|1.437|.0113|3.73x|
|8|9.479|1.287|.0098|7.37x|

Timing includes memory projection and the actual router, not an audited full recurrence followed by a hypothetical saving. The probe computes eight transitions per graph in parallel; the full path computes eight per query sequentially. This is a single-host microbenchmark with fixed order, no confidence interval, no energy/accelerator measurements and no general claim. The symbolic baseline decisively dominates both learned approaches on this explicit graph problem.

## 5. Next gate: learned context-conditioned spectral JEPA

Use a hypernetwork or attention to generate a compact context-dependent evolution operator. Compare a block-circulant/rotational parameterization, unrestricted low-rank linear operator, AR(2), direct multi-horizon head, ordinary early exit, and task-specific symbolic baseline where available. Train the predictor on random depth cuts, test unseen horizons, permute input graph labels, split by graph identity (including duplicate rejection). Evaluate real task quality before shortcut calibration, and preserve the default full path. Study whether invariant causal subspaces exist across contexts, using phase-only interventions and amplitude-matched shams. Where a learned discrete abstraction is extracted, verify its transition rules with independent evidence; a table-equality oracle will generally be unavailable in a transformer. Try computable-real interval bounds on a local surrogate residual and downstream margin, with explicit UNKNOWN. Then compile task-observable phase networks to QSIEVE for native transpilation. No QPU result is claimed here.

## 6. Reproducibility

From repository root, with Python, torch and scipy installed:

    OPENBLAS_NUM_THREADS=1 python experiments/spectral_jepa.py --output receipt.json
    OPENBLAS_NUM_THREADS=1 python experiments/spectral_jepa.py --width 800 --steps 120 --batch 16 --roots 1 --threads 4 --output scale.json
    OPENBLAS_NUM_THREADS=1 python experiments/graph_sieve.py --output graph.json

The default run and graph study were independently repeated locally: all non-timing results (excluding output filename) matched exactly. The 120-step scale panel ran once; longer run timed out. py_compile passed. Source Git blobs f375c67e1e2fb3091fb6d456e2be5f16802d8a23 and 1ec2b55811966933ddd350ccc5cca6658ed18bf1 were verified against remote content. Compact observed counts, timing and hashes of full local receipts in summary.json; scripts regenerate the full tables. No CI, no GPU, no TPU, no QPU; Qiskit and Ruff absent. Direct Git transport fails DNS; connector writes succeeded. Task, architecture, seeds, loss weights, scaling LR, thresholds and benchmark settings are author-selected. No protected data, model weights or external services used.
