# TGR-LATENT-FACTOR-01: extracting maximal reversible factors from learned instruction dynamics

Status: OPAQUE_STATE_CPU_PASS; EXACT_EVENTUAL_OBSERVABLE_FACTOR_PASS; LONG_HORIZON_NEURAL_EQUIVALENCE_FAIL; NATIVE_QPU_AND_REAL_TRANSFORMER_UNQUALIFIED.

Parent 9c8324748864a531b43d9464279f94f6780fd33e. AGENTS.md checked at parent, absent. Public synthetic research, CPU only. No external model, weights, protected data, or accelerator jobs.

## 1. Opaque-state learned interpreter

Move beyond the preceding explicit edge-memory task. A hidden state has two coordinates in Z/4Z, but their 16 joint values are relabelled by an independent random bijection per root. The network sees opaque state IDs and instruction IDs, never an explicit transition table or the coordinate decomposition. The synthetic environment defines eight instructions: phase increments by one and two, nuisance increment, a phase-controlled nuisance flip, coordinate swap, nuisance reset, nuisance fold, and phase fold. The first five are reversible. A context is a four-instruction word. In each root, 350 training, 50 development, and 200 test words per family are sampled without replacement from the reversible and mixed word sets. Words are disjoint, not necessarily the resulting functions (different words can implement the same transformation). Primitive instruction types are shared across splits.

The tied neural interpreter is a 16,000-parameter recurrent MLP: state and instruction embeddings of width 48, concatenation, 96-wide GELU, linear projection to 48, layer normalization and a linear state-ID readout. It is not a transformer. Train roots 4300 and 4301 for 600 AdamW minibatches of 128, learning rate .003, gradient clipping at 1. Each example executes the word twice, supervising opaque output IDs at every primitive step. No hidden coordinate labels, explicit quotient labels, or Fourier loss are used for training. The observable used later is the parity of the first hidden coordinate, supplied by the task designer only to the compiler/evaluator. Development gate: full neural state accuracy at least 98% at every tested word horizon (1,2,4,8,16,32) in both families before test evaluation. Both roots pass; lowest development cell accuracy 99.375%.

Probe the neural core from every canonical state embedding, execute one word, decode the resulting state IDs. The extracted table is a candidate finite abstraction. Independently compare it against the synthetic environment's known word semantics before admitting exact factor compilation. Compare powers of this extracted table against uninterrupted neural recurrence and task truth. Repeat from 16 canonical starts per word, for six horizons. Also patch the decoded canonical embedding into the recurrent state after one word and compare the next word's readout with the unpatched continuation.

| Family | Held-out words | One-word tables verified | Two-word canonical patch disagreements | Compiled state answers | Neural state answers |
|---|---:|---:|---:|---:|---:|
| Reversible |400|400|0/6400|38400/38400|38377/38400|
| Mixed |400|400|0/6400|38400/38400|38388/38400|

All 76,800 compiled state answers equal the known task. Neural recurrence has 35 mismatches at longer horizons (2 at 8, 15 at 16, 18 at 32); no mismatches in the first two-word patch audit. At horizon 32 the extracted table yields 12,800/12,800 correct answers, compared with 12,782/12,800 for uninterrupted recurrence. Thus local state substitution tests are insufficient to prove a global simulation relation. These results show improved task execution relative to this small trained core, conditional on the independently verified table. They do not establish exact neural model equivalence. The direct symbolic interpreter remains the appropriate task baseline. No timing or speedup measurements are claimed in this study.

## 2. Universal reversible factor theorem

Let f:X->X be any deterministic finite endomap, n=|X|, C=f^n(X). The descending image chain stabilizes by n; f restricts to a permutation pi:C->C. Define

    r(x) = pi^(-n)(f^n(x)).

Then r|C=id and r f = pi r. This is an equivariant retraction to the recurrent image. Every equivariant map q:X->Y with q f=g q and g a permutation satisfies

    q(x)=g^(-n) q(f^n(x))=q(r(x)).

The second equality follows from equivariance on C and f^n(x)=pi^n(r(x)). Hence every reversible factor of f factors uniquely through r (uniqueness since r|C=id). This gives the maximal reversible factor, including well-defined asymptotic phase for transient states. It is not the same as embedding an irreversible map into a unitary on its full input register.

For a task observable a:X->A, refine the partition of C by the signature (current block, successor block) until stable. Two recurrent states are equivalent exactly when their infinite future observable sequences coincide: each refinement enforces another finite prefix, and a stable partition is closed under taking successors. Let b:C->Z be the resulting quotient. Since pi is surjective, the induced map g:Z->Z is surjective and thus bijective. The observable descends to y:Z->A. The phase map q=b r is equivariant. For every x, define T(x)=0 if a(f^t x)=y(g^t q(x)) for all 0<=t<n, otherwise one plus the largest t<n at which they disagree. For t>=n the original state lies in C and the equality is automatic, so this is the earliest suffix threshold and

    a(f^k x)=y(g^k q(x)) for every k>=T(x).

The quotient is minimal among reversible eventual observable predictors: any reversible predictor that eventually reproduces the output sequence from each recurrent input must distinguish two different periodic output sequences. Equality of periodic sequences on a sufficiently late suffix implies equality at all times. Thus its encoder partitions C at least as finely as b. This theorem concerns finite exact maps and a declared observable. It does not establish computability or efficient recovery of such a quotient for arbitrary continuous neural dynamics.

Independent exhaustive diagnostics enumerate all 256 maps on four states, all 15 partitions of their input set and all 16 binary observables. Check all 592 compatible reversible partitions, then all 4,096 map/observable cases with independent periodic-word and partition-minimality comparisons. Check earliest suffix threshold by explicit trajectory comparison through time 27; for four states the recurrent sequences have periods dividing 12. These tests support the mathematical argument, not a Lean formalization.

## 3. Extracted reversible observable factors

All 800 verified word tables admit the exact quotient. Full state has 16 labels (four bits). Stable images and output quotient sizes:

| Family | Stable image size distribution | Observable factor size distribution | Mean factor bits |
|---|---|---|---:|
| Reversible |16:400|2:224, 4:176|1.44|
| Mixed |1:50, 2:49, 4:193, 8:108|1:51, 2:273, 4:76|1.0625|

The mean register width for the extracted observable factor is 1.25125 bits across the 800 words, down from four for the full state. Constant output factors need no register. This is representational compression for a specific classical observable; it discards information and does not compress the full unitary. No coherent encoder for arbitrary superpositions is implemented.

All reversible cases satisfy the quotient relation at time zero. In mixed cases, 5,884/6,400 initial states qualify immediately; 6,184 qualify by one word, and all qualify by two words. Mean suffix threshold .114375 words, maximum two. The compiler verifies the output identity at horizons 1,2,4,8,16,32 and 10^12 whenever the threshold allows it: 89,384 test-panel assertions, including all 12,800 trillion-word outputs. Use exact binary function powering for the large horizons, not unrolled neural recurrence. Neither the million-step nor trillion-step neural model was run. The task outputs are certified by the supplied finite task relation and theorem. The coarse observable was chosen to match the constructed dynamics, and these small factor sizes should not be generalized to arbitrary programs.

## 4. Cyclotomic and quantum execution

Each recurrent quotient cycle of length l has roots of unity exp(2 pi i j/l) as its spectrum. Use exact cycle powering for the future output; no numerical pi approximation is necessary. For these fixtures every quotient has at most four states and order dividing four. A lookup-only classical implementation is simpler than a quantum run.

For a physical compilation reference, synthesize every permutation of zero, one and two bits via Dijkstra over X and directed CX gates, with costs 1 and 1001 respectively. Verify all generator edge inequalities and each stored path's exact permutation and cost. The gate families cover 1, 2 and 24 permutations. This proves weighted optimality only for those families. Pad any unused computational-basis states with identity if needed. Synthesize the requested powers directly, using the verified factor permutation. The output is a circuit for the factor register initialized with a classical index q(x) and interpreted with y. State encoding, classical threshold computation and measurement/readout costs are excluded; no quantum speedup claim. The full input unitary is not preserved.

| Family / word horizon | Mean X/CX count | Mean CX | Identity evolution cases |
|---|---:|---:|---:|
| Reversible / 1 |1.0025|.44|116/400|
| Reversible / 2 |.215|0|314/400|
| Mixed / 1 |.6625|.285|235/400|
| Mixed / 2 |.12|0|365/400|
| Both / 4,8,16,32 |0|0|800/800 per horizon|

18 distinct quotient programs (including the zero-bit constant) appear across the 4,800 circuit records. The compact remote receipt includes OpenQASM for the nonzero-bit programs. These are evolution-only programs, without preparation/measurement. No native transpiler comparison or device experiment; Qiskit is not installed and CPU is the sensible execution backend for this particular finite quotient. The identity result is caused by the chosen short-period fixture family, not a discovery of universal zero-depth quantum dynamics.

## 5. Reproduce and limitations

From repository root with PyTorch and NumPy installed:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python experiments/latent_factor.py --output receipt_replay.json
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python -m pytest -q experiments/test_latent_factor.py
    python experiments/test_latent_factor.py receipt_replay.json quotient.json

Actual CPU runs used Python 3.13.5, PyTorch 2.10.0+cpu, NumPy 2.3.5, two threads. Two complete training/evaluation runs reproduce all shared non-timing result fields exactly, excluding output filename; the second additionally serializes factor mappings, labels and thresholds. Three targeted pytest functions and py_compile passed. Initial tests returned counts and emitted two pytest warnings; changed them to assertion-only wrappers and reran, with no warnings. Executed final source Git blobs latent_factor.py 691bfa9cf32220eacb267a2db87649feb7f8ac1d and test_latent_factor.py 131bce39e1818243e18cbfcb1c9444f0b6905eae. The compact summary records the raw receipts' SHA-256 hashes and reproducible counts. No CI configured. No model weights committed. Architecture, task grammar, coarse observable, gate cost, seeds, training schedule and thresholds are experimental choices.

Next: extract a candidate partition from actual tied-attention trajectories where the observable is defined by independent task evidence, and primitive labels are absent. Test delayed canonical substitution and cross-context transition compatibility, with fresh intervention roots and no explicit oracle table in the router. Develop an interval or relation-based overapproximation of uncertain transitions that admits exact observable preservation only where every allowed edge respects the factor. Include non-short periods, changing contexts, non-normal transients, and direct task-symbolic/linear/early-exit baselines. Charge extraction, verification and initialization; compare native compilation only on sufficiently large nontrivial reversible factors. Preserve the 35 long-horizon model mismatches as a required counterexample to a two-step equivalence gate.
