# TGR-RELATION-SIEVE-01: exact reversible factors of uncertain dynamics

Status: FINITE_RELATION_THEOREM_PASS; RATIONAL_INTERVAL_FIXTURE_PASS; TIED_ATTENTION_SUPPORT_EXTRACTION_PASS_ON_SAFE_OPS; CONTINUOUS_NEURAL_EQUIVALENCE_FAIL; REAL_MODEL_AND_QPU_UNQUALIFIED.

Parent d9bb6d96f65475232ba6314dcfae91fd942ac48b. AGENTS.md checked at parent, absent. Public synthetic CPU research only; no external checkpoints, weights, protected inputs or accelerator allocations.

## 1. Universal reversible congruence

Let X be finite, n=|X|, and F:X -> nonempty subsets of X a total transition relation. The goal is a surjective encoder q into a finite set Z with a permutation g such that every possible transition satisfies

    q(z)=g(q(x)), for all x in X and z in F(x).

Construct an equivalence relation E starting with the diagonal. Impose three closure rules:

- All successors of each x are equivalent.
- Equivalent sources have equivalent successors.
- Sources with equivalent successors are equivalent.

Take the least equivalence relation closed under those rules. A union-find iteration implements it: union each successor list, then repeatedly merge conflicting forward and reverse class pairs until a pass makes no changes. Every merge is forced in every reversible congruence, by determinism or injectivity of its induced permutation. At termination, the successor class is well defined and the induced map on the classes is injective. Finiteness makes it a permutation. Thus the constructed quotient is itself a reversible factor and is the finest reversible congruence, or maximal reversible factor. Every other reversible factor has a unique factorization through the quotient. This statement does not depend on transition probabilities.

## 2. Observable compatibility and minimal eventual factor

Let a:X -> A be a finite-valued observable, and C=F^n(X) with image of a set defined by union of successors. The images form a descending chain, stable by n. In a nondeterministic graph C can contain noncyclic descendants of cycles as well as cyclic vertices. Every c in C has a predecessor in C. For a reversible quotient (q,g), q(C)=g^n q(X)=q(X).

Suppose an eventual reversible observable predictor has a decoder y and finite per-start thresholds T(x), and a(z)=y(g^k q(x)) for every length-k path from x whenever k>=T(x). For any c in C, choose a predecessor path of length at least max_x T(x) entirely in C. Then a(c)=y(q(c)). Therefore the observable must be constant on each intersection of C with a reversible class. Because every reversible congruence coarsens the maximal one, a conflicting label on a maximal class proves nonexistence of any global eventual reversible factor under these assumptions.

Conversely, if a is constant on the stable-image portions of the maximal classes, define v as that label per class. Every path of length >=n reaches C, so the maximal quotient predicts the observable from then on. Minimize further by partitioning its permutation states according to their infinite periodic v-sequences. Iterative refinement by (current block, successor block) gives the exact partition. The induced map g remains a permutation. Any valid reversible predictor must distinguish different infinite observable sequences on stable states, so this final quotient has the minimum number of states among global eventual reversible predictors. In fact every valid reversible observable quotient refines it: eventual agreement of periodic sequences implies agreement at all times, and each original class has a stable representative. This is a finite exact theorem, not a neural simulation theorem.

For the minimized encoder q, let B_0={x:a(x) != y(q(x))}, and B_(j+1)={x:F(x) intersects B_j}. The earliest threshold is 0 if x lies in no B_j for 0<=j<n, otherwise 1+max{j:x in B_j}. B_n is empty because C has no disagreement. The verifier independently enumerates forward reachable sets and checks the claimed threshold, labels, permutation and all edges. A global failure can be salvaged by compiling on a separately checked forward-closed subdomain. No maximal partial-domain algorithm claimed.

## 3. Exhaustive and exact interval tests

Enumerate every total relation on two and three states (9+343=352 relations), every binary observable (2,780 relation/observable cases), and all set partitions. Independently enumerate compatible permutation partitions, compare the universal factor's fineness, global existence and minimum state count, and verify all accepted thresholds. Results: 1,048 possible and 1,732 impossible cases, 3,124 compatible-partition checks counting the observable repetitions. All decisions and minimal sizes agree.

Construct eight longer-period interval abstraction fixtures with two independent phase components, periods (5,7), (7,11), (11,13), or (5,13), repeated with different rational biases. For phase p, the nuisance coordinate u in [-8,8] evolves under

    u' = u/2 + b(p) + eta/2, eta in [-1,1], b(p) in {-1,0,1}.

The phase advances by one modulo its component period, and a transient flag 2 can go to 1 or 0, flag 1 goes to 0, flag 0 stays there. Use eight closed width-two nuisance cells. Intersect the exact doubled endpoint bounds with the doubled target cells to include every feasible successor, including both cells at boundaries. The image stays inside [-8,8]. The interval intersection formula proves coverage for all real u and eta in the source box; the code additionally checks a rational quarter-grid of u and eta values as an independent diagnostic. The abstract observable is the phase-zero indicator except for specified transient flag/cell corrections. If this observable is interpreted on continuous boundary points, a cell label is part of the abstraction state; no claim that differing cell labels agree across overlapping boundary cells. The experiment certifies paths of this finite relation, including nondeterministic assignments at shared boundaries.

Across the eight fixtures, 3,456 input-state records and 9,216 edges collapse into 144 quotient-state records (24x state-count compression). The stable image has 432 state records. Mean threshold 5/6, maximum 2; 1,728/3,456 states qualify at time zero. Every trillion-step result (3,456 input-state records) agrees with the exact long-period phase formula. This is cycle arithmetic, not execution of a trillion nonlinear steps. Each fixture's cycles retain nontrivial periods from 5 through 13, unlike the previous period-four study.

Inject a single cross-phase edge from a stable vertex of the first component. In all eight fixtures the formerly valid certificate fails independent edge checking, the full relation has no eventual global reversible predictor, and the unaffected forward-closed second component remains certifiable. This preserves 2,112 of 3,456 input-state records across the faulty fixtures; the compiler verifies the unaffected component independently. The fault is constructed to break the phase quotient; arbitrary relation failures need not admit an obvious unaffected component.

A missing successor is not itself a counterexample to the proposed quotient. The exact condition is that **every actual allowed edge preserves the proposed factor**, not that all edges were recovered. One may propose a factor from an incomplete relation and check it against an independent overapproximation or exact transition semantics. Without such a check, even a single omitted phase-changing edge can invalidate it. Conversely, spurious edges can destroy a valid quotient and cause a false abstention. The following neural experiment demonstrates both effects.

## 4. Learned support extraction from a tied-attention core

Train two 25,989-parameter width-48 cores (roots 5900 and 5901). Each has four-head cross-attention to a three-token learned instruction memory, a residual GELU MLP and two layer normalizations. State IDs are independently relabelled; the network receives only opaque start IDs and instruction IDs, not coordinates or an explicit relation at inference. The environment has 69 opaque states: three phase cycles (5,7,11) and three nuisance values per phase. Instructions 0 and 1 advance phase by one or two and independently permit any nuisance. Instruction 2 usually advances by one but also permits a second phase at phase zero of the five-cycle component. Training uses environment-supplied full transition distributions, not sampled labels; 480 AdamW updates with batch 96, BPTT through four tied steps, fixed and mixed instruction histories. All state and instruction identities are available during training; the extrapolation is to longer rollout depths, not unseen states or instruction identities. This is a synthetic tied-attention model, not a pretrained language model.

Extract candidate supports from the output distribution after one step from every canonical embedding. Compare top-1, top-3, top-6 and relative thresholds .25/.5/.75 of the largest probability. The six rules are a diagnostic comparison, not a calibrated support estimator. Compile each candidate relation using the finite quotient algorithm. The binary task readout is supplied by the evaluator: phase zero. Verify candidate q,g,y against every edge of the actual independent finite task relation and every state's label. This oracle check is available in the fixture. It is not inferred from the same network probabilities.

Safe instructions 0 and 1 (four root/instruction cells):
- Top-3 and all three relative thresholds recover all 828 true edges, zero extras. Each candidate has the exact 23-state reversible observable factor (5 register bits rather than 7).
- Top-1 omits 552 nuisance edges across the four cells but still yields a factor that passes every actual edge and label check. The missing edges are irrelevant to this declared observable, as verified by the independent task oracle.
- Top-6 adds 828 spurious edges and rejects all four cells despite valid true factors.
Faulty instruction 2 (two cells):
- Top-1 produces apparently valid 22- and 23-state factors on its incomplete candidate graphs. Both fail the actual edge check.
- Top-3 omits nine edges per cell; one candidate compiles and fails the actual edge check, the other rejects at compilation.
- Relative threshold .5 omits three edges in root 5900, recovers all in root 5901, and correctly refuses both global factors. All six rules fail independent global qualification in both faulty cells.

The candidate from a safe instruction has task-level correctness for all horizons once the actual relation check passes. No claim that it matches the continuous hidden-state model. Audit uninterrupted hidden-state recurrence separately without canonical re-embedding, using Boolean matrix reachability of the environment. Safe-op aggregate:

| Horizon | Decoded output belongs to allowed set (of 276) | Correct binary observable (of 276) |
|---:|---:|---:|
|1|276|276|
|2|276|276|
|4|276|276|
|8|240|265|
|16|128|240|
|32|98|225|

At depth 32 the uninterrupted model achieves 81.52% on the unanimous binary task, versus exact task-level predictions from the verified finite factor. There are 813 invalid consecutive decoded edges across the four safe cells (8,832 transitions). Faulty-op depth 32: 108 of 138 starts have unanimous task outputs, and 80 are correct; the other 30 cannot be assigned a unique output by that task relation at that horizon. The full neural core is therefore **not qualified for long-horizon equivalence**. No reference-accuracy floor was used to promote a shortcut; this is a negative-control extraction study explicitly separating finite task correctness from model preservation. A one-step recovered relation can be perfect while neural recurrence leaves its intended abstract state classes. To certify the actual continuous model, we need a sound reachable tube or invariant relation over hidden-state regions and an independently established observable bound, not just canonical probes.

## 5. Continuation

Develop an overapproximate abstract interpreter over local hidden-state regions, first for a small rational or quantized core with certified affine/ReLU bounds and then for attention/softmax using interval exponentials. Route uncertainty into the quotient only where the actual successor overapproximation respects q. Adaptive subdivision should concentrate on cells where uncertain edges mix phase classes. Track refinement work, certification coverage, false abstentions, and task vs model equivalence separately. Include delayed state substitutions and new initial-state neighborhoods. For physical circuit experiments, retain phase periods 5,7,11,13 with nonidentity powers; compare native compilation and initialization/measurement costs. None of the current fixtures require a QPU, and no native transpilation or hardware results are claimed.

## 6. Replay and limitations

    node experiments/relation_sieve.js
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python experiments/attention_relation.py --output attention.json

JavaScript experiment executed 430,340 assertions (including exhaustive and rational-grid coverage checks). Python ran twice with all non-path receipt values exactly equal, and py_compile passed. Initial Python run failed on a positional torch.argsort signature; fixed by using dim=-1 before the completed runs. Executed source Git blob d8930b04255923abf47cee374fea17679838e9a8 verified against remote. Raw local attention receipts' SHA-256 hashes are in attention_summary.json; the remote compact summary preserves per-root/per-instruction counts and rule outcomes. No Lean formalization, CI, accelerator, native transpilation, timing or general neural invariant proof. Chosen periods, observable, intervals, perturbations, model architecture, seeds, thresholds, and training regime are research choices.
