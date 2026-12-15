# TGR-CREAL-INTERPRETER-01: sound dyadic enclosures and invariant phase routing

**Verdict:** IDEAL_REAL_QUANTIZED_CORE_INVARIANT_PASS; EXACT_COUPLED_CERTIFICATE_PASS; FULL_ATTENTION_MODEL_AND_QPU_UNQUALIFIED.

Parent a1aff9d4b2a014d3d6c8a47ac65beef76cd5f746. AGENTS.md checked at parent and absent. This is the first continuous-state certificate in the series: verification concerns the actual specified real-valued recurrence rather than a separately supplied finite transition table. It is a deliberately favorable, small learned affine/clipped recurrent core with a fixed scalar attention branch. No checkpoint, external training service, GPU, TPU or QPU used.

## 1. Arithmetic contract

A closed interval [l,u]/D has integer endpoints, D=2^b. Addition and subtraction operate exactly on endpoints. Multiplication takes the min/max of four integer products, divides by D and rounds outward. Division by a strictly positive interval similarly encloses the four endpoint quotients. Signed floor division handles negative numerators explicitly; ceiling is -floor(-x). Affine evaluation uses interval multiplication and addition, ReLU and clipping use monotonicity. Model coefficients are exact rationals with denominator 1024; when a coefficient is not representable at the chosen precision, its outward enclosure is used. Endpoints are JavaScript BigInts, with no conversion to floating point in these enclosure operations.

For exp on [-4,4], monotonicity reduces an interval enclosure to two endpoint enclosures. For a nonnegative point x, reduce r=x/8 in [0,1/2], enclose the positive Taylor series through degree 16, and bound the remainder by twice its degree-17 term: the subsequent term ratios are <=1/36. Square the resulting interval three times. Negative x uses the reciprocal of the positive exponential enclosure. The tail inequality follows from an upper geometric series; it does not assume that a rounded term is the exact term. Every elementary arithmetic operation rounds outward. Argument range outside the fixed domain throws instead of returning an enclosure.

For the fixed scalar two-token attention with logits u,-u and values +1,-1, let

    A(u) = 2/(1+exp(-2u))-1 = tanh(u).

Use the ratio form, with the probability interval clipped to [0,1]. This is a small special case of softmax, not a complete abstract interpreter for arbitrary multi-head attention, normalization or GELU. Numeric comparisons against Math.exp and Math.tanh at bounded points are sanity tests; the soundness argument is the outward arithmetic plus the analytic tail bound. We did not use a general computable-real equality oracle or Schanuel-dependent machinery.

## 2. Learned continuous recurrent core

For L in {5,7,11,13}, define phase boxes

    B_p: s_p in [7/8,1], s_i in [0,1/8] for i!=p, u in [-1,1].

They are pairwise disjoint and imply that argmax(s)=p. Train eight small affine phase maps (two deterministic roots per L). Each root has a randomly relabelled L-cycle as synthetic training labels. Sample jittered s from B_p and scalar u uniformly in [-1,1]. Fit W by 320 full-batch gradient updates (3 samples per phase per update, learning rate .9) to preactivation targets 1.5 for the teacher successor and -.5 elsewhere. The fixed scalar attention disturbance is included in this training prediction. Quantize W to integer weights/1024. The proposal g is obtained from canonical point evaluations of the quantized core at u=0; teacher labels are stored for separate diagnostics only.

The **specified real-valued model** to verify is

    d(u) = (A(u)-A(u+1/32))/2,
    s'_i = clip_0^1(sum_j W_ij s_j - 1/2 + d(u)),
    u' = u/2 + A(u)/4 + eta, eta in [-1/8,1/8].

Clipping is implementable using ReLU differences; here its monotone interval rule is used. The nuisance update remains within [-7/8,7/8]. The ideal recurrence is the one above with exact rational parameters and exact real attention. We certify this recurrence, not an arbitrary BF16/FP32 implementation, and not unquantized training weights. There is no supplied ground-truth transition relation in the invariant verifier: the learned candidate permutation is checked directly against the quantized mathematical network for all states in each box and all allowed eta.

If B_p maps into B_g(p) for all admissible disturbances, induction gives membership of B_g^k(p) after every nonnegative number of steps. Therefore the phase argmax and the declared phase-zero observable can be evaluated by exact cycle arithmetic. The nuisance and full trajectory need not be predicted. The certificate covers only inputs in the union of the boxes.

## 3. Precision, subdivision and coupled reasoning

The natural interval evaluator separately encloses A(u) and A(u+1/32). This loses their correlation. Compare raw single-box evaluation, bisection of the nuisance coordinate, uniform dyadic partition depth search, and a coupled rule exploiting

    0 <= A'(u) <= 1,
    -1/64 <= d(u) <= 0.

The latter follows by the mean-value theorem for tanh. It preserves the shared dependence without calculating the two exponentials separately. Adaptive subdivision visits both children of a failed box and stops at a finite depth, yielding UNKNOWN if any leaf cannot be certified. Leaf endpoints are integer multiples of 1/256. The uniform baseline reevaluates every grid at each successive depth until all leaves pass. All passing covers are checked for exact endpoint coverage and independently replayed at 40-bit interval precision using the same interval kernel; removing a leaf fails the cover checker. The adaptive axis is deliberately fixed to u because the network design identifies the shared dependence there, rather than learned by a mechanistic policy. The work figures are counts, not timing.

| Rule | Phase boxes proved / 72 | Box evaluations | exp point calls | Passing leaves |
|---|---:|---:|---:|---:|
| Raw whole box, 24 bits |0|72|not recorded|0|
| Adaptive, 8 bits |72|616|2464|344|
| Adaptive, 12 bits |72|252|1008|162|
| Adaptive, 24 bits |72|224|896|148|
| Uniform depth search, 24 bits |72|228|912|150|
| Coupled rule, 24 bits |72|72|144|72|

Raw coarse failure is an abstention, not evidence that the model is unstable. Increasing precision reduces numerical enclosure inflation; subdivision reduces dependency overestimation. The adaptive/uniform difference is small (1.75% fewer evaluations at 24 bits); the analytic coupled rule gives the largest improvement. All counts include unsuccessful boxes during search but exclude high-precision replay, training, numerical sanity tests and serialization. The coupled rule still evaluates A(u) for the nuisance bound; the independent verifier below eliminates that cost using |A(u)|<=1.

## 4. Independent integer invariant verifier and lazy routing

check_creal_invariant.js does not import or use the interval arithmetic kernel, Taylor expansion, search leaves, teacher permutation or floating-point point predictions. It implements a separate analytic proof for this fixed architecture:

- Use the exact coupled bound d in [-1/64,0].
- Scale the affine bounds by S=8*1024=8192; all coefficients and phase-box endpoints now reduce to integer sums, with sign-aware endpoint choices.
- Check clip bounds against each proposed successor box and |u'|<=7/8 using |A(u)|<=1.
- Validate dimensions, integer weights and the permutation. The proof is for the hardcoded network formula and actual model payload in the pinned receipt, not arbitrary network architectures.

All 72 phase boxes pass with minimum phase slack 1024/8192=1/8 relative to the relevant inner target boundary. In fact these fitted clipped phase maps saturate to exact one-hot outputs throughout the boxes. This is a favorable robustness property of the constructed architecture, not evidence of generic transformer stability. The nuisance still evolves continuously.

The same verifier's test harness routes exact rational input vectors only if they satisfy a unique initial phase box and the nuisance domain. It reduces arbitrary nonnegative integer horizons modulo the verified cycle length, returning the phase and binary observable. Compare with independent binary permutation powering at 0,1,2,32,10^12 and 10^30 for selected exact boundary inputs. All 5,184 queries pass. This is a finite-map endpoint check and the induction theorem, not a trillion-step numerical rollout. Nonmember inputs return UNKNOWN. Altered permutations, zeroed weights, noninteger weight payloads and out-of-domain input examples are rejected. The in-memory routing record is trusted output of the checker; production deployment would require explicit payload/architecture binding and a separately validated fallback.

## 5. Fault witness

For each learned model construct a different recurrence that replaces the vector of preclip scores v by

    v'_i=(1-a)v_i + a v_(i-1 mod L), a=clip_0^1(4u-3).

At u=0, a=0; at u=1, a=1. From each canonical phase input, exact 40-bit interval point evaluation certifies the original successor class at u=0 and a distinct rotated class at u=1. All 72 paired witnesses pass. This refutes invariance for the original proposed phase partition on the altered network. It does not prove that every possible coarser observable factor is impossible. The fault is constructed and not a claim about naturally arising model errors.

## 6. Replay and remaining work

From repository root:

    node experiments/creal_interpreter.js
    node experiments/check_creal_invariant.js

Both algorithms executed in a V8 tool environment. Checks: 3,166 and 5,361. The first receipt serializes quantized weights, proposed cycles, all accepted covers, fault witnesses and finite long-horizon audits. The second receipt contains independent invariant margins and exact router checks. These are elementary analytic proofs plus integer/numerical checks, not Lean formalizations. No measured wall-time or energy savings; no physical quantum execution. Node CLI entry points are supplied; remote replay uses direct invocation of the same functions. CI remains unconfigured.

The architecture, saturation, nuisance dynamics, phase boxes, teacher cycles, seeds, training schedule, arithmetic precision, subdivision strategy and fault were author-selected. The fixed scalar attention algebra is unusually tractable. The next hurdle is a sound abstraction of a genuinely trained tied-attention core, with LayerNorm, attention across multiple tokens and nonlinearities, and a useful observable whose relevant state regions were not built into the task. The earlier ATTENTION-RELATION-01 model has known long-horizon drift; use it as a negative control, not a qualified reference. Preserve UNKNOWN and actual task/reference distinctions. See AGENT_HANDOFF.md for a bounded continuation.
