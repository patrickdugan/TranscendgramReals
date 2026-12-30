# TGR-STORYWORLD-TRIANG-01 · Hilbert storyworlds × UGC spectral scoring × certified gates → post-training evals

Triangulation of three read-only surveys (EvalMath/UGC; GPTStoryworld Hilbert constructs; Lean formalization table).
Sources: MoralityLabAI/EvalMath @bd20746; OpenAI The-Unique-Games-Theorem (openai/math @7ef5c0c, Lean theorem11);
MoralityLabAI/GPTStoryworld main @acda4eb9 + feat/storyworld-lean-hilbert-verifier (Lean 4.35 zero-sorry Hilbert metric core);
patrickdugan/hybrid-notebook arith_tensor_01; patrickdugan/TranscendgramReals TGR-RAMANUJAN-COVER-01; patrickdugan/OntologicalProofs.

## A. What storyworlds already have (Hilbert constructs)
Weighted Hilbert space Vec d = Fin d -> Int, innerW<x,y>_W = sum w_i^2 x_i y_i, normSqW, Dirac d_D^2 = sum w_i^2 (x_i-y_i)^2,
weighted L1/Linf; Cauchy-Schwarz/parallelogram/polarization/Pythagorean/Lagrange kernel-verified; Clifford 2-generator HG-2
(D_w(x)-D_w(y))^2 = d_D^2 * I; tensor kernel K=(9/25)^h alpha=3/5 beta=4/5 chordal 2(1-K); BNumber state vectors [-1,1]^d;
SAE/spectral-triplet embeddings phi(x) in C^d via Connes metric sup|x(a)-y(a)| s.t. ||[D,a]||<=1; 9D encounter embedding
weighted norms; hash-bucket belief manifolds; Hilbert secret endings 2-qubit; coherence = Topology_Coherence eval property
(judge score, spectral drift, CKA - not inner-product measures).

## B. What UGC math adds (spectral scoring bridge)
Satisfaction fraction = operator norm: projectors P_e = 1[C_e] in C(X), A = |E|^-1 sum P_e, ||A|| = max_a A(a) = val(G);
H = 1 - A positive, min spectral value = 1 - val(G). Conditional: efficient poly-dim rational Hermitian approximation within tau,
2tau < 1-eps-delta => P=NP. Storyworld quest satisfaction can be scored exactly this way with the caveat reported.

## C. Triangulated design hooks (post-training, specific then general)
C1 satisfaction-projector spectral scoring: storyworld quest/contract satisfaction scored as certified min spectral value 1-val(G)
of a finite projector algebra; gate training by certified eigenvalue computation; report conditional NP-hardness caveat with any scorer.
C2 certified low-spectral-subspace rank ceiling: storyworld embedding/interface coherence eval = certified bound on (d_E+1)th
singular value via arith_tensor_01 rank(B P_E A) <= d_E with leakage eta: ||(I-P_E)A|| <= eta gives rank-d_E approximation within ||B|| eta;
subspace d >= 1 encodable isometrically in ceil(log2 d) binary wires (wire budget for storyworld state vectors).
C3 temperedness/mixing gates: storyworld narrative propagation maps gated tempered iff discriminant lambda^2-4(d-1) <= 0 exact integer;
mixing decay certified (p^t)^2 <= (4(d-1))^t (q^t)^2; gap identity d^2-4(d-1)=(d-2)^2 strict for d>=3; Selberg quarter iff disc<=0;
non-normal transient overshoot (Jordan 1+t^2 eta^2) = certified failure signature with witness matrices; Kreiss-corrected early-exit gates.
C4 feedback supercriticality gate: post-training self-improvement loops in storyworlds gated by exact rational threshold
b*c > (1-a)(1-d) iff dominant spectral radius > 1 (RSISpectralThreshold.dominant_gt_one_iff, sqrt-free discriminant_nonneg);
concentration companions MultigenHoeffding/RunningMax give certified arithmetic; coefficients estimated independently + OOD measured.
C5 detection floor and probe order: eval detection floor >= 1/4 harmonic_detection_bound exact rational; rankThree 9 < 1/4 exact;
probe-order indifference (MorphospaceProbeOrder), separating-probe gaps + NoGo impossibilities formalized - storyworld probe batteries
must respect order-indifference or declare the ordering as part of the eval contract.

## D. Verb back to mechinterp strategies
Formalized mechinterp hooks found: probes (order-indifference, separating gaps, NoGo), certified intervention shield DualLDTIntervention
(HybridTRMLDT formal/CCA), causal-cut projection identity AF10 kernel-checked, Horn/Bellman AF11-17, LoopedTransformers AF10-17 zero-sorry.
NO Lean SAE / steering-vector / logit-lens formalization found in either org; SAE/steering gated only by EvalMath mechinterp-power preflight
skill (Python). Verbatim strategy: (i) storyworld belief manifolds (hash-bucket) get probe-order-indifferent eval hooks so probe
order cannot game scores; (ii) character steering reuses Clifford HG-2 invariant (D_w(x)-D_w(y))^2 = d_D^2 I as a certified steering
invariant shield; (iii) spectral-triplet Connes embeddings phi(x) scored by certified (d_E+1)th singular ceiling instead of CKA drift;
(iv) SAE/steering formalization is the open gap - first certified SAE dictionary norm bound would close it.

## E. Eval surfaces to apply in post-training
Specific: PreferredEvals catalog+gym single-turn pairwise/choice/short-answer against OpenAI-compatible local models; gyms/SyntheticFoundry
v3 storyworld/MAS families (online_revocation, operator_commutation, bpd_loop, self_audit_gate) + 32 coupled one-bit protocol-flip twin
pairs + Architect-vs-Saboteur exact CPU referee; benchmarks/AmericanValuesBench; TrainingParanoia RHT-26-28; spiral_ln reward math with
UGC-world fixtures. General: any storyworld eval scored by satisfaction fraction can adopt C1-C5 as certified gates; the NP-hardness caveat
(C1) and OOD coefficient estimation (C4) must be reported per eval.

Status: SYNTHETIC_TRIANGULATION_DRAFT; no model runs, CPU only; Lean citations from worker surveys (see research memos:
evalmath-ugc.md, storyworld-hilbert.md, lean-formal-triangulate.md).


## F. Addendum (late-verified, feat/hg-lean-01-epistemic-hypergame)
GPTStoryworld branch feat/hg-lean-01-epistemic-hypergame carries lean/ StoryworldLean, Lean 4.35.0 lake project (11 modules):
HilbertMetric.lean 62 kernel-verified theorems (weighted inner product Fin d -> Int, Cauchy-Schwarz/parallelogram/polarization/pythagorean/lagrange,
Dirac/Clifford metric geometry, L1/L-inf narrative-metric interpolation diracSq_le_l1Dist_sq / l1Dist_sq_le_dim_mul_diracSq /
linfDist_sq_le_diracSq, trajectory Lipschitz diracSq_trajectory_lipschitz, HG-01 kernel/chordal/Voronoi/rank-obstruction/projection-margin, 9D pathing basis)
zero sorry zero custom axioms (propext/Quot.sound/Classical.choice only, AxiomAudit).
Compactification.lean 18 theorems: approx_compactification_value_loss_bound |V_h(s)-V~_h(q(s))| <= eps0 + h*(epsr+epsT*M),
greedy_quotient_policy_regret_bound <= 2*epsQ, pp2_kite_projection_sound alpha=1-(1/5)/rA -> certified value-loss and policy-regret gates for C4.
HybridTRMLDT DualLDTTrajectory.uniform_value_error_regret value reference: value chosen <= 2*epsilon (Int omega) 0 sorry -> certified intervention shield bound.
Negatives ix51 decision probes hand-proved "No formal Lean proof" + JS 3,937,696-check audit; RSITopology CONTROL_RISK_THEOREM handwritten not-Lean;
Metamath ports of Lean mechinterp gates on codex/lean-library-context formal/metamath (8 ports set.mm 806509385).
No Lean SAE/steering/concept-erasure/logit-lens anywhere; those are Python certified numerics: TRMStoryworld trm-interp SAE CLI, Pixieology steering,
percolation-interp SAE/VPD sieve, FERN shuffled-control probes, SelfModels nafsprobe 12/12 vs 0/12 sham.
StoryworldLean gives certified constants for C3/C4 directly: narrative-metric interpolation inequalities and trajectory Lipschitz bound the propagation gates;
Compactification value-loss eps0 + h*(epsr+epsT*M) and regret <= 2 epsQ make C4's supercriticality gate certified end-to-end rather than rational-threshold-only.


## G. Second addendum (BPD mechinterp Lean certificates)
MoralityLabAI/BPD mechinterp/bpd/theory: Lean 4.19.0 Init-only kernel certificates for BPD identifiability/mask invariance -
OptimalBasis.lean 17 thms (conjugate_mask_iff_commute, observed_edit_invariance_iff_commute, block_write_invariant, five-direction
exhaustive atomic examples, shear counterexample) 0 sorry in-file #print axioms; FiniteFiltration.lean 6 thms optimal_iff_saturates;
GreedyRank.lean 3; EnergyFiberRank.lean 5 EFD-01 rank arithmetic, all re-verified 0 sorry.
Honest scope per OPTIMAL_BASIS_AND_MASKS.md: general vector-matroid theorem NOT yet Lean-formalized; greedy/anchor-invariant/real-norm parts paper derivations.
LS-SAE-adjacent exact-rational Fraction witness: LoopedTransformers mechinterp/sae_causal_transfer/loop_depth.py matched-feature kill +5k/8 vs -5k/8 under recurrence (toy, no Lean in SAE campaigns).
EvalMath experiments/bpd_lean_curriculum_v2 KERNEL_AUDIT.md Lean 4.19.0 commit 6caaee842e94 CI run 43705790859: 192 positive + 192 negative refutations kernel-checked six files, 384/384 empty axiom inventories via #print axioms, negatives witnessed by explicit satisfying assignments.
Negatives kept: EvalMath mechinterp-reverb BPD mirror no Lean float32 torch; VPD llama_steer.py NumPy float steering; percolation TopK-SAE consumer-only; SelfModels/Hermes no Lean SAE/steering.
Still no Lean SAE-training/steering-vector formalization anywhere in the orgs -> mechinterp verb hook (iv) gap stands; BPD mask-invariance certificates give certified edit-invariance shields for storyworld character edits (block_write_invariant).
