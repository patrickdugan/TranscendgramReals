# TGR-HYBRID-MUON-01

**Verdict: CPU_NUMERICAL_REFERENCE_PASS; HYBRID_SUPERIORITY_UNQUALIFIED; KEEP_POLAR_BASELINE.**

## Mathematical bridge

For a matrix parameter W reused at depths k, let p_k(W) be a classical policy and psi_k(W) a normalized pure quantum state. Write D for a trial direction, Jc and Jq for their respective Jacobians, and F for the probability-coordinate Fisher matrix diag(1/p). For a fixed context panel,

  C = mean_(context,k) [Jc^T F Jc / 2],
  Q = mean_(context,k) Re[Jq^* (I - |psi><psi|) Jq].

The local expansions are KL(p||p') = alpha^2 d^T C_k d + O(alpha^3) and squared pure-state trace distance = alpha^2 d^T Q_k d + O(alpha^3). C and Q are PSD, and Q removes a physically irrelevant global phase. The pilot uses real amplitudes, one Bernoulli policy, and equal weights across depths. A mixed-state extension would require a suitable metric and separate finite-step verification.

Candidate hybrid polar: polar(reshape((C + beta Q + ridge I)^(-1) g)). The more principled spectral candidate solves

  maximize g^T d - (1/2) d^T H d, subject to ||reshape(d)||_op <= 1,
  H = C + beta Q + ridge I.

With ridge > 0 the objective is strictly concave. Frobenius projection onto the spectral ball clips singular values at one. For any feasible d, set A = reshape(g-Hd). Concavity and operator/nuclear duality bound suboptimality by ||A||_* - <A,D>. This is a mathematical bound in exact arithmetic; the implementation reports/checks a floating-point gap. With H = mu I the unconstrained spectral objective has clipped singular multipliers sigma/mu. An additional nuclear penalty epsilon||D||_* recovers the ATG robust spectral prox; uncertainty calibration is separate. The experiment normalizes directions to unit Frobenius norm *after* computing the candidate, so the gap pertains only to the unnormalized optimization, not to the executed step.

Use direct measured depth-wise mean KL and squared trace distance to reject or shorten the step. The local quadratic model alone cannot establish finite-step feasibility. A phase-only fixture (|+> to |->) gives zero KL for Z measurement and unit squared trace distance; a classical observed-policy guard can miss coherent drift.

## Experiment

16 public paired roots 74000–74015, 30 steps, four shared weights reshaped to 2x2, 12 train and 16 test contexts. Each recurrence updates a two-dimensional classical state using tanh, and the quantum branch applies two RY rotations controlled by the same weights followed by CNOT, alternating context features by depth. Teacher parameters are generated on the same public root. Loss is Bernoulli teacher KL plus pure-state infidelity, at depth 3 during training and depths 3 and 5 on held-out contexts. Gradients and metrics use centered finite differences (h=1e-5). Beta=1, ridge=.05. Each arm uses unit-Frobenius directions and the same geometric backtracking schedule starting at .4, accepting the first step with both max-over-depth mean classical KL and max-over-depth mean squared trace distance <=.02. No loss-decrease line search; finite-step checks use FP64 on the train panel only. No actual stochastic RL rollouts, momentum, BF16, hardware measurement, or calibrated uncertainty. Polar is exact full-rank 2x2 polar with raw fallback near singularity, rather than a timed production Muon kernel.

Mean test loss (lower is better):

| Direction | Depth 3 | Depth 5 | Mean max KL | Mean max squared trace distance |
|---|---:|---:|---:|---:|
| Raw | .047697 | .053288 | .003631 | .012139 |
| Polar | .005154 | .012600 | .003637 | .013378 |
| Classical metric | .047352 | .055126 | .001333 | .012525 |
| Quantum metric | .087616 | .109778 | .004229 | .012123 |
| Hybrid metric | .097720 | .110382 | .003064 | .012759 |
| Hybrid polar | .005280 | .012526 | .003376 | .012710 |
| Hybrid spectral | .097206 | .109237 | .002836 | .012763 |

Initial mean depth-3 loss .793502. Hybrid polar is close to polar with slightly lower observed guards and slightly lower depth-5 loss, but the effect is tiny and realized guard intensities differ. Plain joint-metric and spectral-constrained directions underperform polar. No learning-superiority claim. 16 public roots, one hyperparameter setting, no uncertainty interval or confirmation panel, and a teacher from the same model family. Retain negative results and use matched guard intensities on fresh roots.

## Verification

`node experiments/hybrid_metric.js` prints all per-root rows. The exact source was run in a JavaScript V8 tool environment; 7,794 assertions passed, including 960 spectral feasibility/gap assertions, unitary norm checks, sampled metric PSD checks, descent checks, polar orthogonality, finite endpoint guards and the measurement-blind fixture. All 3,360 steps were accepted after backtracking; no rejected final update or zero direction. These are numerical checks, not a Lean proof or interval arithmetic certification. The stored receipt is public synthetic data only. No GPU, TPU, QPU or Colab allocation.

## Next candidate: selective evidence Muon

Use the existing Prime Nesterov moment as the main direction. Produce a small fixed library of plain polar, hybrid polar, metric-prox, residual-preserving span directions and zero. Bound approximation error of the metric in the span via independent probes, then choose a candidate only from independent evidence. For a quantum channel output, use observed measurement differences plus an independently justified state-distance bound, or abstain when coherent drift is unobservable. Cost-aware minimax sampling from ATG-18 is a possible evidence allocator, but the full confidence margin and hardware costs must be included.

For depth-specific gradients G_k, a further robust local objective is max_D min_k <G_k,D> - epsilon||D||_* - (d^T H d)/2 subject to ||D||op<=1. This is a concave maximization over a convex domain; use simplex dual weights over depths and record a primal-dual gap. Derive a cheap separable surrogate, compare its direction to the dense solution, and do not discard the gradient residual. Combine with fixed-library certificate compilation from ATG-19–25 where the input domain and endpoint rules can be bounded.

The design choices of toy architecture, seed panel, metric weighting, budgets, finite differences, and solver thresholds were made for this initial pilot. They are not validated settings for DataGoblin or physical quantum devices.
