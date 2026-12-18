# TGR-FOURIER-LOOP-01–03: trained recurrent mode interventions and selective extrapolation

Status: TRAINED_SYNTHETIC_CPU_PASS; CAUSAL_MODE_DIAGNOSTIC_PASS; DETERMINISTIC_TERMINAL_GUARD_NO_COVERAGE; STATISTICAL_SHORTCUT_SYNTHETIC_PASS; REAL_MODEL_AND_QPU_UNQUALIFIED.
Parent: 6dde42db2ac45b5c2dd93a00e2c0ba0eeb2253ba. No AGENTS.md at parent. Public deterministic synthetic research; no accelerator, external model, upstream mutation, hardware submission or private inputs.

## 1. Trained shared-core model (LOOP-01)

Eight independent model initializations (four per task family), with an 8-dimensional autonomous recurrent state and three linear output coordinates:

    h_(t+1) = tanh(W h_t), y_t = R h_t.

W and R are learned, 88 parameters, no bias. Input initializes two phase pairs: a strong auxiliary oscillator and a weaker task oscillator. The first readout regresses the normalized weak oscillator; the two auxiliary readouts regress the strong oscillator. Classification is the sign of the first readout. The periodic teacher rotates strong and weak pairs by pi/2 and pi/4 per step. Detuned teachers use 1.32 and .59 radians. Initial W is random plus .7 I; R has mild alignment with the input coordinates (no teacher rotation frequencies). Train 220 Adam minibatches of 12 fresh synthetic contexts, using BPTT and supervised loss at all depths, curriculum 4/8/16, gradient clipping and fixed learning rate. This is a small supervised oscillator learner designed to test the method, not a language model, reinforcement learner, or discovery of oscillatory reasoning in natural prompts.

Per model, 48 development contexts select the highest-energy real conjugate DFT group and the group whose removal increases task MSE most. Use an eight-step window h_0,...,h_7, with exact real conjugate grouping of the mathematical Fourier transform evaluated numerically in FP64. Freeze the one-group masks and test on 96 disjoint synthetic contexts. Supervised training includes depths through 16, so forecasts test held-out contexts and reduced execution, not extrapolation to unseen training depth.

All eight models selected frequency index 2 by energy and index 1 by development ablation. Mean held-out full model accuracy over depths 1–16: periodic 97.09%, detuned 97.53%. Intervention on the recorded state is evaluated through the trained linear readout. Removing the group or flipping its sign is an explicit activation intervention; donor-mode transplantation replaces the entire selected conjugate group (including amplitude, not a pure phase swap). These measurements establish readout effects in this constructed task; they do not show how a real transformer uses modes to compute the answer.

Mean held-out prefix task MSE after intervention:

| Family | Original | Causal ablation | Energy ablation | Causal sign flip | Sham sign flip | Donor mode transplant |
|---|---:|---:|---:|---:|---:|---:|
| Periodic |.08061|.51862|.07876|1.39229|.08061|.69121|
| Detuned |.06124|.42183|.07967|1.14872|.20020|.60117|

For forecast horizons 1–8 after observing h_0,...,h_8, periodic one-group causal replay gives 95.77% task accuracy versus 50.00% energy replay and 95.70% full periodic replay. Full recurrent model: 98.44%. Detuned one-group causal replay falls to 44.37% versus 98.21% full recurrence. Periodic replay is just a cache lookup on integer time; the DFT representation does not itself justify extrapolation. Causal selection helps preserve task content, but does not guarantee its future dynamics.

## 2. Off-grid phase and linear surrogate (LOOP-02)

Rerun the same trained model roots and development prefixes; use another disjoint 96 contexts per model for evaluation. Fit one task-logit frequency from a fixed 255-point grid (pi*k/256, k=1,...,255) by least squares on development prefixes; on each test prefix fit bias, cosine and sine coefficients. Compare with a fitted affine scalar AR(2) and full linear hidden-state map A estimated by ridge regression from development transitions only. No future test targets enter the fits. The latter permits a precompiled readout r^T A^j, so a future logit can be predicted directly from h_8 without executing j nonlinear steps. It is an approximate linear surrogate, not a proved Koopman representation. All forecasts use only the prefix; full recurrence is evaluated separately for auditing.

Mean task classification accuracy (%) across future horizons:

| Family | Full recurrence | Persistence | Periodic replay | Causal Fourier | Off-grid phase | AR(2) | Linear map |
|---|---:|---:|---:|---:|---:|---:|---:|
| Periodic |98.079|50.000|95.247|95.703|96.191|97.559|98.242|
| Detuned |97.591|39.746|42.350|43.848|93.620|97.721|97.493|

Mean disagreement of linear map with the full trained model is .4232% in each family. Its MSE is .02067/.01324 versus full .01127/.00979. AR(2) and linear map are strong simpler controls; off-grid phase fixes most of the detuned periodic replay failure, but loses to both. No timing measured. The linear surrogate needs a single H-dimensional dot product per requested horizon after precomputation, whereas actual recurrence uses H^2 matrix terms per step plus tanh. This is an operation-count observation, not measured end-to-end savings.

## 3. Deterministic guard: useful negative result

For autonomous F with global Lipschitz constant L, observed period defect d=h_8-h_0 implies

    ||h_(8+j)-h_j|| <= L^j ||d||.

For the scalar linear readout r, a sufficient error bound for a forecast z_j is

    |r h_(8+j)-z_j| <= |z_j-r h_j| + min(
      ||r||_1 L_inf^j ||d||_inf,
      |r|^T |W|^j |d|,
      ||r||_2 L_2^j ||d||_2).

The second term follows entrywise from the 1-Lipschitz tanh and can precompute the row |r|^T |W|^j offline. Use the upper bound L_2 <= (tr((W^T W)^8))^(1/16), also min with the Frobenius and sqrt(induced 1-norm * induced infinity-norm) bounds. In exact real arithmetic, when |z_j| exceeds the error bound, its sign equals the full model's sign. Implementation evaluates these bounds in FP64 with a numerical slack; not outward-rounded certified arithmetic. Verify observed errors stay inside the bounds in both panels.

Original guard has zero coverage. Tightened guard covers .5208% of periodic forecast points for the linear map, and zero detuned points. **Zero terminal coverage** in either family or for any forecast arm. No observed guarded mismatches. The loose global dynamics bound is a real obstacle: mean induced infinity norm is about 2.95/2.73, mean period defect .220/.571. Even the spectral upper bounds (1.67/1.45) allow amplification. A fast deterministic skip requires more structure, local invariant tubes, interval-certified dynamics or a trained model with a demonstrably stable subspace. Do not promote a point forecast as a proof.

## 4. Selective statistical skip (LOOP-03)

A separate practical route is a conditional-risk guard. Freeze each trained model and all its surrogate fits before drawing calibration contexts. Fix 27 candidate acceptance rules: linear endpoint margin thresholds {0,.1,.2,.3,.4,.5,.6,.75,1}, alone or with agreement of the AR(2) or off-grid phase endpoint sign. The returned shortcut prediction is always the linear-map sign at depth 16 from h_8. A rejected case falls back to full recurrence. Only endpoint classification is qualified; full hidden state and all intermediate logits are not reproduced.

For each fixed rule with n accepted independent calibration contexts and k mismatches to the full model, compute the one-sided Clopper–Pearson upper limit by binomial CDF inversion. Conditional on n, the errors are binomial under iid contexts and a frozen rule. Bonferroni allocate .05/(8*27) per rule across the eight models and 27 candidates, allowing data-dependent selection of the highest-coverage rule whose upper bound is <=.01. Numerical CDF inversion is FP64, with a conservative log-CDF comparison slack and a zero-error closed-form check. This is a population conditional-risk statement under the sampling assumptions, not an individual guarantee or a distribution-free claim under shift.

Calibration: 4,096 contexts per model, 32,768 total, disjoint seeds from training/development/earlier tests. Evaluation: 2,048 new contexts per model, plus 2,048 separate amplitude-shifted contexts (multiply all initial coordinates by 1.6). Deterministic pseudorandom streams simulate sampling; the statistical interpretation requires actual iid sampling. All eight models obtained a selected calibration rule with upper bound <=1%; max selected upper .99557%. No test data used for threshold selection. Selected rules and all candidate counts/bounds are in the receipt.

| Family | Held-out contexts | Accepted | Coverage | Errors among accepted | Conditional mismatch | Mean projected loops (baseline 16) |
|---|---:|---:|---:|---:|---:|---:|
| Periodic |8192|7978|97.39%|26|0.326%|8.209|
| Detuned |8192|8063|98.43%|15|0.186%|8.126|
| Combined |16384|16041|97.91%|41|0.256%|8.167|

Combined projected future loops skipped: 128,328 of 262,144 total baseline recurrence steps (48.95%). Evaluation runs the full recurrence to obtain audit labels even on accepted contexts; loop savings are counterfactual under the frozen policy, no measured runtime speedup. The unguarded linear map has endpoint mismatch .916% periodic and .684% detuned on these normal test panels. With routing, overall mismatch (including exact fallback) is .317% and .183%. Four roots use linear alone, one uses phase agreement, three use AR(2) agreement. Of the linear-alone roots one selects a positive margin; the others use zero.

Shifted test conditional mismatch: .411% periodic (33/8020), .532% detuned (43/8090); unguarded mismatch 1.050% and 1.025%. The shift increases errors, and the iid calibration theorem does not cover it. This particular shift is limited and is not a robust out-of-distribution qualification. Calibration cost includes full teacher execution on 32,768 contexts, plus training and development fitting. Runtime overhead and break-even against ordinary early exit have not been measured.

## 5. Next gate

- Use actual tied-core transformer trajectories (local 5–20M model or existing checkpoint, under operator resource limits). Log layer/loop states and independently justified task readouts; use frozen development masks and held-out task/intervention roots. Include activation patching, phase-only rotation, amplitude-matched shams, AR(2), DMD, learned linear shortcuts and ordinary early exit. Test unseen depths, nonperiodic and variable-length tasks.
- Fit a stable latent subspace with a certified local residual and downstream readout sensitivity bound; use outward-rounded arithmetic for exact numerical claims. For empirical routing, calibrate per task family/model and preserve fallback; record distribution shift and abstention separately. Compare actual matched wall-clock, peak memory, calibration cost and task quality. If no advantage over early exit/linear baselines, retain the negative result.
- On the quantum side, use the causal readout to select the observable set for QSIEVE-02, then compare native compiler plus exact sieve and approximation. The existing 32 QASM panel remains prepared for offline native transpilation. Nothing in this oscillator pilot is a QPU depth result.

## 6. Replay

    node experiments/fourier_loop.js
    node experiments/offgrid_loop.js
    node experiments/selective_loop.js

Receipts: research/TGR-FOURIER-LOOP-{01,02,03}/receipt.json. All sources were executed in a V8 environment. Checks: 39,992 / 46,136 / 216; many are per-context numerical bounds, not separate formal proofs. Training and forecasting are FP64, no Torch, accelerator, Qiskit transpile, or real language-model test. Node entry points supplied; V8 direct invocation used for remote replay. No CI configured. Chosen toy task, model dimension, seed split, training schedule, thresholds, target risk and shift are author-selected; no predeclared real-model effect floor. Initial standalone and off-grid script share duplicated training code; off-grid exports helpers for selective calibration.
