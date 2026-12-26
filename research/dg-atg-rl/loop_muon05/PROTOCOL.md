# ATG-LOOP-MUON-05 · Decision fixed before development and test

**Claim at stake.** Correctly aligned cross-visit curvature should deliver a reproducible, useful reduction in final held-out cross-entropy over two equally adaptive controls. A change of training incumbent would additionally require beating tuned NS5 Muon at equal CPU budget.

**Practical margin.** Require more than **0.01% relative** reduction in loss (one basis point) against every primary comparator. At loss 3.31 this is about 0.000331 absolute, over four times the 04 online margin over NS5. This is a chosen minimum for pursuing the extra estimator complexity on CPU, not a universal threshold or an accelerator forecast. A statistically detectable gain below it is insufficient.

## Fixed task and new regimes

Inherit the 02 synthetic generator, gradients and solver, and 03 CPU accounting from TranscendgramReals at `0ed8d57080716aa31a55bc05d6c70fb3aa0d809a`. Use width 48, four visits h ← tanh(h W + 0.25 x) from h = x, a frozen readout, soft teacher probabilities, terminal cross-entropy, Nesterov momentum 0.9, batch 1,024 and FP64. Train only W. The three previously unused initializations are

- **Alternating** with base −0.90 I.
- **Quarter turn** with base 0.92 times a block diagonal matrix of 24 rotations by π/2.
- **Shear** with base 24 identical upper triangular blocks [[0.65, 0.95], [0, 0.65]].

Conjugate each by the same seeded random orthogonal change of basis, then add Gaussian perturbation at 0.06 / sqrt(48) per entry. The teacher adds independent noise at 0.20 / sqrt(48). Neither the sign of interference nor performance in these regimes is assumed. Sample independent weights and data by root, pairing all regimes and arms within a root. Use only 142000–142001 for smoke tests, 146000–146003 for development and 154000–154023 for fresh test. Stream IDs 100, 903 and 1003 separate training, development validation and test validation. Use 2,048 and 4,096 held-out examples respectively. Validation is generated after all competing trajectories in a cell finish.

## The discriminator

Each adaptive method computes **all three** estimates in the same order on its own current model and discards the two unselected estimates. At a given root and update, use common random indices for 32 complete examples and identical shuffle draws. Split the Nesterov polar into the leading quarter of positive singular modes and remainder. For both directions separately propagate each visit's injection through the rest of the model. Whiten the resulting terminal logit tangent with that example's softmax metric. Let Y_r contain the whitened responses, with two columns for the two bands.

- **Aligned** uses the Gram of the sum over visits.
- **Independent** uses the sum of visit Grams, retaining cross-band entries within each visit.
- **Sham** uses the Gram of the sum after permuting the example rows differently at each visit. Randomly order the 32 examples and draw four distinct cyclic shifts without replacement at every step. Keep both bands and all logits together. Thus no cross-visit pair uses the same example. Each visit Gram and positive semidefiniteness are preserved. Merely permuting visit order would leave the sum unchanged.

Use a single selected Gram, the same tied full-batch gradient slopes, one box solve on [0,0.25]², the same update and the same momentum. No access to the other estimates in choosing rates. Identical estimator work means identical response computations, randomization, reductions and solves per step. Measured times can vary. This deliberately charges aligned for separate propagation as well as both controls. No efficiency claim for a cheaper production implementation follows.

## Tuning and lock

Grant all adaptive arms identical freedom, including **separate tuning per regime** so a mere difference in curvature scale is not rewarded. Each arm tunes multiplier s and tilt h. Solve with linear term multiplied by s × 2^(h u) before clipping, u = min(completed steps / 32, 1). Equivalently divide the selected Gram by that multiplier. Cross s in {0.25, 0.4, 0.625, 1, 1.6, 2.5} with h in {0, −1.5}. For each arm and regime minimize mean final development validation loss at 32 steps across four development roots. Break ties by ascending candidate ID. All 12 choices receive the same 32 steps. Hold the winner fixed across test seeds and endpoints.

Include ordinary NS5 at its own unpadded cost. Use 04's tuned scalar table as its starting curve, log-linearly interpolated by pre-step cycle fraction. Tune the same 12 multipliers and tilts on the new development seeds, cap scalar rates at 0.25 and select at the CPU limit. Freeze all choices before test. The prior table was fitted without these seeds or regimes.

## Evaluation and decision

Run all models on independent paths from paired initial conditions, with corresponding batch indices shared. Interleave active arms in randomized order. Primary endpoints are

1. Exactly 32 matched updates for aligned versus independent and sham. Identical number of processed rows, curvature samples and estimator calls.
2. The last complete step at 640 million Windows thread cycles, aligned versus independent, sham and tuned NS5. This measures training at matched CPU cost. One BLAS thread. Charge the whole step including rate selection, sampling, computation of all three Grams in adaptive arms, gradient, momentum and parameter application. Exclude data and teacher generation, scoring, warm-up and instrumentation. Save the boundary attempt but exclude it from the CPU endpoint. Continue adaptive arms as needed for the separate 32-step endpoint. Require mean CPU utilization at least 97% per arm and at most 2 percentage points spread across arms.

For each of the five comparisons compute (control loss − aligned loss) / control loss per paired cell. Average the three regimes per seed and then the 24 seeds equally. Resample whole seeds 50,000 times (NumPy default_rng seed 950513). Require the Bonferroni one-sided lower percentile at 0.05/5 to exceed 0.0001 for **every** contrast, and each regime's mean gain to be positive for every contrast. Report two-sided marginal 95% intervals too. Require finite, complete measurements and the CPU checks. No test-dependent changes, seed replacement or early stopping. Only a full pass supports advancing a recurrence-specific optimizer. Otherwise retain Muon and bank the geometry. No GPU runs.
