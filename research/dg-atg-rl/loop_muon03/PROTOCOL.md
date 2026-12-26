# ATG-LOOP-MUON-03 · Frozen CPU training protocol

**Question.** Does one constant pair of band rates beat tuned scalar Muon and the unchanged online curvature sketch on final held-out terminal cross-entropy at the same CPU budget? Lower is better. Freeze the rates before touching the 24 evaluation roots. Do not select checkpoints, regimes or arms based on test outcomes.

## Model and pairing

Reuse the model, gradients, update kernels and synthetic generator from ATG-LOOP-MUON-02, commit `759ab1550345cbac619f7ae7cd0646cbdddc976b`. Use the square 48-dimensional tanh core, four tied visits, terminal softmax cross-entropy against a perturbed teacher, and the rotation, positive and mixed regimes. Only the core trains. Use Nesterov momentum 0.9, FP64 and batches of 1,024 fresh examples. Data generation and the readout are identical across methods for a given seed and regime.

Roots 92300–92301 are for timing and smoke checks. Use 93000–93003 for development only and 104000–104023 for the test. Each method starts from its own copy of the same initial core and zero momentum. It advances only its own parameters and momentum with a shared stream of batches at corresponding indices. Randomize regime order and interleave active methods in shuffled order at each step. Keep sketch randomness independent of data and order. Evaluation examples are generated only after training each cell. Training uses stream 100, development validation 903 (2,048 examples) and test validation 1003 (4,096 examples), disjoint by seed and stream. Reuse one validation set across paired arms and checkpoints.

## Development and lock

Use the same training budget per candidate, seed and regime as in the test. Tune each of three families on mean final development validation loss over the 12 cells. Evaluate 12 coarse choices then four refinements around the best coarse candidate per family. Pick the lowest mean among all 16 with ties broken by ascending candidate ID. Save all endpoint scores, candidate definitions, selected rates, source and protocol hashes. Commit this lock locally before test evaluation.

- **Fixed pair.** Split the positive singular modes of the Nesterov matrix into the leading quarter and remainder, rounding up and keeping ties together. A single pair applies at every step, regime and seed, with no schedule decay. With head-to-tail ratio r and nominal RMS scale s, use tail = s / sqrt(0.25 r² + 0.75) and head = r times tail. Cross scales 0.004, 0.008, 0.016, 0.032 with ratios 0.5, 2 and 4. Refine one coordinate at a time by multiplying or dividing it by sqrt(2).
- **Scalar Muon.** Tune exact polar and five-step Newton–Schulz (NS5) separately. Both get 12 geometrically spaced constant rates from 0.002 to 0.06 inclusive and refine by factors 2 raised to −0.30, −0.15, 0.15 and 0.30. The fixed pair and both scalars use no runtime curvature information. NS5 is the FP64 approximate polar from 02.
- **Online sketch.** Carry forward the two-band tied Gauss–Newton update from 02 unchanged, including 32 common sampled examples, current gradient slopes, and box cap 0.25. This arm chooses coefficients afresh from training data each step and has no rate sweep.

## Compute

Limit every trajectory to 640,000,000 Windows QueryThreadCycleTime units on a single BLAS thread, using differences around the full update call. The Windows CPU-time clock jumps in 15.625 ms increments on this host. Record wall time for comparison. Include forward, softmax, backward, momentum, polar construction, every sketch and solve, and weight update. Exclude common data and teacher generation, instrumentation, saving snapshots, validation and offline tuning. Warm up all four kernels on a separate root before each phase.

Retain the last complete step at or below the cap. Measuring the boundary requires one extra attempted step per trajectory. Charge its cost separately, discard the entire result, and keep its measured cost for audit. Record cumulative cuts at 25%, 50% and 100%. Report the common minimum completed step count in each seed/regime cell as a secondary equal-data comparison. No interpolation, best-checkpoint selection or replacement of slow seeds. Flag the run as compute-inconclusive if any arm averages below 97% of the budget or the largest and smallest mean consumed budgets differ by more than 2% of the cap.

## Primary decision

For each comparator, subtract its final held-out loss from the fixed pair's loss, average the three paired differences within each root, then average the 24 roots. Resample whole roots with replacement 30,000 times using NumPy default_rng seed 930413, preserving every pairing and regime. For each of the three contrasts use the upper percentile at 1 − 0.05/3 as a Bonferroni-adjusted one-sided bootstrap bound. The fixed pair passes only if every upper bound is strictly below zero, all cells are complete and finite, and the compute checks pass. Report two-sided marginal 95% intervals as context. Earlier cuts, equal-step results, relative ranks, seed wins and per-regime summaries are descriptive only. No gate on projected gain, training loss or individual intermediate depths. This is a synthetic CPU qualification only.
