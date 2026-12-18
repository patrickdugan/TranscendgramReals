# ATG-27: moving-reference count-policy control

2026-12-15. Status: MOVING_REFERENCE_CPU_REFERENCE_PASS; EXACT_CONSTRAINT_REPLAY_PASS; RAW_SCORE_TIES_EMPIRICAL; NO_PRODUCTION_PROMOTION.

Parent 72b8d34551ad2f51885f610c20e24db07bf24afb. Implements the registered ATG-27 protocol in TranscendgramReals. No destination AGENTS.md exists at the parent. Scope is a synthetic contextual bandit on CPU. The imported ATG-01–26 evidence remains historical.

## Contract and exact arithmetic

Use H=32, Q=256, and a piecewise constant executed binary policy p(s) on the nearest-grid state k/32 (ties to even). The initial action-one count is 128 at every represented state. Each round proposes the 25 pairs of positive dyadic odds multipliers from {3/4,7/8,1,9/8,5/4} squared, with one multiplier applied at k<=16 and one at k>16. Given the old action-one count a and odds multiplier m/n, the new unrounded quota is Q*a*m/(a*m+(Q-a)*n). Use exact quotient and remainder rounding; half-count ties go to action zero, as in largest-remainder apportionment with index order. The old and new rows must have strictly positive counts.

For old and new counts a,b, the Renyi-2 ratio equals

    a^2/(Q*b)+(Q-a)^2/(Q*(Q-b))
      = 1+(a-b)^2/(b*(Q-b)).

Consequently the exact step guard for ratio <=33/32 is 32*(a-b)^2 <= b*(Q-b). This is a sufficient bound on KL(old||new) by log(33/32), not an exact KL-budget test. The auxiliary action-indicator gain constraint is symmetric:

    |b-a|/Q <= C(s),    C(s)=27/512+64*(s-13/128)^2.

Each cell closure has its minimum at the projection of 13/128 onto that interval. The complete continuum constraint reduces to a precomputed integer threshold floor(Q*min C) for each cell. Both adjacent closures are checked; the exact inequality holds independently of tie convention. This is an elementary quadratic special case of the broader polynomial certificate framework, not a call to the general ATG-25 verifier.

For delta_j=max_k |b_j(k)-a_j(k)|, require sum_j delta_j<=64. Since binary TV equals absolute probability difference, the triangle inequality guarantees

    sup_s TV(p_final(s),p_initial(s)) <= sum_j delta_j/Q <= 1/4.

For the particular initial p=1/2, the endpoint KL(old initial||final) is therefore at most (log(4/3))/2 = 0.1438410362 nats. A sum of per-step KL divergences is not a general endpoint bound: seed 2700, favor1, N=1024, exact empirical arm ends at maximum TV .25 and maximum endpoint KL .1438410, while the sum of the per-step maximum actual KL values is only .0277392 (ratio 5.1855). These reported KL values are FP64 diagnostic evaluations; the TV budget is exact.

The candidate generator uses bounded NumPy int64 calculations on the fixed Q and multiplier family. Each selected update is reconstructed by a separate Fraction odds oracle, audited for exact ratio, continuum auxiliary constraint and cumulative path cost, and recorded with hashes of the old/new count tables, parent receipt, and contract constants. Replay rebuilds the entire chain from the initial table, including identity or rounded no-op steps. A refuted grid step produces an interior rational witness; the grid experiment deliberately continues counterfactually after violations. Receipt replay records whether a chain is valid and counts violations; successful replay of a refutation does not confer feasibility. The implementation is a research reference on trusted input and does not include signatures, an external trust anchor, a hardened receipt parser or a separately formalized checker. The certificate commits to mathematical table transitions; it does not certify evidence collection or reward-based selection. This study uses Python and NumPy only; no native C plan or accelerator is invoked.

## Sampled selection

Contexts iid uniform on the 33 represented grid points. The simulator generates Bernoulli rewards from affine functions using public seed 2700–2711. Cross regime: r0(s)=a+(b-a)s, r1(s)=b+(a-b)s with a uniform in [.65,.9], b in [.1,.35]. Favor1 regime: endpoints of r0 independently uniform in [.1,.35], endpoints of r1 in [.65,.9]. Fresh samples each round, common random-number arrays across arms at a given seed/budget. Current candidate family is frozen before drawing that round's actions/rewards. Behavior action-one probability is b_s=.5 p_s+.25, a fixed half-uniform mixture of the reference and exploratory policy (the binary displacement envelope is symmetric when nonzero). Selection uses only sampled context/action/reward; the simulator and evaluator share a process and the reward table is not isolated as a protected dataset.

For candidate q, let d=q-p be action-one probability difference. Use X=(Y-.5)*d/b_s on action one and X=-(Y-.5)*d/(1-b_s) on action zero. Its expected value is the finite-context mean reward difference. V=.25 E_s[d^2/(b_s(1-b_s))] bounds the unconditional second moment; B=max_s(max(|d|/b_s,|d|/(1-b_s))) bounds the absolute sample. Conditional on the previous history and the fixed proposal panel, the simultaneous Bernstein lower bound is mean(X)-sqrt(2Vt/N)-2Bt/(3N), with t=log(25*12/.05). A union bound gives a .05 episode-wide failure budget over the 25 candidates and 12 rounds under ideal conditional iid sampling. This guarantees only mean immediate reward difference on the training context distribution, not held-out monotonicity, trajectory value, or exact finite-precision confidence arithmetic. Sampling and scores use FP64 PRNG calculations.

Four arms use the same candidate family and rollout budget:
- exact: highest sampled mean gain among exactly feasible candidates.
- lcb: highest simultaneous lower confidence bound among exactly feasible candidates; identity has bound zero.
- grid: highest sampled mean gain under a floating point guard at both cell endpoints and represented state (all 65 half-grid lattice points); same positivity and cumulative TV budget. This is a numerical point-coverage control, not a production comparator; exact counterexamples are recorded without veto for diagnostic purposes.
- raw: first-order logit score using d_approx=p(1-p) log(t) for the relevant regional multiplier, with the same exact guard. This is a restricted first-order odds control, not a tuned neural-network optimizer.

All arms compute the complete table panel, both masks, confidence estimates, an exact selected-transition receipt and final replay. Thus measured arm times include the shared qualification and diagnostics; they are not efficient implementations of the isolated baselines. Held-out evaluation uses 64 disjoint quarter-grid states with the same underlying reward functions. The current table moves after selection. These are contextual-bandit episodes, not sequential environments with policy-dependent transition dynamics.

## Executed results

12 public roots, two reward regimes, two sample budgets N in {64,1024} per round, four arms, 12 rounds. 192 arm-episodes, 2304 rounds, 57,600 candidate evaluations and 1,253,376 sampled actions across all arms. Paired seeds and common random uniforms mean the arm-episodes are not independent trials. Every chain replay completed; all 1728 rounds of the three exact-guarded arms pass the complete contract. The grid arm records 51 refuted rounds of 576, all at rational s=13/128. Every trajectory meets the cumulative TV budget. All 2304 conditional LCB panel audits lie below the oracle gains; this is a diagnostic and does not independently verify the confidence theorem.

Mean final held-out gain in percentage points; each cell averages 12 episodes. Refuted rounds count in parentheses.

| N | Regime | Exact empirical | LCB | Grid | Raw |
|---:|---|---:|---:|---:|---:|
|64|Cross|5.0621 (0)|0.0000 (0)|4.9730 (3)|5.0621 (0)|
|64|Favor1|10.1836 (0)|0.6025 (0)|13.1826 (24)|10.1836 (0)|
|1024|Cross|5.8311 (0)|5.8170 (0)|5.8311 (0)|5.8311 (0)|
|1024|Favor1|10.1836 (0)|10.1836 (0)|13.1826 (24)|10.1836 (0)|

In the favor1 regime at both sample budgets, every grid episode makes two refuted steps. For example from p=.5, multiplier 5/4 changes the action-one count by 14; the true bound at s=13/128 allows only 13.5 counts. Each sampled endpoint/center guard is at least 14.5 counts there, allowing that violation. Its larger reward gain is therefore not a qualified gain under the auxiliary contract. In cross at N=64 the grid also violates the constraint on three episodes, and its mean reward is slightly below exact.

Raw and exact empirical choose identical receipt chains in all 48 paired episodes. The proposed nonlinear sampled score has no measured advantage over the first-order score in this fixture. Low-evidence LCB abstains on 284/288 cross/favor1 rounds at N=64, versus 171/288 exact empirical. At N=1024 the LCB and empirical rewards nearly coincide. Much of the abstention at high N is due to the finite path budget: 157/192 arm-episodes exhaust the .25 budget, and a total of 1469/2304 rounds make no change. This makes the experiment principally a qualification of moving-reference trust and evidence handling, with limited discrimination of learning algorithms.

| N | Regime | Exact mean path TV | LCB mean path TV | Grid mean path TV |
|---:|---|---:|---:|---:|
|64|Cross|.246094|0|.245768|
|64|Favor1|.250000|.010417|.250000|
|1024|Cross|.250000|.249023|.250000|
|1024|Favor1|.250000|.250000|.250000|

Sum of per-round held-out expected gains (percentage-point-rounds) for exact/LCB/grid: N=64 cross 51.0836/0/50.1764, favor1 102.8408/4.6280/133.4737; N=1024 cross 58.8668/58.7152/58.8668, favor1 102.8408/102.8408/133.4737. These are sums of expected deployment gains at the checkpoints, not collected episodic return. Mean observed exploration rewards at N=1024 in favor1 are .5453 exact and .5572 grid; the exploratory behavior is outside the acceptance contract.

## Cost and limitations

CPU Python 3.13.5, NumPy 2.3.5, one BLAS/OMP thread. Timings include proposal generation, both guards, sampled reward generation and scoring, exact receipt creation and final chain replay. They exclude any real environment I/O, hardware compilation, model training, or native kernel dispatch, none of which occurs here. Measured mean phase costs per complete 12-round episode across arms in milliseconds:

| N | Proposal | Guard | Sample/score | Receipt | Replay |
|---:|---:|---:|---:|---:|---:|
|64|4.294|1.307|3.565|10.416|13.627|
|1024|4.429|1.733|6.906|11.111|13.733|

Mean full episode elapsed ranges from 29.95–41.11 ms at N=64 and 32.72–51.74 ms at N=1024 across regime/arm combinations. Includes setup and evaluation. Single-host exploratory timing, not a matched native wall-time claim. The full-cell general polynomial verifier and native ATG-26 plan were not replayed in this experiment; the exact quadratic guard specializes the proof. A comparison with general symbolic certification and native execution remains open. No evidence of optimizer superiority or quantum acceleration.

## Reproduction and integrity

From research/dg-atg-rl/atg13:

    OPENBLAS_NUM_THREADS=1 python -m pytest -q moving27.py
    python -m py_compile moving27.py
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python moving27.py

Actual targeted CPU run: 2 test functions passed in 0.55 s. Full panel ran and parsed successfully. Tests cross-check 500 candidate tables against the independent rational oracle on randomized positive count vectors and compare exact guard verdicts, verify the grid counterexample, reject altered receipt status, parent and contract hash, and run short replay for each arm. py_compile passed. Source Git blob 65e193463665d920b031082b368c64d996df0614, SHA256 e65bb1e269836bad438c8d12292591ec4e2ab596728de11e58b724fb89bae642. Connector readback at 98a667b77570f9c23b1e6c02726e7d8e11e4b573 matches the actual local tested blob. Full repository checkout unavailable (git ls-remote: Could not resolve host: github.com); Ruff unavailable (No module named ruff). No fresh full archive replay or CI claim. Generated panel output remains untracked. All fixture constants, seeds, budgets, multiplier grid and selection rules were author-selected and exploratory.

## Next gate

ATG-28 should avoid a saturated global path budget by using explicit prespecified budget schedules, compare guarded scalar/first-order proposals against a continuous constrained numerical optimum and check cost at matched actual TV. More importantly, return to the tensor/quantum-hybrid optimizer question: define a classical low-rank/damped-polar baseline, identify one precise quantum-accessible spectral quantity and charge data preparation, measurements and error propagation. No quantum speedup or Schanuel-dependent optimizer follows from this finite rational experiment.
