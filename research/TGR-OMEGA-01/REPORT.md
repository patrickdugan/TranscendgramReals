# TGR-OMEGA-01 — Certified algorithmic information acquisition

**What belongs where.** Use TranscendgramReals for the theorem, exact scores and small-instance checks. For Floodgates, add an offline RCO schedule to [HybridTRMLDT's adapter-training loop](https://github.com/MoralityLabAI/HybridTRMLDT/blob/gym/gsf10-floodgates-20261128/research_gym/benchmarks/floodgates_gym/gym.py#L238-L273). Keep the [FATE-ANNEAL selector](https://github.com/MoralityLabAI/Compactification-Theory/blob/e8229914989c1b22513997d552f4479222c6bf72/experiments/fate-anneal-01/src/rco_selector.py) as the reference for variable token costs.

**Finding.** RCO with prefix weights solved 85.13% of held-out compositions here. A diagnostic rewarding just the eight primitive instructions solved 85.15%. This learner benefits greatly from reusable primitives. The pilot gives little evidence that the full prefix prior adds predictive value over that simple control. No language model or Floodgates adapter was trained.

## Finite mass certificate

Fix a finite prefix-free binary codebook $P$, a deterministic execution schedule per program, a final verifier, and a stable map from verified outputs to semantic classes. Let $C(S)=\bigcup_{i\in S}C_i$ for fixed sets of witnessed classes. Verification finishes within the time charge. A timeout is pending. Only a permanent rejection can remove a program from the pending set without accepting it.

Write $w_p=2^{-|p|}$, $V_T$ for final acceptances by tick $T$, and $U_T$ for programs still pending. Define

$$
\Omega_T(S)=\sum_{p\in V_T}w_p\,\mathbf{1}\{c(p)\in C(S)\},
\qquad \epsilon_T=\sum_{p\in U_T}w_p.
$$

**Theorem.** For fixed $S$, the lower bound increases weakly, the upper bound decreases weakly, and
$\Omega_T(S)\le\Omega_\infty(S)\le\Omega_T(S)+\epsilon_T\le1$.

**Proof.** Each resolved code moves its mass out of $U_T$ and adds either zero or that mass to the lower bound. Each eventual contribution still missing comes from $U_T$. Prefix cylinders are disjoint, so all code mass together is at most one. This also proves the claim for a program that never resolves. Finiteness alone gives no computable deadline for arbitrary programs. This particular interpreter has a seven-tick bound.

**Ranking.** Write $\Delta_T=\Omega_T(A)-\Omega_T(B)$. Each pending program contributes $-w_p$, $0$, or $w_p$ to the unseen difference. Hence $|\Delta_\infty-\Delta_T|\le\epsilon_T$. Certify a strict win only if $\Delta_T>\epsilon_T$, or a strict loss if $\Delta_T<-\epsilon_T$. With codes 0 and 1, one early hit for $A$ and one late hit for $B$ give equality at the threshold followed by a tie. Abstention conveys no equality claim.

**Diminishing returns.** Aggregate all verified spellings of class $c$ into $m_T(c)$. Adding record $i$ contributes exactly $\sum_{c\in C_i\setminus C(S)}m_T(c)$. For $S\subseteq S'$ this sum can only decrease. The proof holds for any fixed nonnegative weights, including the lower utility weights below. A rule requiring two records jointly can violate this assumption. For example, two individually useless instructions may compose to solve a new task. We measure such transfer separately.

[Chaitin's halting probability](https://arxiv.org/abs/math/0611740) motivates the measure. There is no universal machine or estimate of its digits. The score depends on the chosen code. Multiple verified descriptions add mass to one class, whereas repeated examples earn that class once. The shortest description alone does not determine its mass. Following [CB-LOWER-01](https://github.com/MoralityLabAI/Compactification-Theory/blob/feat/cb-lower-01/research/cb_lower_01/THEORY.md), the interface, equivalence relation and access to the reference matter. This experiment proves no neural capacity lower bound.

## Frozen finite problem

- Eight opaque operations permute eight tiles. A full table of eight outputs defines the behavior. The 20 canonical words comprise eight primitives, eight adjacent pairs on a ring and four consecutive triples starting at even indices. Their tables are distinct. The checker computes the reference by reverse substitution.
- Canonical codes use headers `0`, `10`, `110` for one, two and three operations, with three bits per operation. Each word also has a slower spelling `1110` plus an eight-bit index. A deliberately faulty `1111` program reverses an output table and fails verification. The interpreter charges one tick per operation, three extra waits for each alias, and one final tick for verification.
- At $T=4$ the ledger is $545/1024$ verified, $5/1024$ pending, $1/16$ rejected. Total Kraft mass is $307/512$. At tick 7 the verified mass is $275/512$, with no pending programs. Unassigned strings carry no program mass.
- In each of 12 packs (seeds 7100–7111), pair the 20 classes and 12 sampled duplicate witnesses into 16 records of two different tables each. Records 0–3 form a designated replay pool. Select two of those and four of the other twelve. This gives $\binom42\binom{12}4=2970$ feasible choices with **96 output tokens, including 32 replay tokens**. Each output tile costs one token. Replay is a quota on synthetic records, with no pretrained state.
- Prefix weights use the ledger without renormalization. Uniform gives each verified class $1/20$. Stratified gives each word length $1/3$ divided evenly among its classes. Both controls use the same known class universe at tick 4.

### Utility with deterministic bounds

A training-side calibration panel contains 1,024 distinct length-five functions, each with a background library of ten classes. Generation favors ring successors. For class $c$, measure the additional exact solve from giving the learner $c$ versus withholding it while leaving the rest of that library fixed. Correct tables and exhaustive segmentation make each increment zero or one. With $k_c$ gains among the first 1,008 queries,

$$
\ell_c=k_c/1024\le u_c\le h_c=(k_c+16)/1024.
$$

The utility arms maximize the sum of prior weights times $\ell_c$ over covered classes. For prefix mass the completed surrogate $J(S)=\sum_{c\in C(S)}m_\infty(c)u_c$ obeys

$$
\sum_{c\in C(S)}m_T(c)\ell_c\ \le J(S)\le\
\sum_{c\in C(S)}m_T(c)h_c+\epsilon_T.
$$

Each resolved contribution is enclosed termwise, and pending utility is at most one per unit mass. A lower endpoint above another upper endpoint certifies ordering. These simultaneous bounds hold for adaptive selections on this finite panel. They give no population confidence level. The surrogate sums credit for individual classes and can count overlapping benefits. It does not enclose actual held-out accuracy.

### Solvers and evaluation

A class has at most two witnesses by design. Its binary coverage reward is $w x_i$ or $w(x_i+x_j-x_ix_j)$. This is an exact quadratic representation. The compiler rejects a third witness. Use auxiliary variables or a different formulation for larger multiplicities.

- **RCO** specializes [Helcig and Alistarh](https://arxiv.org/abs/2605.00649) and [FATE-ANNEAL](https://github.com/MoralityLabAI/Compactification-Theory/blob/e8229914989c1b22513997d552f4479222c6bf72/experiments/fate-anneal-01/REPORT.md) to equal costs. Use sigmoid logits, project the multilinear gradient tangent to each quota, take an Adam ascent step, retract by bisection and transport the first moment. Round within each block by top-k. This variant omits stochastic straight-through gradients, variable-cost dynamic programming and swap polishing.
- **QUBO-SA** uses Metropolis swaps within a quota block on the same quadratic reward. Feasibility is preserved at every step. Both heuristics score 96 candidates per pack and objective, counting repeats. Equal counts do not imply equal compute.
- **Enumeration** scores all feasible choices. Ties use the lexicographically first record tuple, independent of the test. The audit separately recomputes optima by direct set union. Search uses floats for proposals only. Ranking, objective gaps and certificates use integer or rational arithmetic.

After selection, evaluate every ordered choice of four distinct operations, excluding functions already present in training, calibration or earlier test cases. This leaves 1,608 rules. A dictionary learner sees only selected word-to-table demonstrations. It searches for a segmentation and composes the corresponding tables. A missing decomposition or any wrong tile fails the rule. A second count checks the existence of a complete segmentation. A lookup limited to entire memorized words solves zero.

## Results

Mean percentage of held-out rules solved. Parentheses give the number of packs where the heuristic attained the exact **selection objective**, out of 12. The last column averages uniformly over all objective optima within each pack before averaging packs. Uniform random selection over all feasible choices averages **11.59%**.

| Weights | RCO | QUBO-SA | Exact, first tie | Exact, all ties |
|---|---:|---:|---:|---:|
| Prefix | 85.13 (7) | 68.63 (4) | 86.33 | 85.64 |
| Uniform | 10.58 (12) | 20.73 (12) | 26.61 | 18.02 |
| Stratified | 7.00 (12) | 6.46 (10) | 8.10 | 7.50 |
| Prefix × lower utility | 84.32 (4) | 80.51 (4) | 84.57 | 84.57 |
| Uniform × lower utility | 85.01 (7) | 69.33 (2) | 84.57 | 84.57 |
| Stratified × lower utility | 85.06 (7) | 70.34 (2) | 85.44 | 85.44 |
| Primitive only, post hoc | 85.15 (12) | 65.62 (7) | 85.54 | 84.81 |

**Certificates.** Under prefix weighting the mean covered mass at tick 4 was 0.490194 for RCO, 0.471029 for QUBO-SA and 0.492126 for enumeration. The strict test certified RCO ahead in **4** packs and QUBO-SA ahead in **1**, leaving **7** unresolved. At seed 7101 the RCO lead is $240/4096$ versus $20/4096$ pending. At seed 7100 the QUBO-SA lead is just $15/4096$, so the certificate abstains. Every issued order survived full resolution. The receipt also compares each selection with one deterministic random witness per pack, separate from the exhaustive random mean.

**Interpretation.** Both prefix heuristics beat the uniform feasible mean on held-out rules in every pack. Uniform weighting has hundreds of optimal ties per pack, so its optimizer differences can be entirely due to tie choice. At seed 7106 both prefix heuristics cover the same eventual mass, yet solve 965 and 888 rules. Multiplying by lower utility helped uniform and stratified selection here, with no consistent improvement for prefix weighting. The primitive-only control and tie analysis were added after seeing the primary results. All packs reuse one grammar, one calibration panel and one evaluation panel. These are descriptive comparisons on a favorable symbolic learner.

## Floodgates integration boundary

In [the gym branch](https://github.com/MoralityLabAI/HybridTRMLDT/tree/gym/gsf10-floodgates-20261128/research_gym/benchmarks/floodgates_gym), build a schedule from `adapter_train` only. Define replay membership explicitly. Freeze root IDs, cuts and charged suffix tokens before `fit_adapter`, then replace its draws with the scheduled batches. Filtering a pool while retaining sampling with replacement cannot enforce realized replay exposure. Keep adapter initialization, rank, updates and teacher work matched. Reserve `cal` for draft-length choice and exclude `dev`, `shift` and `trace_train` from selection. Preserve target hashes, greedy parity, verification and rollback. Measure accepted tokens per verification separately from true continuation accuracy and charged work.

The current gym's period-one/two training tasks need a richer rule split to test this transfer claim. Keep [LoopedTransformers](https://github.com/MoralityLabAI/LoopedTransformers/tree/main/papers/floodgates) for provenance and the [DataGoblin snapshot](https://github.com/MoralityLabAI/DataGoblin/tree/master/research/archives/cuda-inference/PR-256/source/training/fg_gpu_04) as historical evidence. No changes to those projects are part of this run.

## Reproduction

From the TGR root with CPython 3.12 and the standard library, run

    python -B experiments/omega.py --check
    python -B -m unittest discover -s experiments -p test_omega.py -v
    python -B experiments/omega.py --write

[Receipt](receipt.json) · [Experiment and audit](../../experiments/omega.py) · [Fixture](../../experiments/omega_fixture.py) · [Selectors](../../experiments/omega_selectors.py) · [Tests](../../experiments/test_omega.py)

`--check` recomputes the feasible optima, intervals, rankings and test results from recorded decisions without importing the optimizers. It shares the fixture and verifies the decisions' consequences. It cannot authenticate which optimizer produced them. `--write` reruns the searches and replaces the local receipt. No network access, accelerator or external data is needed.
