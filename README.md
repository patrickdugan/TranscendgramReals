# TranscendgramReals

Research into computable-real optimizer synthesis, tensor geometry, and hybrid classical/quantum learning dynamics. Initial campaign: **TGR-HYBRID-MUON-01**.

The first candidate is a metric-aware spectral update with separate classical Fisher and quantum state geometry. It is an experimental reference, not an optimizer replacement. The initial seven-arm synthetic trial favors ordinary polar updates.

- [Source ledger and research roadmap](research/SOURCES.md)
- [First experiment and mathematical derivation](research/TGR-HYBRID-MUON-01/REPORT.md)
- [Executable CPU reference](experiments/hybrid_metric.js)
- [Deterministic public fixture receipt](research/TGR-HYBRID-MUON-01/receipt.json)

Replay with Node.js: `node experiments/hybrid_metric.js`. The script has no dependencies, credentials, model weights, downloads, or hardware allocations. The receipt is deliberately small and generated from public seeds.

## Fourier sieve

[TGR-FOURIER-SIEVE-01](research/TGR-FOURIER-SIEVE-01/REPORT.md) tests exact cyclotomic loop-mode interventions and lazy commuting phase fusion with a rational error budget. Run `node experiments/fourier_sieve.js`. The favorable circuit depth reduction is synthetic; QPU and real model gates remain open.

## Observable-directed lazy contraction

[TGR-QSIEVE-02](research/TGR-QSIEVE-02/REPORT.md) derives a backward Pauli support sieve and product-state lazy contraction. The generic single-readout panel reduces mean ideal depth 94.25 -> 71.5 after phase fusion. Dense mixing and joint readouts constrain savings. The receipt includes 32 QASM programs with independent primitive-gate replay. Native transpilation and QPU execution are open.

## Trained Fourier loops

[TGR-FOURIER-LOOP-01–03](research/TGR-FOURIER-LOOP-01/REPORT.md) trains small tied-core oscillator models, tests frozen causal Fourier masks and compares off-grid/linear forecasts. Deterministic terminal guards have zero coverage. Independently calibrated selective endpoint forecasts project 48.95% fewer recurrence steps at 0.256% conditional mismatch in a synthetic held-out panel. Real models, physical QPU runs and measured runtime are open.

## Context-conditioned spectral prediction

[TGR-SPECTRAL-JEPA-01](research/TGR-SPECTRAL-JEPA-01/REPORT.md) tests a tied attention core on random pointer graphs. Fixed spectral shortcuts fail the risk gate; a 5.14M parameter run fails task qualification. A task-specific verified transition-table sieve matches 16,384 endpoint queries and measures 1.93x–7.37x CPU speed ratios versus recurrence. Direct symbolic composition is the much faster task oracle. Real model/QPU gates remain open.

## Context-specific semigroups and quantum powers

[TGR-CONTEXT-OPERATOR-02](research/TGR-CONTEXT-OPERATOR-02/REPORT.md) learns compact context-conditioned transitions on graph-identity-disjoint pools; all 98,304 endpoint records match task/core, with an exact rational-chain guard and measured CPU microbenchmarks. [TGR-QPOWER-01](research/TGR-QPOWER-01/REPORT.md) exhaustively certifies a weighted three-qubit reversible gate-family compiler and directly synthesizes learned permutation powers. Native transpilation and QPU validation remain open.

## Reversible latent factors

[TGR-LATENT-FACTOR-01](research/TGR-LATENT-FACTOR-01/REPORT.md) learns an opaque-state instruction interpreter, extracts its finite word dynamics and proves the maximal reversible retraction and minimal eventual observable quotient. 76,800 compiled task answers match, with 35 longer-horizon discrepancies against uninterrupted neural recurrence. The selected observable fits a mean 1.25125-bit factor instead of the four-bit full state. Exact two-bit circuit synthesis is prepared; real transformer and QPU qualification remain open.

## Uncertain-transition reversible sieve

[TGR-RELATION-SIEVE-01](research/TGR-RELATION-SIEVE-01/REPORT.md) proves the universal reversible congruence and minimal eventual observable factor for total finite relations, checks every two-/three-state relation, and tests long-period rational interval fixtures and learned tied-attention transition supports. Safe finite task factors pass every true-edge check; continuous neural recurrence diverges at longer horizons. Native/QPU and sound continuous neural abstraction remain open.

## Computable-real continuous invariant interpreter

[TGR-CREAL-INTERPRETER-01](research/TGR-CREAL-INTERPRETER-01/REPORT.md) implements outward-rounded dyadic interval arithmetic and a bounded exponential/attention reference. Eight small quantized learned clipped cores have 72/72 phase regions verified by two independent proof paths; coupled attention reasoning reduces box work to one per phase. Exact routing is limited to the declared ideal real network and certified regions. [Agent continuation](research/TGR-CREAL-INTERPRETER-01/AGENT_HANDOFF.md) targets actual tied-attention model abstraction and offline native compilation.

## Certified algorithmic information acquisition

[TGR-OMEGA-01](research/TGR-OMEGA-01/REPORT.md) proves finite prefix-mass bounds and compares RCO, QUBO-SA and exact enumeration on 12 CPU fixtures. At matched token and replay budgets, prefix-weighted RCO solved 85.13% of 1,608 held-out symbolic compositions. A primitive-only control solved 85.15%. The mass bound certified five of twelve pairwise solver rankings. Run `python -B experiments/omega.py --check` to verify the [receipt](research/TGR-OMEGA-01/receipt.json).

## Conditional algorithmic probability under distribution shift

[TGR-OMEGA-02](research/TGR-OMEGA-02/REPORT.md) derives [sharp conditional bounds and sequential complementarity tests](research/TGR-OMEGA-02/THEORY.md). On this grammar every prefix optimum also maximizes primitive coverage. The prefix objective narrowed ties in 20 of 24 packs. At TV radius 1/64 the exact uniform-tie comparison retained a 0.946-point advantage on unseen compositions, while the RCO comparison remained unresolved. Verify the finite CPU study with `python -B experiments/omega_shift.py --check`.

## Disjoint optimal curricula

[TGR-OMEGA-03](research/TGR-OMEGA-03/REPORT.md) constructs compositional grammars where the two objectives share no maximizer. [Exact phase boundaries](research/TGR-OMEGA-03/THEORY.md) separate selection from transfer. In one regime every Ω optimum beats every primitive optimum for TV shift below 3/80. Changing only the continuation law reverses the ordering. Check the CPU certificate with `python -B experiments/omega_phase.py --check`.

## Robustness to description language

[TGR-OMEGA-04](research/TGR-OMEGA-04/REPORT.md) tests the same held-out compositions under independent program length changes and deployment shift. A ±1-bit recoding can reverse the 2:1 result even with a unique optimizer. At 8:1 every coupled individual-record comparison retains a strict advantage below TV 3/80. The [sharp bounds](research/TGR-OMEGA-04/THEORY.md) include prefix-code witnesses and task-level probability moves. Verify on CPU with `python -B experiments/omega_language.py --check`.

## Equivalent programs and transfer

[TGR-OMEGA-05](research/TGR-OMEGA-05/REPORT.md) tests additions and deletions of equivalent implementations. One insertion can reverse the original scratch result. For 8:1 individual records under ±1-bit recoding, two count edits can reverse a tied comparison and three can force a unique losing Ω winner. The [proofs](research/TGR-OMEGA-05/THEORY.md) give sharp multiplicity, recoding and TV bounds with explicit prefix codes. Verify on CPU with `python -B experiments/omega_multiplicity.py --check`.

## Multiplicity-invariant semantic prefix mass

[TGR-OMEGA-06](research/TGR-OMEGA-06/REPORT.md) assigns one prefix per verified behavior and shares its full mass across arbitrary unequal-length implementations. The 8:1 prior survives shortest-program deletion and retains a strict coupled lead below TV 3/80 under ±1-bit semantic recoding. The [proofs](research/TGR-OMEGA-06/THEORY.md) give exact transfer curves for every shift radius and explain the dependence on the reference code. Run `python -B experiments/omega_invariant.py --check --radius 1/4` on CPU.

## Reference-robust semantic acquisition

[TGR-OMEGA-07](research/TGR-OMEGA-07/REPORT.md) chooses a semantic prior before the description language and deployment distribution are revealed. It certifies minimax coverage and [sharp transfer bounds](research/TGR-OMEGA-07/THEORY.md) over mixtures of normalized language laws followed by a TV shift. A shared prior attains the deterministic transfer bound on both layouts within each tested family. Broad language uncertainty removes strict dominance. Run `python -B experiments/omega_minimax.py --check --radius 1/4` on CPU.

## Randomized semantic acquisition under partial disclosure

[TGR-OMEGA-08](research/TGR-OMEGA-08/REPORT.md) solves for a randomized Ω selector when the adversary sees a signal about the curriculum draw. With specialist ±1-bit recoding, uniformly omitting one of five macros gives a first tie at TV 3/64 for a hidden draw, 3/80 for two visible records and 1/52 for full disclosure. The [proofs](research/TGR-OMEGA-08/THEORY.md) give sharp bounds for random sample sizes and for channels with bounded common output mass. Check the 63 games and 14 disclosure curves on CPU with `python -B experiments/omega_randomized.py --check`.

## Adversarial information leakage

[TGR-OMEGA-09](research/TGR-OMEGA-09/REPORT.md) lets nature choose the disclosure channel under a mutual-information budget. On specialist ±1 individual records, one bit moves the first tie from TV 3/64 to about 0.03201933. An adversarial channel can reverse a positive guarantee at the information cost of showing two random records. The [proofs](research/TGR-OMEGA-09/THEORY.md) give optimal selectors and sharp transfer bounds for five language families. Run `python -B experiments/omega_leakage.py --check` on CPU.

## Sequential semantic acquisition under adaptive leakage

[TGR-OMEGA-10](research/TGR-OMEGA-10/REPORT.md) certifies minimax selectors over repeated draws with a cumulative bit budget. With one bit over eight rounds at TV 7/200, specialist ±1 transfer changes from −0.00565125 for one reused curriculum to +0.01217671 with fresh draws. The [proofs](research/TGR-OMEGA-10/THEORY.md) establish balanced replay schedules and sharp bounds when distribution shift follows the signal. Run `python -B experiments/omega_adaptive.py --check` on CPU.

## Adaptive refresh after scoring

[TGR-OMEGA-11](research/TGR-OMEGA-11/REPORT.md) shows when a selector can beat balanced replay. Announcing lengths at entry preserves the balanced optimum. Choosing after the controller sees its private score gives a strict gain at interior bit budgets in two unedited families. Five recoded cases reverse a negative guarantee. The [proofs](research/TGR-OMEGA-11/THEORY.md) cover fixed and pooled TV. Run `python -B experiments/omega_refresh.py --check` on CPU.

[TGR-OMEGA-12](research/TGR-OMEGA-12/REPORT.md) limits the controller to one private pass or failure per use. It separates hidden timing from informative feedback and certifies 20 leakage thresholds and 60 minimax intervals under fixed and pooled TV. The [proofs](research/TGR-OMEGA-12/THEORY.md) include a sharp three-use formula and a four-use phase boundary. Run `python -B experiments/omega_noisy.py --check` on CPU.

[TGR-OMEGA-13](research/TGR-OMEGA-13/REPORT.md) generalizes noisy stopping to arbitrary horizons and shows why the four-use cutoff fails to scale with the draw budget. A [2,048,000-token proposal](research/TGR-OMEGA-13/curriculum.v1.json) compares sequential acquisition with frozen and RCO orders on the pinned Distillfall training export. Read the [proofs](research/TGR-OMEGA-13/THEORY.md) and [handoff](research/TGR-OMEGA-13/HANDOFF.md). Run `python -B experiments/tgr13.py --check` without training.

[TGR-OMEGA-14](research/TGR-OMEGA-14/REPORT.md) gives the sharp shared-header limit for normalized Ω and ζ. On Distillfall, a 32-bit prefix nearly eliminates the probability difference while leaving 43,346 supervised tokens reassigned by joint ranks on a family dictionary. See the [proofs](research/TGR-OMEGA-14/THEORY.md). Run `python -B experiments/tgr14.py --check` on CPU.

[TGR-OMEGA-15](research/TGR-OMEGA-15/REPORT.md) solves permutation games for the Distillfall family dictionary. Averaging ζ ranks within lengths gives exactly the Ω midrank control. A legal unrestricted reassignment reverses the observed ζ advantage. See the [proofs](research/TGR-OMEGA-15/THEORY.md) and run `python -B experiments/tgr15.py --check` on CPU.

[TGR-OMEGA-16](research/TGR-OMEGA-16/REPORT.md) derives a sharp calibration threshold for grounded choices within equal-length groups. Development feedback improved early exposure under robust weighting, with a comparable gain from evenly spaced weights. See the [proofs](research/TGR-OMEGA-16/THEORY.md) and run `python -B experiments/tgr16.py --check` on CPU.

[TGR-OMEGA-17](research/TGR-OMEGA-17/REPORT.md) compares decreasing weight sequences at matched total variation. Linear spacing had the strongest guarantee of six tested profiles on both calibrated Distillfall folds. The paired replay could not separate it from ζ. See the [proofs](research/TGR-OMEGA-17/THEORY.md) and run `python -B experiments/tgr17.py --check` on CPU.

[TGR-OMEGA-18](research/TGR-OMEGA-18/REPORT.md) optimizes cumulative weight profiles and searches 81 feasible curricula per fold. The absolute-exposure optimizer improved held-out exposure over ζ and linear. No tested profile guaranteed a win against both across all calibrated completions. See the [proofs](research/TGR-OMEGA-18/THEORY.md) and run `python -B experiments/tgr18.py --check` on CPU.

[TGR-OMEGA-19](research/TGR-OMEGA-19/REPORT.md) solves the randomized curriculum game with shared calibrated labels. Private draws improved both worst-case margins, but no mixture of the 81 schedules guaranteed a tie against ζ and linear. See the [sharp certificates](research/TGR-OMEGA-19/THEORY.md) and run `python -B experiments/tgr19.py --check` on CPU.

[TGR-OMEGA-20](research/TGR-OMEGA-20/REPORT.md) assigns items directly to waves. Both fold-specific schedules attain the global minimax ceiling against ζ and linear, even with fixed replay and lower prompt cost. The report measures displacement on other roots and checks a split-independent control. See the [proofs](research/TGR-OMEGA-20/THEORY.md) and run `python -B experiments/tgr20.py --check` on CPU.

[TGR-OMEGA-21](research/TGR-OMEGA-21/REPORT.md) uses one fold-independent schedule on every available Distillfall task root. It guarantees +2,707 root-checkpoints under pooled class counts and +1,005 with either side unrestricted. See the [sharp count sensitivity bounds](research/TGR-OMEGA-21/THEORY.md) and run `python -B experiments/tgr21.py --check` on CPU.

[TGR-OMEGA-22](research/TGR-OMEGA-22/REPORT.md) closes the deterministic Ω-21 gap at **+3,663 root-checkpoints** on the same support and budgets. The [proof](research/TGR-OMEGA-22/THEORY.md) combines an integer branch certificate with a dynamic program. Run `python -B experiments/tgr22.py --check` on CPU.

[TGR-OMEGA-23](research/TGR-OMEGA-23/REPORT.md) certifies the optimal private lottery at **+3,677.365759 expected root-checkpoints**, 14.365759 above the deterministic optimum. Every draw meets the same budgets. See the [proof](research/TGR-OMEGA-23/THEORY.md) and run `python -B experiments/tgr23.py --check` on CPU.

[TGR-OMEGA-24](research/TGR-OMEGA-24/REPORT.md) measures leakage tolerance of the Ω-23 lottery. Full-draw disclosure breaks even at **21.8576%**. A targeted channel can erase the advantage for under 0.6 bits. See the [channel definitions and proofs](research/TGR-OMEGA-24/THEORY.md) and run `python -B experiments/tgr24.py --check` on CPU.

[TGR-OMEGA-25](research/TGR-OMEGA-25/REPORT.md) narrows Ω-23's unrestricted leakage threshold to **0.3200227477–0.386275350782 bits**. The exact crossing remains open. See the [proof](research/TGR-OMEGA-25/THEORY.md) and run `python -B experiments/tgr25.py --check` on CPU.

[TGR-OMEGA-26](research/TGR-OMEGA-26/REPORT.md) certifies **0.342077008833685–0.384612648216687 bits** for the first tie and proves that Ω-25's nine response patterns cannot attain the unrestricted optimum. See the [proof](research/TGR-OMEGA-26/THEORY.md) and run `python -B experiments/tgr26.py --check` on CPU.

[TGR-OMEGA-27](research/TGR-OMEGA-27/REPORT.md) separates Ω-26's eleven patterns and narrows the crossing to **0.345319706422315–0.384556602303126 bits**. At 0.35 bits, the nine new patterns with up to four mixed-cycle label changes leave a strict advantage. The unrestricted sign remains open. Run `python -B experiments/tgr27.py --check` and `python -B experiments/tgr27_radius.py --check` on CPU.

[TGR-OMEGA-28](research/TGR-OMEGA-28/REPORT.md) resolves the unrestricted 0.35-bit test. Every legal adversary leaves at least **+0.004406418312738** expected credited root-checkpoints over Ω-22 at that budget. The first tie lies in **0.350203427771131–0.384556602303126 bits** per draw. Run `python -B experiments/tgr28.py --check` on CPU.

[TGR-OMEGA-29](research/TGR-OMEGA-29/REPORT.md) narrows the unrestricted first tie to **0.356246800263494–0.384310560032214 bits** and proves a ceiling on template-only moment certificates. The exact threshold remains open. Run `python -B experiments/tgr29.py --check` on CPU.

## Research archive

[ATG-01–26](research/dg-atg-rl) imports all 62 research files from [DataGoblin PR #334](https://github.com/MoralityLabAI/DataGoblin/pull/334), pinned at b9920527c7a4ec60559d5aa9088520792f326c0b. [Provenance manifest](research/dg-atg-rl/IMPORT.json) records matching Git blobs. Historical evidence, including negative results, is preserved unchanged. Imported files retain their original provenance; third-party dependencies retain their own licenses.

| Track | Studies |
|---|---|
| Spectral and recurrent optimizers | ATG-01–12 |
| Certified policy steps and exploration | ATG-13–18 |
| Exponential and algebraic synthesis | ATG-19–20 |
| Integer compilation and exact policy checks | ATG-21–26 |
| Moving-reference control | [ATG-27 results](research/dg-atg-rl/ATG-27-results.md) |
| Spectral damping and quantum-access cost | [ATG-28](research/dg-atg-rl/ATG-28.md), [ATG-29](research/dg-atg-rl/ATG-29.md), [ATG-30](research/dg-atg-rl/ATG-30.md) |
| Checked complete damped-polar directions | [ATG-31](research/dg-atg-rl/ATG-31.md), [ATG-32](research/dg-atg-rl/ATG-32.md), [ATG-33](research/dg-atg-rl/ATG-33.md) |
| Deterministic CPU cascade | [ATG-34](research/dg-atg-rl/ATG-34.md) |
| RTX 3050 qualification preflight (CUDA blocked) | [ATG-35](research/dg-atg-rl/ATG-35.md) |

Schanuel-dependent prime-log equality is conditional. The other certificates use elementary algebra and concentration. No production optimizer or quantum acceleration is qualified. See [ATG-27 protocol](research/dg-atg-rl/ATG-27.md) and [executed results](research/dg-atg-rl/ATG-27-results.md). The moving-reference CPU reference has passed its targeted tests; archive-wide replay and accelerator qualification remain open.
