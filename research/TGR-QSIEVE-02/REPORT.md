# TGR-QSIEVE-02: observable-directed lazy contraction

Status: CPU_NUMERICAL_REPLAY_PASS; EXACT_SUPPORT_RULE_DERIVED; NATIVE_TRANSPILE_AND_QPU_UNQUALIFIED.
Parent: d95b45bbd7f0ce3cf23f200eab9a67e3cc9f5e0f. No AGENTS.md at parent. Public synthetic fixtures only. No accelerator, hardware submission or changes to upstream projects.

## 1. Exact backward support rule

For the requested output Pauli O, propagate U^dagger O U backwards rather than constructing every intermediate state. Represent a Hermitian Pauli by binary x,z masks (P=i^popcount(x&z) X^x Z^z). Anticommutation is the symplectic parity. If R=exp(i theta P), then R^dagger Q R=Q when P,Q commute; otherwise

    R^dagger Q R = cos(2 theta) Q - i sin(2 theta) P Q.

When theta=pi*k/1024, both exact trigonometric-zero decisions are integer modular predicates: sin(2 theta)=0 iff k=0 mod 512; cos(2 theta)=0 iff k=256 mod 512. The support of a transformed Pauli sum lies in the union of the transformed supports; cancellation can shrink it but cannot add a term. H swaps local X/Z and flips Y's sign. A gate can be removed exactly for the requested observable set when it commutes with every term in the conservative backward support (or is H on a qubit absent from every support term). Induction from the output proves equality of the observable operators for every input density matrix. This is observable equivalence, not unitary or state equivalence.

The compiler first fuses contiguous diagonal phase blocks using exact integer phases and removes adjacent identical H gates. Its structural-cone control then retains gates whose qubit support intersects the backward cone. The Pauli sieve instead uses anticommutation and exact zero predicates; it does not need numerically computed coefficients. When the union support exceeds 64 terms it keeps the entire earlier prefix. The bound is on the number of active terms before expansion, not a hard memory limit on a single expansion. This fallback preserves correctness and limits further compiler work. An uncapped comparison is included. The sparse numerical evaluator separately propagates signed real coefficients; it is intentionally uncapped for this five-qubit reference. No floating-point small-coefficient threshold is used for compiler deletion.

For product input rho=tensor_q rho_q, contract each surviving Pauli term using

    Tr(rho P) = product_q Tr(rho_q P_q).

The product-state contraction needs no dense input statevector. Entangled input can use a separate tensor contraction backend; this reference uses a dense statevector to check entangled random inputs. In dense mixing the Pauli representation grows exponentially and can cost much more than direct simulation. A future runtime must choose a backend under an actual resource bound.

## 2. Results

Five qubits, 16 roots per family (93000–93015), 40 phase gates plus H gates in each original circuit. Four circuit families: commuting readout (no H on qubit zero), localized readout, generic random two-qubit phases and dense multi-qubit phases. Test a single Z0 readout and joint Z0/X1/Y2 readouts, yielding 128 case records; modes and families share roots and are not 128 independent random trials. Controls include contiguous fusion, the structural backward cone, and random deletion of the same number of logical terms as the capped sieve (not matched native duration or depth). All variants are compared against original statevector expectations for one uniform coherent input, three random complex normalized inputs, and three product inputs for the lazy contraction check. Cost is ideal all-to-all scheduled CNOT-parity/RZ decomposition, excluding preparation and measurement. It is not native-device transpilation.

Mean ideal circuit depth:

| Family | Readouts | Fused | Structural cone | Capped Pauli sieve | Uncapped sieve | Capped fallbacks / 16 |
|---|---|---:|---:|---:|---:|---:|
| Commuting readout | 1 |91.375|88.063|0|0|0|
| Commuting readout | 3 |91.375|91.000|84.063|83.188|16|
| Localized | 1 |64.938|39.500|36.313|36.313|0|
| Localized | 3 |64.938|63.813|61.375|61.375|8|
| Generic | 1 |94.250|90.625|71.500|71.500|14|
| Generic | 3 |94.250|94.188|91.313|90.938|16|
| Dense mixing | 1 |168.188|166.313|155.625|155.625|16|
| Dense mixing | 3 |168.188|168.125|167.125|167.125|16|

Generic single-readout mean depth decreases 24.14% from fused and 21.10% from structural cone. Mean two-qubit count decreases 77.0 -> 55.125 (28.41%) from fused. Generic joint readout decreases only 3.12% from fused depth. Dense joint readout decreases only 0.63%. The zero-depth commuting case is deliberately favorable: every gate commutes with the Z0 readout, and removing all gates destroys no information about that one observable. A coherent X readout provides a counterexample to treating this as a unitary identity.

Maximum numerical observable discrepancy across exact transformations and lazy product-state evaluation was 9.44e-15. All 16 generic single-readout blind deletion controls exceeded 1e-3 error on at least one evaluated input; all 16 localized and dense single-readout blind controls also failed. The commuting readout blind control deletes everything, just as the exact rule does, and passes. Joint blind failures are 15/16, 14/16, 12/16, 13/16 respectively. These are deterministic stress diagnostics, not a statistical estimate of real-model frequency.

The sparse evaluator averaged 54.5 term visits and a peak 3.9375 terms in localized single-readout cases, versus 52,998.19 visits and 1022.94 peak in dense single-readout cases (five qubits allow 1024 Pauli labels, including identity). Thus lazy Pauli contraction is useful for some regimes and unsuitable for others. Product-state contraction averaged 0.979 nonzero contributions for localized single-readout cases, 10.271 generic and 31 dense, over the three fixed product patterns. No wall-clock speedup has been measured.

## 3. QPU-ready export

Receipt includes 32 OpenQASM 2.0 programs: first public root of each family, two product-state preparations (+++++ and 0+i1+, qubit zero first; i denotes +Y), four variants (fused, structural cone, Pauli sieve, blind). Each program measures Z0 in classical bit zero. A second implementation in check_qasm.js parses the emitted primitive subset and simulates its gates; it independently reproduces the expected parity values, including the intentionally wrong blind cases. The zero-circuit example still needs preparation/measurement. Native hardware may optimize the fused baseline further.

Next operator run:
1. Parse exported QASM with a current Qiskit installation and record SDK versions. Offline transpile all 32 circuits to the same basis, then to one fixed available backend target and fixed initial layout for each paired group. Record original, transpiled and two-qubit depths, native gate counts, duration when available, routing and layout. Use the same optimization levels and seed set, with a strong baseline; include any default observable-aware compiler available. Native speed/depth claims require this comparison.
2. Freeze the circuits, observable mapping, backend/calibration snapshot, layout policy and shot budget. Do not submit without separate operator authorization. A first proposed panel is four randomized interleaved blocks of 1024 shots per exported circuit (131,072 total shots, subject to available account limits and explicit approval). Retain raw counts, seeds, failed jobs and calibration metadata. Measure parity from classical bit zero; verify register ordering.
3. For each arm, compare observed expectation to its ideal reference, and paired exact-sieve versus fused expectation errors. Preserve blind control's own ideal value as well as target error. Report uncertainty and corrected intervals over prespecified comparisons. Use independent repeated blocks to inspect drift; no iid claim if drift dominates. At 4096 iid +/-1 outcomes, a union-bound Hoeffding half-width across 32 means at familywise alpha .05 is sqrt(2 log(64/.05)/4096), approximately .059; paired differences require larger bounds. Small hardware effects will be unresolved at this budget. No hardware results yet.
4. Add fresh multi-observable and nonconstructed model-generated circuits. Compare total execution cost including separate measurement groups, state prep and mitigation. Do not treat single-observable savings as full state compression.

## 4. Mechanistic transfer and continuation

For looped networks, replace the output Pauli by a causally tested readout and identify relevant Fourier-mode contributions. A mode may be removed exactly only with an algebraic or structural proof; learned saliency is evidence for a proposed approximation and requires held-out intervention tests and an error bound. The next gate is a trained tied-core model with frozen mode masks, energy-only and sham controls, plus real task performance at matched loops. Build approximate backward propagation with outward-rounded coefficient norms so small anticommuting components can be pruned within a requested observable error budget; prove the telescoping bound. Add matrix-product-state and dense fallback routing for the lazy contraction engine, charging support analysis itself.

## 5. Replay

From repository root:

    node experiments/observable_sieve.js
    node experiments/check_qasm.js

The first source executed in V8 with 848,945 assertions (mostly per-term Hermitian multiplication checks, plus 128 paired cases and sign/commutation fixtures). The second executed with 5,954 assertions covering 32 emitted programs; maximum export discrepancy 2.45e-15 rounded up. These are numerical and exact-integer rule checks, not formal verification in Lean. Node CLI entry points supplied; tests executed by invoking the same functions in a V8 tool environment. Qiskit and Ruff unavailable in container; direct Git transport failed DNS, GitHub connector writes and remote source replay used instead. No native transpilation or physical QPU run. All fixture architecture, gates, cap, seed and proposed shot choices are author selections.
