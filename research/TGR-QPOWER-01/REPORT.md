# TGR-QPOWER-01: weighted exact synthesis of learned cycle powers

Status: EXACT_FINITE_GATE_FAMILY_PASS; IDEAL_DEPTH_REDUCTION_OBSERVED; NATIVE_AND_QPU_UNQUALIFIED.

## Method

Use the eight example permutation tables extracted by the trained row generator in CONTEXT-OPERATOR-02. The task verification makes these exact permutations for the selected graph records. To broaden the circuit study, generate 64 distinct additional pseudorandom permutations on eight basis states, excluding those eight. These generic permutations are mathematical fixtures, not additional model generalization examples.

A permutation f gives U_f|x>=|f(x)>. U_f^k is exactly U_{f^k}, and f^k can be obtained by cycle arithmetic or binary powering. Compile on three qubits using the 12 positive-control X, CX and CCX generators: 3 X, 6 CX, 3 CCX. Assign integer costs 1, 1001 and 6015 respectively, i.e. 1000 times ideal CNOT count plus the total primitive gate count under a fixed CCX decomposition (6 CX and 9 single-qubit gates). Dijkstra on all 8! = 40,320 basis permutations yields an optimal circuit for this scalar objective in this generator family. This is not an optimality proof over arbitrary quantum gates, native routing, or ideal scheduled depth.

Independently verify every directed generator-edge distance inequality and every predecessor equality, with strictly positive costs and d(identity)=0. Telescoping edge inequalities lower-bound all circuit paths, and the predecessor chain realizes the bound. Basis permutation equality checks certify the coherent unitary equality of the logical X/CX/CCX programs because these gates introduce no phase. Numerically verify the standard exact CCX primitive decomposition on all eight basis vectors for each target; max norm error 3.165e-16. Schedule primitives greedily on ideal all-to-all qubits, without cross-gate basis rewrites or native transpilation.

Compare three arms, each using the same weighted-optimal base circuit: repeat k times with adjacent identical self-inverse cancellation; reduce k modulo permutation order, choose the cheaper forward or reversed repetition and cancel identical neighbors; directly synthesize f^k. All 432 case records (72 tables by six horizons) pass permutation equivalence and weighted optimality checks. Direct synthesis can have worse ideal depth than the period-reduced sequence because its objective is weighted gate cost. This occurred in one learned and two generic horizon-4 records.

## Results

Mean ideal primitive CX count and scheduled depth at selected horizons:

| Panel / horizon | CX repeated | CX period-reduced | CX direct | Depth repeated | Depth period-reduced | Depth direct |
|---|---:|---:|---:|---:|---:|---:|
|Learned / 4|51.25|32.375|10.875|88.25|55.375|19.125|
|Learned / 8|102.25|15.875|9.0|175.75|27.75|15.875|
|Learned / 32|408.25|19.625|9.0|700.75|33.5|15.875|
|Generic / 4|55.90625|36.140625|9.875|98.65625|64.203125|17.5|
|Generic / 8|111.40625|20.84375|7.40625|196.28125|36.625|13.03125|
|Generic / 32|444.40625|20.84375|7.375|782.03125|36.640625|13.078125|

For generic horizon 32, mean CX count falls 64.62% and depth 64.31% versus the already period-reduced arm; strict CX improvement in 36/64 cases. Learned horizon 32: 54.14% fewer CX and 52.61% lower depth versus period reduction; strict CX improvement 5/8. Comparison to raw repetition is less informative because periodicity already supplies large gains. At horizon 1 all arms coincide. Direct power may be identity, where costs are zero. No comparison against Qiskit native optimization, quantum Shannon decomposition or architecture-aware synthesis. This is an exact small-system reference, not evidence of exponential quantum speedup; the classical table power is inexpensive.

## QPU preflight

The receipt exports 8 groups of three OpenQASM 2.0 circuits, drawn from favorable learned cases with strict CX reduction over the periodic control. These are post-hoc diagnostic examples, not an unbiased physical qualification sample. They contain the unitary only, no prep or measurement. Freeze a representative panel before any hardware run, including ties, identity and the depth-regression cases. Offline transpile same native target/layout/seeds and optimization levels. Test basis mappings plus coherent superpositions with phase-sensitive verification; basis measurements alone cannot detect relative phase errors. For nonbijective learned tables, account for reversible environment dimension and reset or classical processing; QPOWER only handles permutations. Charge all gates, prep, shots, duration and routing. No physical QPU use or resource approval has occurred.

## Replay

    node experiments/quantum_power.js

The source reads CONTEXT-OPERATOR-02/summary.json. 525,984 checks passed in V8 (principally edge inequalities and predecessor certificates, plus exact permutation replay and numerical decomposition tests). Receipt contains all cost records and selected QASM. The choice of 3-qubit gate family, integer cost and pseudorandom panel is an explicit research design. Exact enumeration scales factorially, so a general compiler would need decomposition/search bounds beyond this reference. No native transpiler or QPU access in this run.
