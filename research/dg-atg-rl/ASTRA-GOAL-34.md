# Astra goal: ATG-34, residual-polynomial Muon and a bounded hybrid feasibility audit

Start from TranscendgramReals commit cc4997df6cfaffb495480c541a1315e4ed01b340 on research/atg-consolidation (draft PR #2).

Pinned report: https://github.com/patrickdugan/TranscendgramReals/blob/cc4997df6cfaffb495480c541a1315e4ed01b340/research/dg-atg-rl/ATG-33.md
Pinned implementation: https://github.com/patrickdugan/TranscendgramReals/blob/cc4997df6cfaffb495480c541a1315e4ed01b340/research/dg-atg-rl/atg13/lowrank33.py

## Objective

Build and independently verify one end-to-end adaptive damped-polar optimizer direction whose dominant spectral components, residual polynomial and damping target can share matrix products. Establish whether it saves complete update cost at a matched mathematical error contract. Favor a rigorous negative result over another expensive sequence of synthetic demos.

The reference target is D(lambda)=X(X^T X+lambda*t I)^(-1/2), with t a positive normalization scale and lambda chosen so ||D||_F^2=r. Preserve an explicit output norm ceiling and relative full-direction error <=5%, and explore a tighter 1% gate. Distinguish this direction from Prime Muon.

## Required work

1. Audit ATG-29/30/31/32/33, including the Sylvester weighted-residual bound, trace-gap identity, normalization, probe independence, finite-precision ledger, and dense fallback. Test adversarial but ordinary numerical cases: near-rank deficiency, tiny positive damping, noninvariant subspaces, repeated eigenvalues, scale and transpose. Fix any flaw before using its certificates. Keep exact-real theorems separate from conditional numerical claims.

2. Derive a projected/residual polynomial approximation on a certified tail spectral interval, with the actual momentum-weighted error in the norm bound. Study a degree 1–8 correction to the ATG-33 constant tail, and a low-memory shared Chebyshev or rational alternative if justified. Include coupling between head and tail; never assume exact invariance. Reuse already-paid products where possible. Use the computable-real machinery only when it adds a real advantage: exact dyadic coefficient synthesis, outward intervals and complete polynomial certificates. State precisely whether any proposed equality decision genuinely requires the conditional Schanuel primitive of ATG-20. Do not assume the conjecture or a claimed proof is verified.

3. Implement a fail-closed cascade choosing a cheap scalar/low-rank route, residual polynomial or ATG-32 broad-spectrum route, and a checked dense alternative. Investigate a checked Gram eigensolve to avoid the slow thin-SVD fallback. Include costs of unsuccessful attempts, certificates, random probes, dtype conversion, allocation, and the final direction. Avoid storing a full polynomial basis unless the memory ledger justifies it.

4. Compare on fresh, predeclared public synthetic roots and rectangular shapes up to the resource cap, including mildly and strongly anisotropic tails, broad spectra, and IID controls. Compare the same mathematical target to dense numerical and checked references. Add the actual pinned Prime v0.12 schedule as a separate cost/norm comparator, not a claim of identical direction. Use repeated, alternating-order timing, independent numerical or exact small-matrix checks, and report both error-bound and true-error distributions. If local momentum traces are explicitly authorized, use a bounded read-only replay without exposing weights or protected data. Otherwise stop at the synthetic CPU/GPU-safe reference. No paid API, Colab, live training, QPU or accelerator allocation without an operator-provided cap and approval.

5. Only after the classical certificate is resolved, spend a bounded secondary pass on one explicit quantum spectral-moment primitive, e.g. purity via a SWAP measurement on two prepared reduced states. Construct and test a tiny CPU circuit simulation; charge dense data loading, fresh preparation, gates, measurements, noise/precision and classical communication. Ask which scalar information genuinely reduces total classical update work. Return a negative resource result if the costs do not justify continuation. A density-matrix oracle or preknown eigenvalues are not a hardware implementation.

## Gates and handoff

- Primary gate: no qualified output exceeds its certified error or norm budget in the independent audit. Any unresolved proof obligation or failed numeric model must cause rejection or downgrade.
- Coverage gate: improve on the constant-tail failures on a fresh rough-tail panel, or provide a reproducible obstruction explaining why the proposed bounded polynomial cannot qualify.
- Cost gate: demonstrate a meaningful end-to-end improvement over a matched same-direction reference, charging all failures and memory. A descriptive 1.2x median is an exploratory target; report uncertainty and preserve the result if it fails.
- Stop after one audited architecture and one bounded revision. Do not expand the research into open-ended optimizer tournaments, conjecture proving or hardware jobs.

Read applicable AGENTS.md before editing. Work on the destination research branch or an explicitly named child research branch. Run focused and available full tests, retain useful negative results, commit and push shareable source, mathematical report and reproduction recipe, verify remote hashes and report the commit-pinned URI, test status and blockers. Update draft PR #2 or open a linked draft when appropriate. Keep secrets, protected model data and generated raw runs out of Git.
