# TGR-IRRCOMP-01 · irrcomp: compiler and engines for irrational-number computing

A stdlib-only compiler (`irrcomp.py`) that treats irrational numbers as **lazy certified
towers** over rationals: every irrational (π via Machin with rigorous remainder, e via
partial sums with tail bound, √ via dyadic bisection, algebraic roots via exact rational
bisection, exp via scaled series) answers `bound(bits) -> (lo, hi)` with width ≤ 2^-bits.
Comparisons are certified: decide only on disjoint intervals (ARITH-TENSOR-01 spectral-rank
discipline: honest rank at every cutoff).

## Grounding in this repo's lineage

- **ARITH-TENSOR-01** (hybrid-notebook `research/tensor_geometry/arith_tensor_01`): spectral
  limits on coherent interfaces; certified intervals keep the transmitted rank honest at
  every precision cutoff.
- **TGR-HYBRID-MUON-01**: hybrid metric H = C + βQ + ridge·I mixing classical Fisher C and
  quantum state geometry Q; the annealing engines emit classical (Metropolis SA) and
  quantum-inspired (tunneling-field Γ(u)) arms of the same schedule compiler.
- **TGR-FOURIER-SIEVE-01**: exact cyclotomic loop-mode interventions with a rational error
  budget; reused as the certified-remainder discipline in every series tail.

## What it builds

1. **DSL compiler** (`let NAME = EXPR` over pi, e, sqrt, exp, + - * / ^) → certified Real DAG.
2. **Backends**: `emit_py` (exact rational interval constants), `emit_qasm` (irrational gate
   parameters certified at N bits with printed intervals).
3. **Engines**: `ClassicalSA` Metropolis with certified irrational temperature schedules;
   `QuantumTunnelingWalk` quantum-inspired tunneling with certified irrational Γ(u)
   schedules (Γ→0 classical limit).
4. **Quantum/ML use**: irrational rotation parameters for circuits (QASM target), certified
   schedule constants for annealing runs; toy Ising demos reach ground state.

## Run

```sh
python test_irrcomp.py     # 9 tests
python irrcomp.py          # demo: certified constants, SA + tunneling on toy Ising, QASM emit
```

Limitations: Exp series certified for nonnegative arguments (positive schedules); interval
widths widen once when series slack exceeds the request; engines are toy-scale CPU demos,
not hardware or QPU results.

## Ramanujan-Selberg arm (TGR-RAMANUJAN-COVER-01)

Certified `ramanujan_rho(d) = 2*sqrt(d-1)` temperedness bound, `paley_eig(q) = (sqrt(q)+1)/2` Gauss-sum closed form, exact Selberg 1/4 threshold, and the `d^2-4(d-1)=(d-2)^2` gap identity check as certified intervals (Lean 4.35 formal pass lineage; CPU only).

## Ramanujan tunneling ceiling

`ramanujan_tunnel_schedule(d, tau)` sets the tunneling field ceiling Gamma0 to the certified Ramanujan radius `rho(d) = 2*sqrt(d-1)` with certified irrational decay; the walk engine consumes it directly.

## Certified zeta arm (Omega lineage)

`ZETA3` Apéry certified tower (partial sums + rigorous integral tail), `zeta2_cert()` = π²/6 from the certified Machin tower, and `zeta_ceiling_schedule(which, tau)` anchoring tunneling ceilings at certified ζ(2)/ζ(3) with certified irrational decay — the ζ references the TGR-OMEGA-14..21 schedules compare against become certified schedule anchors.

## Fold-independent scheduler port (Omega-21 pattern)

`irrcomp_sched.py` is a synthetic toy port of the omega-21 selector structure (masked rows, family dictionary, neutral planner, deferred-skill bonus, priority + advance bonus, greedy wave assign, credited root-checkpoints vs first-appearance-after-wave-two). CPU toy only, not Distillfall; test_irrcomp_sched.py green.
