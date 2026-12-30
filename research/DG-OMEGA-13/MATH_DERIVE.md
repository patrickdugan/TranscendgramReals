# DG-OMEGA-13 · Math analysis: how the Ω curriculum controller is supposed to work, and where it is not yet derived

Grounding: TGR-OMEGA-13 THEORY.md §§1–5 (worktree `research/TGR-OMEGA-13/THEORY.md`), the controller
`experiments/tgr13_controller.py`, the DF-OMEGA-01 omega certificate (`EMPIRICAL_PROXY only`,
`universal_omega_claimed=false`), and the NB43-OMEGA-ZETA-03 transfer evidence.

## The three-level claim, restated precisely

**Level 1 — algorithmic probability becomes curriculum utility.** For a finite verified prefix-free program
dictionary, Ω(S) = Σ 2^{-α} over covered programs with description lengths α. The claim: a training example that
enables multiple useful compositions can acquire more probability mass than a redundant example of a basic primitive,
and this ordering is provable for optimal selection (TGR-OMEGA-01..03 phase boundaries). Caveat carried in the receipt:
Ω is encoder-relative; a recoding constant c_U can reorder nearby classes without reflecting true universal mass
(`omega_certificate.json` guardrails). So Level 1 is a *surrogate* utility, not Chaitin's Ω.

**Level 2 — robustify the prior.** Raw description mass is brittle: equivalent programs, coding conventions, shared
headers can distort or collapse it; in Nanbeige's corpus two classes captured almost all untempered Ω mass. TGR-13
replaces probabilities by bounded Ω/ζ **ranks**, taking the minimum of the two family ranks (`robust_rank()` in the
controller: worse rank across both reference families, min over the two). THEORY §1 justifies the surrounding boxes:
ratio r_p ∈ [a,b], D=b/a, event bounds s/(s+D(1-s)) ≤ Q(E) ≤ Ds/(1-s+Ds), TV ≤ (√D−1)/(√D+1), universal supremum
3−2√2 when D<2. §1's multiplicity and combined-envelope results say when class means can move; the receipt uses a
class-weight factor box [1/2,2] as sensitivity.

**Level 3 — feedback loop.** Skill s with p successes from n verified attempts gets Laplace deficit d_s=(n−p+1)/(n+2)
(neutral 1/2 unmeasured). The controller score per candidate per wave:
(1+2d+v/2+(a+b)/4+r/4)(1+4/(1+n)) — deficit × verified-credit v × novelty (new root a, new rewrite b) × bounded
class rank r/4 × crowding discount 4/(1+n) where n counts previous selections plus higher-priority same-class
candidates in the wave. Floors fill first with reserve; an integer subset-sum (`exact_tail`) closes each purse exactly;
a stable digest order interleaves each wave. THEORY §§3–5 say when timing/refresh/feedback can help at all (private
draws, divisible horizons, hidden short blocks) and §§2 gives the compound-vs-anchor minimax that justifies spending on
compound when the need interval straddles 1/2.

## What is derived vs what is assumed

Derived (CPU, exact rational enclosures, replayable): §§1–5 box/TV/minimax/recursion/Cesàro statements with numeric
witnesses; the five-step synthetic experiment worst-case rates; phase boundaries in OMEGA-01..12.

Assumed, not derived: (i) that verified-coverage Ω mass *transfers* to neural compound capability at matched exposure —
the transfer evidence is comparative arms with priors *and* selection coupled; (ii) that min(Ω,ζ)-rank beats either prior
alone on the real corpus — the two-class collapse motivated it but no arm isolates rank-choice at fixed selection;
(iii) that deficit feedback adds value beyond frozen deficits at identical exposure with floors held fixed — ZETA-03's
adaptive-vs-frozen delta (+2.78 pp PRIM, +0.48 pp COMP) is one draw with protected floors active in both arms, so the
feedback increment is confounded with floor interaction; (iv) the crowding term 4/(1+n) and novelty weights are policy
choices with no minimax certificate on the ledger (the handoff says exactly this: "practical policy choices, with no
claim of solving the full minimax game on the ledger").

## A new experiment to derive it — OMEGA-DERIVE-01 (mechanism isolation, pre-banked predictions)

Same harness as NB43-OMEGA-ZETA-03 Phase 2 (frozen Nanbeige4.3-3B base, signed 2.51M EBR graft, CE-only, 4 waves x
300k supervised tokens, 40% replay, protected floors), one factor changed at a time, identical exposure, fresh
root-disjoint eval families, sealed panels untouched, local GPU only when free, no paid compute.

Arm set (all frozen-deficit feedback, floors identical, same seed schedule):
- A `minrank` (incumbent recipe: min(Ω,ζ) rank, r/4 bounded) — replication control.
- B `omega-rank-only`, C `zeta-rank-only`: same selector code, prior switched to single family rank.
- D `shuffle-rank`: rank labels permuted under a pinned seed at wave 0 only — negative control for "any structured prior".
- E `uniform-prior`: ranks equalized (r/4 = const) — the "no semantic prior" floor.

Predictions banked before each wave (derived, not fitted):
P1 (from §1 combined envelope + two-class collapse): A ≥ max(B,C) on compound macro; B and C each collapse toward
primitive-only on the classes that dominated untempered mass; D ≈ E on compound (structured-prior null).
P2 (from §2): the compound-vs-anchor need interval straddling 1/2 predicts B beats C exactly on families where the
fixture's p_Ω > 1/2 > p_ζ ordering holds; pre-computed per family from the pinned fixture, banked before wave 1.
P3 (from §4/§5 timing): with feedback frozen, adaptive-vs-frozen gap should be ~0 by construction; any nonzero gap is
floor interaction, so run A′ = A + live feedback as the single feedback arm to measure the increment with floors held
fixed in both A and A′ (isolates assumption (iii)).
P4 calibration arm F `mass-cal`: train nothing; score every pool class by Ω(S) and regress held-out compound solve
rate on Ω-mass share at matched token exposure from arm A's consumed ledger — derives (i) directly or falsifies it.

Success: P1–P4 outcomes with exact paired McNemar, per-arm receipts, negative findings included; no architecture
surgery, no optimizer tournament (one feedback arm only), no transfer claim beyond measured deltas.

## Adjunct theorems being formalized (subagents, lean)

T1 §1 free-box TV supremum 3−2√2 + event bounds; T2 §2 compound-vs-anchor minimax x=1/2; T3 §4 blind recursion
J(n,k) concavity + nondivisible-horizon strict improvement; T4 §5 Cesàro slope θ_J ↓ y_d. Receipts land in
`research/DG-OMEGA-13/formal/` when the workers report.
