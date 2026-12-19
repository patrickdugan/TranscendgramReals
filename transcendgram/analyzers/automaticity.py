"""Regime 3: Automaticity & Self-Similar Stammering (tau — Thue-Morse / Cobham / Adamczewski-Bugeaud).

All combinatorial diagnostics operate strictly in exact integer and Fraction
arithmetic (zero IEEE-754 log boundary rounding):
1. Exact base-b subword/factor complexity p(n) and exact Fraction p(n)/n witnesses.
2. Exact eventual periodicity detection with explicit search-cap disclosure.
3. Exact Adamczewski-Bugeaud (2007) prefix-stammering witness detection (U_k, V_k, w_k)
   using exact integer cross-multiplication and ``v.bit_length() - 1`` dyadic scales.
4. Exact finite-prefix k-kernel closure and Moore-minimized DFAO state count with
   zero-mismatch full-prefix replay verification and explicit search-cap disclosure.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any

import numpy as np

from transcendgram.adapters import ArtifactBundle
from transcendgram.schema import MetricValue, RegimeResult, RigorTier


def _int_log_floor(n: int, base: int) -> int:
    """Exact largest integer k >= 0 such that base**k <= n (zero float rounding)."""
    if n < 1 or base < 2:
        raise ValueError(f"Expected n >= 1 and base >= 2, got n={n}, base={base}")
    k = 0
    power = 1
    while power * base <= n:
        power *= base
        k += 1
    return k


def _int_log_ceil(n: int, base: int) -> int:
    """Exact smallest integer k >= 0 such that base**k >= n (zero float rounding)."""
    if n < 1 or base < 2:
        raise ValueError(f"Expected n >= 1 and base >= 2, got n={n}, base={base}")
    k = 0
    power = 1
    while power < n:
        power *= base
        k += 1
    return k


def compute_factor_complexity(
    digits: tuple[int, ...],
    base: int,
    max_n: int | None = None,
) -> dict[str, Any]:
    """Compute exact base-b factor complexity p(n) and exact Fraction ratios p(n)/n."""
    n_len = len(digits)
    if n_len == 0:
        return {
            "p_of_n": {},
            "p_over_n_exact": {},
            "p_over_n": {},
            "unsat_n": 0,
            "max_unsat_p_over_n_exact": Fraction(0, 1),
            "max_unsat_p_over_n": 0.0,
            "p_over_n_at_unsat_exact": Fraction(0, 1),
            "p_over_n_at_unsat": 0.0,
            "growth_factor_unsat": 0.0,
        }

    if max_n is None:
        max_n = min(24, max(4, n_len // 16))
    max_n = min(max_n, n_len)

    s = "".join(chr(33 + d) if base <= 94 else chr(256 + d) for d in digits)
    p_of_n: dict[int, int] = {}
    p_over_n_exact: dict[int, Fraction] = {}
    p_over_n: dict[int, float] = {}
    for k in range(1, max_n + 1):
        factors = {s[i : i + k] for i in range(n_len - k + 1)}
        cnt = len(factors)
        p_of_n[k] = cnt
        frac_ratio = Fraction(cnt, k)
        p_over_n_exact[k] = frac_ratio
        p_over_n[k] = float(frac_ratio)

    # Exact integer-power unsaturated horizon: floor(3/4 * floor(log_base(N)))
    log_b_floor = _int_log_floor(max(n_len, 2), base)
    unsat_n = min(max_n, max(4, (3 * log_b_floor) // 4))
    eval_n = min(max_n, max(unsat_n, min(10, max_n)))

    unsat_exact_ratios = [p_over_n_exact[k] for k in range(1, eval_n + 1)]
    max_unsat_exact = max(unsat_exact_ratios) if unsat_exact_ratios else Fraction(0, 1)
    end_exact = p_over_n_exact[eval_n]
    ref_ratio = p_over_n[min(2, eval_n)]
    growth_factor = float(end_exact) / max(ref_ratio, 1e-12)

    return {
        "p_of_n": p_of_n,
        "p_over_n_exact": p_over_n_exact,
        "p_over_n": p_over_n,
        "unsat_n": eval_n,
        "max_unsat_p_over_n_exact": max_unsat_exact,
        "max_unsat_p_over_n": float(max_unsat_exact),
        "p_over_n_at_unsat_exact": end_exact,
        "p_over_n_at_unsat": float(end_exact),
        "growth_factor_unsat": float(growth_factor),
    }


def detect_eventual_periodicity(
    digits: tuple[int, ...],
    max_period: int = 256,
) -> dict[str, Any]:
    """Exact finite-prefix eventual periodicity detector with explicit search-cap flag."""
    n = len(digits)
    if n < 8:
        return {
            "is_periodic": False,
            "preperiod": None,
            "period": None,
            "max_period_checked": 0,
            "period_search_capped": False,
        }

    arr = np.asarray(digits, dtype=np.int32)
    period_lim = min(max_period, n // 4)
    max_pre = n // 4
    for period in range(1, period_lim + 1):
        eq = arr[:-period] == arr[period:]
        mismatches = np.flatnonzero(~eq)
        preperiod = 0 if len(mismatches) == 0 else int(mismatches[-1]) + 1
        if preperiod <= max_pre and (n - preperiod) >= 3 * period:
            return {
                "is_periodic": True,
                "preperiod": preperiod,
                "period": period,
                "max_period_checked": period,
                "period_search_capped": False,
            }
    return {
        "is_periodic": False,
        "preperiod": None,
        "period": None,
        "max_period_checked": period_lim,
        "period_search_capped": bool(period_lim >= max_period and (n // 4) > max_period),
    }


def detect_stammering_witnesses(
    digits: tuple[int, ...],
    base: int,
    *,
    min_exponent: Fraction = Fraction(3, 2),
    max_lead_ratio: Fraction = Fraction(4, 1),
    max_period: int | None = None,
) -> dict[str, Any]:
    """Exact Adamczewski-Bugeaud (2007) prefix-stammering triple detector.

    Uses exact integer cross-multiplication, exact integer-power significance
    thresholds, and exact ``v.bit_length() - 1`` dyadic scales.
    """
    n = len(digits)
    if n < 6:
        return {
            "significant_witnesses": [],
            "top_witnesses": [],
            "all_witness_count": 0,
            "significant_count": 0,
            "max_period_v": 0,
            "max_excess_match": 0,
            "distinct_dyadic_scales": 0,
            "significance_threshold": 0,
        }

    arr = np.asarray(digits, dtype=np.int32)
    # Exact integer significance threshold: ceil(log_base(N)) + 6
    sig_threshold = max(8, _int_log_ceil(max(n, 2), base) + 6)
    v_lim = n // 2 if max_period is None else min(n // 2, max_period)

    lead_num, lead_den = max_lead_ratio.numerator, max_lead_ratio.denominator
    exp_num, exp_den = min_exponent.numerator, min_exponent.denominator
    excess_num = exp_num - exp_den

    all_count = 0
    significant: list[dict[str, Any]] = []
    best_by_scale: dict[int, dict[str, Any]] = {}

    for v in range(1, v_lim + 1):
        eq = arr[:-v] == arr[v:]
        if not np.any(eq):
            continue
        padded = np.empty(len(eq) + 2, dtype=np.int8)
        padded[0] = 0
        padded[1:-1] = eq
        padded[-1] = 0
        diff = np.diff(padded)
        starts = np.flatnonzero(diff == 1)
        ends = np.flatnonzero(diff == -1)

        for u_np, end_np in zip(starts, ends):
            u = int(u_np)
            m = int(end_np - u_np)
            if u * lead_den > lead_num * v:
                continue
            if m * exp_den < excess_num * v:
                continue
            all_count += 1
            if m >= sig_threshold:
                w_frac = Fraction(v + m, v)
                lead_frac = Fraction(u, v)
                witness = {
                    "u_len": u,
                    "v_len": v,
                    "excess_match": m,
                    "exponent": w_frac,
                    "exponent_float": float(w_frac),
                    "lead_ratio": lead_frac,
                    "lead_ratio_float": float(lead_frac),
                }
                significant.append(witness)
                # Exact integer dyadic scale floor(log2(v)) == v.bit_length() - 1
                scale = v.bit_length() - 1
                prev = best_by_scale.get(scale)
                if prev is None or (m, w_frac) > (prev["excess_match"], prev["exponent"]):
                    best_by_scale[scale] = witness

    significant.sort(key=lambda w: (w["excess_match"], w["v_len"]), reverse=True)
    scale_representatives = [best_by_scale[s] for s in sorted(best_by_scale.keys())]
    max_v = max((w["v_len"] for w in significant), default=0)
    max_m = max((w["excess_match"] for w in significant), default=0)

    return {
        "significant_witnesses": scale_representatives[:16],
        "top_witnesses": significant[:10],
        "all_witness_count": all_count,
        "significant_count": len(significant),
        "max_period_v": max_v,
        "max_excess_match": max_m,
        "distinct_dyadic_scales": len(best_by_scale),
        "significance_threshold": sig_threshold,
    }


def _minimize_dfao(
    transitions: list[list[int]],
    outputs: list[int],
    k: int,
) -> tuple[list[list[int]], list[int], int]:
    """Exact Moore partition-refinement minimization of a deterministic finite automaton with output."""
    n_states = len(outputs)
    if n_states <= 1:
        return transitions, outputs, 0

    unique_outs = sorted(set(outputs))
    out_to_cls = {o: idx for idx, o in enumerate(unique_outs)}
    classes = [out_to_cls[o] for o in outputs]

    while True:
        sig_map: dict[tuple[int, ...], int] = {}
        new_classes: list[int] = []
        for q in range(n_states):
            sig = (classes[q],) + tuple(classes[transitions[q][d]] for d in range(k))
            if sig not in sig_map:
                sig_map[sig] = len(sig_map)
            new_classes.append(sig_map[sig])
        if new_classes == classes:
            break
        classes = new_classes

    old_to_new: dict[int, int] = {}
    queue = [classes[0]]
    old_to_new[classes[0]] = 0
    cls_rep: dict[int, int] = {}
    for q, c in enumerate(classes):
        if c not in cls_rep:
            cls_rep[c] = q

    min_trans: list[list[int]] = []
    min_outs: list[int] = []
    idx = 0
    while idx < len(queue):
        c = queue[idx]
        idx += 1
        rep = cls_rep[c]
        min_outs.append(outputs[rep])
        row: list[int] = []
        for d in range(k):
            nxt_c = classes[transitions[rep][d]]
            if nxt_c not in old_to_new:
                old_to_new[nxt_c] = len(old_to_new)
                queue.append(nxt_c)
            row.append(old_to_new[nxt_c])
        min_trans.append(row)

    return min_trans, min_outs, 0


def _replay_lsd_dfao(
    transitions: list[list[int]],
    outputs: list[int],
    k: int,
    length: int,
) -> list[int]:
    """Generate a sequence of given length from an LSD base-k DFAO."""
    result = [0] * length
    for m in range(length):
        state = 0
        val = m
        while val > 0:
            val, d = divmod(val, k)
            state = transitions[state][d]
        result[m] = outputs[state]
    return result


def compute_k_kernel_dfao(
    digits: tuple[int, ...],
    k: int = 2,
    *,
    max_states: int = 32,
    min_overlap: int | None = None,
) -> dict[str, Any]:
    """Attempt exact finite-prefix k-kernel closure and Moore-minimized DFAO verification.

    Returns ``dfao_collapsed = True`` ONLY when the closed automaton replays
    100% of the supplied prefix ``digits[0..N-1]`` with 0 mismatches, and records
    ``dfao_search_capped = True`` whenever the state cap ``max_states`` is reached.
    """
    n = len(digits)
    if min_overlap is None:
        min_overlap = min(32, max(16, n // 64))
    if n < 2 * min_overlap:
        return {
            "k": k,
            "dfao_collapsed": False,
            "dfao_state_count": None,
            "kernel_raw_states": None,
            "replay_mismatches": None,
            "dfao_search_capped": False,
            "max_states_cap": max_states,
            "transitions": None,
            "outputs": None,
        }

    state_seqs: list[tuple[int, ...]] = [digits]
    transitions: list[list[int]] = []
    outputs: list[int] = [digits[0]]

    q = 0
    while q < len(state_seqs):
        seq_q = state_seqs[q]
        row: list[int] = []
        for d in range(k):
            child = seq_q[d::k]
            if len(child) < min_overlap:
                return {
                    "k": k,
                    "dfao_collapsed": False,
                    "dfao_state_count": None,
                    "kernel_raw_states": len(state_seqs),
                    "replay_mismatches": None,
                    "dfao_search_capped": False,
                    "max_states_cap": max_states,
                    "transitions": None,
                    "outputs": None,
                }
            matched: int | None = None
            c_len = len(child)
            for idx, existing in enumerate(state_seqs):
                if len(existing) >= c_len and existing[:c_len] == child:
                    matched = idx
                    break
            if matched is not None:
                row.append(matched)
            else:
                if len(state_seqs) >= max_states:
                    return {
                        "k": k,
                        "dfao_collapsed": False,
                        "dfao_state_count": None,
                        "kernel_raw_states": len(state_seqs),
                        "replay_mismatches": None,
                        "dfao_search_capped": True,
                        "max_states_cap": max_states,
                        "transitions": None,
                        "outputs": None,
                    }
                new_id = len(state_seqs)
                state_seqs.append(child)
                outputs.append(child[0])
                row.append(new_id)
        transitions.append(row)
        q += 1

    min_trans, min_outs, _ = _minimize_dfao(transitions, outputs, k)
    replayed = _replay_lsd_dfao(min_trans, min_outs, k, n)
    mismatches = sum(1 for a, b in zip(replayed, digits) if a != b)
    if mismatches != 0:
        return {
            "k": k,
            "dfao_collapsed": False,
            "dfao_state_count": None,
            "kernel_raw_states": len(state_seqs),
            "replay_mismatches": mismatches,
            "dfao_search_capped": False,
            "max_states_cap": max_states,
            "transitions": None,
            "outputs": None,
        }

    return {
        "k": k,
        "dfao_collapsed": True,
        "dfao_state_count": len(min_outs),
        "kernel_raw_states": len(state_seqs),
        "replay_mismatches": 0,
        "dfao_search_capped": False,
        "max_states_cap": max_states,
        "transitions": min_trans,
        "outputs": min_outs,
    }


def analyze_automaticity(bundle: ArtifactBundle) -> RegimeResult:
    """Evaluate Regime 3 (Automaticity & Self-Similar Stammering) on an ArtifactBundle."""
    if bundle.bit_stream is None or len(bundle.bit_stream.digits()) < 8:
        return RegimeResult(
            regime="automaticity",
            canonical_symbol="tau",
            score=None,
            applicable=False,
            rigor_tier=RigorTier.ASYMPTOTIC,
            notes=["Requires a BitStreamAdapter with at least 8 exact base-b digits."],
        )

    digits = bundle.bit_stream.digits()
    base = bundle.bit_stream.base
    n = len(digits)
    notes: list[str] = []

    fc = compute_factor_complexity(digits, base)
    per = detect_eventual_periodicity(digits)
    stam = detect_stammering_witnesses(digits, base)
    dfao = compute_k_kernel_dfao(digits, k=base)

    max_unsat_exact: Fraction = fc["max_unsat_p_over_n_exact"]
    max_unsat_ratio = float(max_unsat_exact)
    linear_cap = max(Fraction(6, 1), Fraction(5 * base, 2))
    is_linear_complexity = max_unsat_exact <= linear_cap
    ab_transcendence_witness = (
        (not per["is_periodic"])
        and stam["significant_count"] >= 2
        and stam["distinct_dyadic_scales"] >= 3
        and stam["max_excess_match"] >= max(32, n // 32)
    )

    if per["is_periodic"]:
        notes.append(
            f"Eventually periodic (preperiod={per['preperiod']}, period={per['period']}); "
            "excluded from Adamczewski-Bugeaud non-periodic transcendence criterion."
        )
    if per["period_search_capped"]:
        notes.append(
            f"Periodicity search reached max_period cap ({per['max_period_checked']}) without detecting a period."
        )
    if dfao["dfao_collapsed"]:
        notes.append(
            f"Finite-prefix {base}-kernel closed with {dfao['dfao_state_count']} minimal DFAO states "
            f"(0/{n} replay mismatches; infinite-sequence automaticity remains ASYMPTOTIC without generator proof)."
        )
    elif dfao["dfao_search_capped"]:
        notes.append(
            f"Finite-prefix {base}-kernel search reached state cap (max_states={dfao['max_states_cap']}) without collapsing."
        )

    metrics: dict[str, MetricValue] = {
        "max_unsat_p_over_n": MetricValue(
            name="max_unsat_p_over_n",
            value=max_unsat_ratio,
            rigor_tier=RigorTier.NUMERICAL_FLOAT64,
            description=f"Float64 summary of max p(n)/n over unsaturated window 1..{fc['unsat_n']} (exact Fraction in witnesses).",
        ),
        "p_over_n_at_unsat_horizon": MetricValue(
            name="p_over_n_at_unsat_horizon",
            value=fc["p_over_n_at_unsat"],
            rigor_tier=RigorTier.NUMERICAL_FLOAT64,
            description=f"Float64 summary of p({fc['unsat_n']}) / {fc['unsat_n']} (exact Fraction in witnesses).",
        ),
        "linear_complexity_indicator": MetricValue(
            name="linear_complexity_indicator",
            value=bool(is_linear_complexity),
            rigor_tier=RigorTier.ASYMPTOTIC,
            description="True when exact p(n)/n remains bounded within linear Cobham regime across unsaturated window.",
        ),
        "is_eventually_periodic": MetricValue(
            name="is_eventually_periodic",
            value=bool(per["is_periodic"]),
            rigor_tier=RigorTier.EXACT,
            description="Exact eventual periodicity check within search bound on the supplied finite prefix.",
        ),
        "stammering_significant_count": MetricValue(
            name="stammering_significant_count",
            value=int(stam["significant_count"]),
            rigor_tier=RigorTier.EXACT,
            description="Exact count of prefix-stammering triples (U, V, w) exceeding integer significance threshold.",
        ),
        "stammering_distinct_dyadic_scales": MetricValue(
            name="stammering_distinct_dyadic_scales",
            value=int(stam["distinct_dyadic_scales"]),
            rigor_tier=RigorTier.EXACT,
            description="Exact count of distinct dyadic scales (v.bit_length() - 1) exhibiting significant prefix stammering.",
        ),
        "stammering_max_excess_match": MetricValue(
            name="stammering_max_excess_match",
            value=int(stam["max_excess_match"]),
            rigor_tier=RigorTier.EXACT,
            unit="digits",
            description="Maximum exact repeat excess (w_k - 1)|V_k| among valid prefix-stammering witnesses.",
        ),
        "adamczewski_bugeaud_witness_found": MetricValue(
            name="adamczewski_bugeaud_witness_found",
            value=bool(ab_transcendence_witness),
            rigor_tier=RigorTier.ASYMPTOTIC,
            description="True when non-periodic multi-scale prefix stammering satisfies finite-prefix AB-2007 structure.",
        ),
        "dfao_collapsed": MetricValue(
            name="dfao_collapsed",
            value=bool(dfao["dfao_collapsed"]),
            rigor_tier=RigorTier.EXACT,
            description=f"True iff finite-prefix {base}-kernel closed and replayed all {n} symbols with 0 mismatches.",
        ),
        "dfao_state_count": MetricValue(
            name="dfao_state_count",
            value=dfao["dfao_state_count"],
            rigor_tier=RigorTier.EXACT,
            unit="states",
            description="Exact minimal LSD DFAO state count on verified finite-prefix replay (None if uncollapsed).",
        ),
    }

    witnesses: dict[str, Any] = {
        "p_of_n": {str(k): v for k, v in fc["p_of_n"].items()},
        "p_over_n_exact": {str(k): v for k, v in fc["p_over_n_exact"].items()},
        "p_over_n": {str(k): round(v, 4) for k, v in fc["p_over_n"].items()},
        "periodicity": per,
        "period_search_capped": bool(per["period_search_capped"]),
        "dfao_search_capped": bool(dfao["dfao_search_capped"]),
        "stammering_tuples": [
            {
                "u_len": w["u_len"],
                "v_len": w["v_len"],
                "w": w["exponent"],
                "lead_ratio": w["lead_ratio"],
                "excess_match": w["excess_match"],
            }
            for w in stam["significant_witnesses"]
        ],
        "dfao": {
            "base_k": dfao["k"],
            "collapsed": dfao["dfao_collapsed"],
            "state_count": dfao["dfao_state_count"],
            "search_capped": dfao["dfao_search_capped"],
            "transitions": dfao["transitions"],
            "outputs": dfao["outputs"],
        },
    }

    linearity_score = 1.0 / (1.0 + max(0.0, (max_unsat_ratio - 3.5) / 5.0))
    stammer_scale_score = min(1.0, stam["distinct_dyadic_scales"] / 5.0)
    stammer_len_score = min(1.0, stam["max_excess_match"] / max(64.0, n / 8.0))
    dfao_score = 1.0 if dfao["dfao_collapsed"] else 0.0

    if per["is_periodic"]:
        score = 0.30 * linearity_score + 0.10 * dfao_score
    else:
        score = (
            0.35 * dfao_score
            + 0.30 * linearity_score
            + 0.20 * stammer_scale_score
            + 0.15 * stammer_len_score
        )

    # Composite heuristic axis score is always ASYMPTOTIC (never EXACT)
    return RegimeResult(
        regime="automaticity",
        canonical_symbol="tau",
        score=score,
        applicable=True,
        rigor_tier=RigorTier.ASYMPTOTIC,
        metrics=metrics,
        witnesses=witnesses,
        notes=notes,
    )
