"""Regime 3: Automaticity & Self-Similar Stammering (tau — Thue-Morse / Cobham / Adamczewski-Bugeaud).

All diagnostics operate strictly on exact integer digit sequences (zero floating-point
contamination):
1. Exact base-b subword/factor complexity p(n) and unsaturated growth ratio p(n)/n.
2. Exact eventual periodicity detection (required to distinguish rationals from
   non-periodic automatic transcendental witnesses).
3. Exact Adamczewski-Bugeaud (2007) prefix-stammering witness detection (U_k, V_k, w_k)
   with exact Fraction exponents w_k > 1 and bounded lead-in ratios |U_k|/|V_k|.
4. Exact finite-prefix k-kernel closure and Moore-minimized DFAO state count with
   zero-mismatch full-prefix replay verification.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Any

import numpy as np

from transcendgram.adapters import ArtifactBundle
from transcendgram.schema import MetricValue, RegimeResult, RigorTier


def compute_factor_complexity(
    digits: tuple[int, ...],
    base: int,
    max_n: int | None = None,
) -> dict[str, Any]:
    """Compute exact base-b factor complexity p(n) on the supplied finite prefix."""
    n_len = len(digits)
    if n_len == 0:
        return {"p_of_n": {}, "p_over_n": {}, "unsat_n": 0, "max_unsat_p_over_n": 0.0}

    if max_n is None:
        max_n = min(24, max(4, n_len // 16))
    max_n = min(max_n, n_len)

    # Compact string mapping for fast exact hashing of factors
    s = "".join(chr(33 + d) if base <= 94 else chr(256 + d) for d in digits)
    p_of_n: dict[int, int] = {}
    p_over_n: dict[int, float] = {}
    for k in range(1, max_n + 1):
        factors = {s[i : i + k] for i in range(n_len - k + 1)}
        cnt = len(factors)
        p_of_n[k] = cnt
        p_over_n[k] = cnt / float(k)

    # Unsaturated window where full alphabet growth b^k stays well below window capacity N
    unsat_n = min(max_n, max(4, int(math.floor(0.75 * math.log(max(n_len, 2), base)))))
    # Evaluate p(n)/n across [1..unsat_n] AND also check up to min(max_n, unsat_n + 2)
    eval_n = min(max_n, max(unsat_n, min(10, max_n)))
    unsat_ratios = [p_over_n[k] for k in range(1, eval_n + 1)]
    max_unsat_ratio = max(unsat_ratios) if unsat_ratios else 0.0
    end_ratio = p_over_n[eval_n]
    growth_factor = end_ratio / max(p_over_n[min(2, eval_n)], 1e-12)

    return {
        "p_of_n": p_of_n,
        "p_over_n": p_over_n,
        "unsat_n": eval_n,
        "max_unsat_p_over_n": float(max_unsat_ratio),
        "p_over_n_at_unsat": float(end_ratio),
        "growth_factor_unsat": float(growth_factor),
    }


def detect_eventual_periodicity(
    digits: tuple[int, ...],
    max_period: int = 256,
) -> dict[str, Any]:
    """Exact finite-prefix eventual periodicity detector."""
    n = len(digits)
    if n < 8:
        return {"is_periodic": False, "preperiod": None, "period": None}

    arr = np.asarray(digits, dtype=np.int32)
    period_lim = min(max_period, n // 4)
    max_pre = n // 4
    for period in range(1, period_lim + 1):
        eq = arr[:-period] == arr[period:]
        # Find the last mismatch; if all positions >= r match, r is the minimal preperiod
        mismatches = np.flatnonzero(~eq)
        preperiod = 0 if len(mismatches) == 0 else int(mismatches[-1]) + 1
        if preperiod <= max_pre and (n - preperiod) >= 3 * period:
            return {
                "is_periodic": True,
                "preperiod": preperiod,
                "period": period,
            }
    return {"is_periodic": False, "preperiod": None, "period": None}


def detect_stammering_witnesses(
    digits: tuple[int, ...],
    base: int,
    *,
    min_exponent: Fraction = Fraction(3, 2),
    max_lead_ratio: Fraction = Fraction(4, 1),
    max_period: int | None = None,
) -> dict[str, Any]:
    """Exact Adamczewski-Bugeaud (2007) prefix-stammering triple detector.

    Finds exact triples (U, V, w) where U V^w is a prefix of ``digits``,
    w = 1 + m / |V| >= min_exponent, and |U| / |V| <= max_lead_ratio, using
    exact integer cross-multiplication with zero floating-point rounding.
    """
    n = len(digits)
    if n < 6:
        return {
            "significant_witnesses": [],
            "all_witness_count": 0,
            "significant_count": 0,
            "max_period_v": 0,
            "max_excess_match": 0,
            "distinct_dyadic_scales": 0,
            "significance_threshold": 0,
        }

    arr = np.asarray(digits, dtype=np.int32)
    # Significance threshold on excess match m = (w - 1) * |V| to reject random collisions
    sig_threshold = max(8, int(math.ceil(math.log(max(n, 2), base))) + 6)
    v_lim = n // 2 if max_period is None else min(n // 2, max_period)

    lead_num, lead_den = max_lead_ratio.numerator, max_lead_ratio.denominator
    exp_num, exp_den = min_exponent.numerator, min_exponent.denominator
    # w = 1 + m/v >= exp_num/exp_den  <==>  m * exp_den >= (exp_num - exp_den) * v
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
            # Exact integer check: u / v <= max_lead_ratio and 1 + m / v >= min_exponent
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
                scale = int(math.floor(math.log2(v)))
                prev = best_by_scale.get(scale)
                if prev is None or (m, float(w_frac)) > (prev["excess_match"], prev["exponent_float"]):
                    best_by_scale[scale] = witness

    # Sort significant witnesses by descending excess match, then period v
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

    # Initial partition by state output symbol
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

    # Order minimized states canonically by BFS reachability from initial state 0
    old_to_new: dict[int, int] = {}
    queue = [classes[0]]
    old_to_new[classes[0]] = 0
    # Representative old state for each equivalence class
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
    100% of the supplied prefix ``digits[0..N-1]`` with 0 mismatches.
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
            "transitions": None,
            "outputs": None,
        }

    # BFS over k-kernel subsequences s_{e, r}[n] = digits[k^e * n + r]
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
                    "transitions": None,
                    "outputs": None,
                }
            # Match child against existing kernel representatives on full child length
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
                        "transitions": None,
                        "outputs": None,
                    }
                new_id = len(state_seqs)
                state_seqs.append(child)
                outputs.append(child[0])
                row.append(new_id)
        transitions.append(row)
        q += 1

    # Minimize and verify 100% exact replay on all N symbols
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
            "transitions": None,
            "outputs": None,
        }

    return {
        "k": k,
        "dfao_collapsed": True,
        "dfao_state_count": len(min_outs),
        "kernel_raw_states": len(state_seqs),
        "replay_mismatches": 0,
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
            rigor_tier=RigorTier.EXACT,
            notes=["Requires a BitStreamAdapter with at least 8 exact base-b digits."],
        )

    digits = bundle.bit_stream.digits()
    base = bundle.bit_stream.base
    n = len(digits)
    notes: list[str] = []

    # 1. Exact factor complexity p(n)
    fc = compute_factor_complexity(digits, base)
    # 2. Exact eventual periodicity check
    per = detect_eventual_periodicity(digits)
    # 3. Exact Adamczewski-Bugeaud prefix-stammering witnesses
    stam = detect_stammering_witnesses(digits, base)
    # 4. Exact k-kernel / minimal DFAO collapse (primary k = base)
    dfao = compute_k_kernel_dfao(digits, k=base)

    # Classification of factor complexity growth
    max_unsat_ratio = fc["max_unsat_p_over_n"]
    # Cobham linear bound vs superlinear growth
    is_linear_complexity = max_unsat_ratio <= max(6.0, 2.5 * base)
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
    if dfao["dfao_collapsed"]:
        notes.append(
            f"Finite-prefix {base}-kernel closed with {dfao['dfao_state_count']} minimal DFAO states "
            f"(0/{n} replay mismatches; infinite-sequence automaticity remains ASYMPTOTIC without generator proof)."
        )

    metrics: dict[str, MetricValue] = {
        "max_unsat_p_over_n": MetricValue(
            name="max_unsat_p_over_n",
            value=max_unsat_ratio,
            rigor_tier=RigorTier.EXACT,
            description=f"Maximum exact factor complexity ratio p(n)/n over unsaturated window 1..{fc['unsat_n']}.",
        ),
        "p_over_n_at_unsat_horizon": MetricValue(
            name="p_over_n_at_unsat_horizon",
            value=fc["p_over_n_at_unsat"],
            rigor_tier=RigorTier.EXACT,
            description=f"Exact ratio p({fc['unsat_n']}) / {fc['unsat_n']}.",
        ),
        "linear_complexity_indicator": MetricValue(
            name="linear_complexity_indicator",
            value=bool(is_linear_complexity),
            rigor_tier=RigorTier.ASYMPTOTIC,
            description="True when p(n)/n remains bounded within linear Cobham regime across unsaturated window.",
        ),
        "is_eventually_periodic": MetricValue(
            name="is_eventually_periodic",
            value=bool(per["is_periodic"]),
            rigor_tier=RigorTier.EXACT,
            description="Exact eventual periodicity check on the supplied finite prefix.",
        ),
        "stammering_significant_count": MetricValue(
            name="stammering_significant_count",
            value=int(stam["significant_count"]),
            rigor_tier=RigorTier.EXACT,
            description="Number of exact prefix-stammering triples (U, V, w) exceeding random-collision threshold.",
        ),
        "stammering_distinct_dyadic_scales": MetricValue(
            name="stammering_distinct_dyadic_scales",
            value=int(stam["distinct_dyadic_scales"]),
            rigor_tier=RigorTier.EXACT,
            description="Number of distinct dyadic scales floor(log2 |V_k|) exhibiting significant prefix stammering.",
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
            description="Minimal LSD DFAO state count (None if k-kernel did not collapse within state cap).",
        ),
    }

    witnesses: dict[str, Any] = {
        "p_of_n": {str(k): v for k, v in fc["p_of_n"].items()},
        "p_over_n": {str(k): round(v, 4) for k, v in fc["p_over_n"].items()},
        "periodicity": per,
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
            "transitions": dfao["transitions"],
            "outputs": dfao["outputs"],
        },
    }

    # Normalized axis score:
    # - Non-periodic k-automatic with linear p(n) + multi-scale stammering -> ~0.95-1.0
    # - Periodic rational -> moderate baseline (0.35: finite-state trivial, not non-periodic automatic)
    # - Superlinear non-automatic (sqrt(2), C_2, Omega) -> near 0.0
    linearity_score = 1.0 / (1.0 + max(0.0, (max_unsat_ratio - 3.5) / 5.0))
    stammer_scale_score = min(1.0, stam["distinct_dyadic_scales"] / 5.0)
    stammer_len_score = min(1.0, stam["max_excess_match"] / max(64.0, n / 8.0))
    dfao_score = 1.0 if dfao["dfao_collapsed"] else 0.0

    if per["is_periodic"]:
        # Periodic streams are trivially finite-state (rational) rather than aperiodic automatic
        score = 0.30 * linearity_score + 0.10 * dfao_score
    else:
        score = (
            0.35 * dfao_score
            + 0.30 * linearity_score
            + 0.20 * stammer_scale_score
            + 0.15 * stammer_len_score
        )

    return RegimeResult(
        regime="automaticity",
        canonical_symbol="tau",
        score=score,
        applicable=True,
        rigor_tier=RigorTier.EXACT if dfao["dfao_collapsed"] else RigorTier.ASYMPTOTIC,
        metrics=metrics,
        witnesses=witnesses,
        notes=notes,
    )
