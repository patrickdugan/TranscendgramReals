"""Regime 4: Algebraic Carry & Diophantine Rigidity (sqrt(2) & phi baseline).

Uses lazy fuel-bounded ``ComputableReal`` outward-rounded intervals (``mpmath.iv``)
with Möbius-inverse continued-fraction resumption and exact ``Fraction`` arithmetic.
Eliminates midpoint ``mpf`` leakage and fixed precision caps.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Any

import mpmath

from transcendgram._precision import (
    ComputableReal,
    PrecisionBudget,
    certified_floor,
    certified_fraction_interval,
    certified_nearest_int,
    iv_contains_zero,
    iv_is_exact_zero,
    iv_to_float_bounds,
    iv_to_full_dict,
    work_iv_prec,
)
from transcendgram.adapters import ArtifactBundle, extract_computable_real
from transcendgram.analyzers.automaticity import compute_factor_complexity
from transcendgram.schema import MetricValue, RegimeResult, RigorTier

HURWITZ_PHI_CONSTANT = 1.0 / math.sqrt(5.0)  # ~0.4472135955


def _cf_from_fraction(frac: Fraction) -> tuple[list[int], bool]:
    """Exact terminating continued fraction [a_0; a_1, ..., a_m] via Euclid's algorithm."""
    p = frac.numerator
    q = frac.denominator
    terms: list[int] = []
    while q != 0:
        a, r = divmod(p, q)
        terms.append(int(a))
        p, q = q, r
    return terms, True


def _cf_from_computable_real(
    creal: ComputableReal,
    budget: PrecisionBudget,
    *,
    max_terms: int = 96,
) -> dict[str, Any]:
    """Lazy adaptive continued fraction with exact Möbius-inverse direct resumption.

    Maintains exact integer convergents (p_{k-2}, q_{k-2}), (p_{k-1}, q_{k-1}).
    Whenever the current remainder interval ``r_k`` straddles an integer or
    ``r_k - a_k`` straddles 0, escalates precision to
    ``max(2 * cur_bits, 2 * q_{k-1}.bit_length() + 128)`` (clamped to
    ``budget.max_prec_bits``) and jumps directly to step ``k`` via:
        r_k = (q_{k-2} * x_iv - p_{k-2}) / (p_{k-1} - q_{k-1} * x_iv)
    without replaying steps 0..k-1.
    """
    terms: list[int] = []
    p_prev2, q_prev2 = 0, 1
    p_prev1, q_prev1 = 1, 0

    cur_bits = budget.initial_prec_bits
    refinements_used = 0
    terminated = False
    fuel_exhausted = False

    with work_iv_prec(cur_bits):
        x_iv = creal.enclosure_fn(cur_bits)
        r_k = x_iv

    for k in range(max_terms):
        resolved_step = False
        while True:
            a_k = certified_floor(r_k)
            if a_k is not None:
                with work_iv_prec(cur_bits):
                    rem = r_k - a_k
                if iv_is_exact_zero(rem):
                    terms.append(a_k)
                    terminated = True
                    resolved_step = True
                    break
                if not iv_contains_zero(rem):
                    terms.append(a_k)
                    p_k = a_k * p_prev1 + p_prev2
                    q_k = a_k * q_prev1 + q_prev2
                    p_prev2, q_prev2 = p_prev1, q_prev1
                    p_prev1, q_prev1 = p_k, q_k
                    with work_iv_prec(cur_bits):
                        r_k = mpmath.iv.mpf(1) / rem
                    resolved_step = True
                    break

            # Refinement needed: check precision & refinement fuel
            if cur_bits >= budget.max_prec_bits or refinements_used >= budget.max_refinements:
                fuel_exhausted = True
                break

            min_needed = 2 * max(q_prev1.bit_length(), 1) + 128
            next_bits = min(budget.max_prec_bits, max(cur_bits * 2, min_needed))
            if next_bits <= cur_bits:
                fuel_exhausted = True
                break

            cur_bits = next_bits
            refinements_used += 1

            with work_iv_prec(cur_bits):
                x_iv = creal.enclosure_fn(cur_bits)
                if k == 0:
                    r_k = x_iv
                else:
                    num = mpmath.iv.mpf(q_prev2) * x_iv - mpmath.iv.mpf(p_prev2)
                    den = mpmath.iv.mpf(p_prev1) - mpmath.iv.mpf(q_prev1) * x_iv
                    if iv_is_exact_zero(den):
                        terminated = True
                        break
                    if iv_contains_zero(den):
                        # Denominator still straddles 0; loop to refine further until resolved or fuel exhausted
                        r_k = mpmath.iv.mpf([mpmath.ninf, mpmath.inf])
                        continue
                    r_k = num / den

        if terminated or fuel_exhausted or not resolved_step:
            break

    return {
        "terms": terms,
        "terminated": terminated,
        "fuel_exhausted": fuel_exhausted,
        "used_prec_bits": cur_bits,
        "refinements_used": refinements_used,
    }


def _cf_uncertified_from_bare_mpf(
    x_mp: mpmath.mpf,
    *,
    max_terms: int = 32,
) -> list[int]:
    """Uncertified CF extraction for bare mpmath.mpf without a ComputableReal enclosure.

    All downstream metrics from this fallback are explicitly marked ``certified_enclosure=False``
    and downgraded to ``RigorTier.ASYMPTOTIC`` (never ``EXACT``).
    """
    raw = x_mp._mpf_
    bits = max(int(raw[3]) if raw[1] else 53, int(getattr(x_mp.context, "prec", 53)))
    terms: list[int] = []
    with mpmath.workprec(bits):
        r = +x_mp
        p_prev2, q_prev2 = 0, 1
        p_prev1, q_prev1 = 1, 0
        for _ in range(max_terms):
            a = int(mpmath.floor(r))
            terms.append(a)
            p_k = a * p_prev1 + p_prev2
            q_k = a * q_prev1 + q_prev2
            p_prev2, q_prev2 = p_prev1, q_prev1
            p_prev1, q_prev1 = p_k, q_k
            # Stop well before denominator squared exhausts available mantissa bits
            if 2 * q_k.bit_length() + 24 >= bits:
                break
            rem = r - a
            if rem <= mpmath.mpf(2) ** (-(bits - 24)):
                break
            r = mpmath.mpf(1) / rem
    return terms


def _convergents(terms: list[int]) -> list[tuple[int, int]]:
    """Exact integer convergents (p_k, q_k) from continued-fraction partial quotients."""
    p_prev2, p_prev1 = 0, 1
    q_prev2, q_prev1 = 1, 0
    convs: list[tuple[int, int]] = []
    for a in terms:
        p = a * p_prev1 + p_prev2
        q = a * q_prev1 + q_prev2
        convs.append((p, q))
        p_prev2, p_prev1 = p_prev1, p
        q_prev2, q_prev1 = q_prev1, q
    return convs


def _structured_rational_repulsion_iv(
    creal: ComputableReal,
    *,
    base: int,
    budget: PrecisionBudget,
) -> dict[str, Any]:
    """Certified outward-rounded repulsion q^2 |x - p/q| from q = b^r (b^s - 1).

    Starts at lean precision and adaptively refines up to ``budget.max_prec_bits``
    whenever ``q * x_iv`` straddles a half-integer.
    """
    max_r = 8 if base == 2 else 4
    max_s = 10 if base == 2 else 5
    q_cap = 100_000

    # Exact Fraction fast path (zero approximation ambiguity)
    if creal.exact_fraction is not None:
        xf = creal.exact_fraction
        best_scaled_f: Fraction | None = None
        best_witness: dict[str, Any] | None = None
        for r in range(0, max_r + 1):
            br = base**r
            for s in range(1, max_s + 1):
                q = br * (base**s - 1)
                if q <= 0 or q > q_cap:
                    continue
                qx = xf * q
                # Exact nearest integer
                p = math.floor(qx + Fraction(1, 2))
                err = abs(xf - Fraction(p, q))
                scaled = (q * q) * err
                if best_scaled_f is None or scaled < best_scaled_f:
                    best_scaled_f = scaled
                    best_witness = {
                        "p": p,
                        "q": q,
                        "r": r,
                        "s": s,
                        "scaled_gap_q2_err": float(scaled),
                        "scaled_gap_exact": scaled,
                    }
        return {
            "min_scaled_gap": None if best_scaled_f is None else float(best_scaled_f),
            "min_scaled_gap_interval": None
            if best_scaled_f is None
            else {"lo": str(float(best_scaled_f)), "hi": str(float(best_scaled_f))},
            "closest_structured_rational": best_witness,
        }

    cur_bits = min(max(128, budget.initial_prec_bits), budget.max_prec_bits)
    with work_iv_prec(cur_bits):
        x_iv = creal.enclosure_fn(cur_bits)

    best_hi = float("inf")
    best_lo = float("inf")
    best_iv: Any = None
    best_witness = None

    for r in range(0, max_r + 1):
        br = base**r
        for s in range(1, max_s + 1):
            q = br * (base**s - 1)
            if q <= 0 or q > q_cap:
                continue
            # Ensure q * x_iv resolves nearest integer cleanly (escalate if straddling half-int)
            p_near: int | None = None
            ref_bits = cur_bits
            for _ in range(budget.max_refinements + 1):
                with work_iv_prec(ref_bits):
                    qx_iv = mpmath.iv.mpf(q) * x_iv
                p_near = certified_nearest_int(qx_iv)
                if p_near is not None:
                    break
                if ref_bits >= budget.max_prec_bits:
                    break
                ref_bits = min(budget.max_prec_bits, ref_bits * 2)
                with work_iv_prec(ref_bits):
                    x_iv = creal.enclosure_fn(ref_bits)
                cur_bits = ref_bits

            with work_iv_prec(cur_bits):
                if p_near is None:
                    # Half-integer tie: both floor and ceil have identical distance 0.5 / q
                    qx_iv = mpmath.iv.mpf(q) * x_iv
                    p_lo = certified_floor(qx_iv)
                    if p_lo is None:
                        continue
                    cands = (p_lo, p_lo + 1)
                else:
                    cands = (p_near,)

                for p_cand in cands:
                    pq_iv = certified_fraction_interval(Fraction(p_cand, q), cur_bits)
                    err_iv = abs(x_iv - pq_iv)
                    scaled_iv = (mpmath.iv.mpf(q) ** 2) * err_iv
                    s_lo, s_hi = iv_to_float_bounds(scaled_iv)
                    if s_lo < best_lo or (s_lo == best_lo and s_hi < best_hi):
                        best_lo = s_lo
                        best_hi = s_hi
                        best_iv = scaled_iv
                        best_witness = {
                            "p": p_cand,
                            "q": q,
                            "r": r,
                            "s": s,
                            "scaled_gap_q2_err_lo": s_lo,
                            "scaled_gap_q2_err_hi": s_hi,
                            "scaled_gap_interval": iv_to_full_dict(scaled_iv),
                        }

    if best_iv is None:
        return {
            "min_scaled_gap": None,
            "min_scaled_gap_interval": None,
            "closest_structured_rational": None,
        }
    return {
        "min_scaled_gap": float(0.5 * (best_lo + best_hi)),
        "min_scaled_gap_interval": iv_to_full_dict(best_iv),
        "closest_structured_rational": best_witness,
    }


def _carry_communication_depth(digits: tuple[int, ...], base: int) -> dict[str, Any]:
    """Exact base-b integer mantissa carry-propagation & bit-sensitivity proxy."""
    k = min(len(digits), 512)
    if k < 8:
        return {
            "mantissa_width": k,
            "max_doubling_carry_chain": 0,
            "carry_density": 0.0,
            "lsb_square_hamming_frac": 0.0,
        }

    m_int = 0
    for d in digits[:k]:
        m_int = m_int * base + d

    def _to_base_digits(val: int, width: int) -> list[int]:
        out = [0] * width
        tmp = val
        for idx in range(width - 1, -1, -1):
            out[idx] = tmp % base
            tmp //= base
        return out

    sq0 = _to_base_digits(m_int * m_int, 2 * k + 2)
    sq1 = _to_base_digits((m_int + 1) * (m_int + 1), 2 * k + 2)
    diff_positions = [idx for idx, (a, b) in enumerate(zip(sq0, sq1)) if a != b]
    hamming_frac = len(diff_positions) / float(len(sq0))

    carry = 0
    cur_run = 0
    max_carry_run = 0
    carry_steps = 0
    for d in reversed(digits[:k]):
        s = d + d + carry
        if s >= base:
            carry = 1
            carry_steps += 1
            cur_run += 1
            if cur_run > max_carry_run:
                max_carry_run = cur_run
        else:
            carry = 0
            cur_run = 0

    return {
        "mantissa_width": k,
        "max_doubling_carry_chain": max_carry_run,
        "carry_density": carry_steps / float(k),
        "lsb_square_hamming_frac": float(hamming_frac),
    }


def _fixed_prefix_computable_real(digits: tuple[int, ...], base: int) -> ComputableReal:
    """Build a strictly sound finite-prefix enclosure [n / b^N, (n + 1) / b^N]."""
    n_len = len(digits)
    n_int = 0
    for d in digits:
        n_int = n_int * base + d

    def _enc(prec_bits: int) -> Any:
        work = max(prec_bits + 32, int(math.ceil(n_len * math.log2(base))) + 32)
        with work_iv_prec(work):
            denom = mpmath.iv.mpf(base) ** n_len
            lo_iv = mpmath.iv.mpf(n_int) / denom
            hi_iv = mpmath.iv.mpf(n_int + 1) / denom
            return mpmath.iv.make_mpf((lo_iv._mpi_[0], hi_iv._mpi_[1]))

    return ComputableReal(enclosure_fn=_enc, is_certified=True, label="finite_prefix")


def analyze_diophantine(bundle: ArtifactBundle) -> RegimeResult:
    """Evaluate Regime 4 (Algebraic Carry & Diophantine Rigidity) on an ArtifactBundle."""
    metrics: dict[str, MetricValue] = {}
    witnesses: dict[str, Any] = {}
    notes: list[str] = []

    budget = PrecisionBudget.from_dps(bundle.dps, max(bundle.max_dps, bundle.dps))

    creal: ComputableReal | None = None
    exact_real: Fraction | mpmath.mpf | None = None
    digits: tuple[int, ...] | None = None
    base = 2

    if bundle.bit_stream is not None:
        digits = bundle.bit_stream.digits()
        base = bundle.bit_stream.base
        creal = extract_computable_real(bundle.bit_stream)
        exact_real = bundle.bit_stream.exact_real()
    if creal is None and bundle.real_sequence is not None:
        creal = extract_computable_real(bundle.real_sequence)
    if exact_real is None and bundle.real_sequence is not None:
        exact_real = bundle.real_sequence.exact_real()

    # Exact Fraction wraps directly into a certified ComputableReal
    if creal is None and isinstance(exact_real, Fraction):
        frac_ref = exact_real
        creal = ComputableReal(
            enclosure_fn=lambda pb: certified_fraction_interval(frac_ref, pb),
            exact_fraction=frac_ref,
            is_certified=True,
            label=f"{frac_ref.numerator}/{frac_ref.denominator}",
        )

    # Legacy exact_interval(dps) protocol fallback if custom Phase-2 adapter doesn't expose computable_real()
    if creal is None and exact_real is None:
        src = bundle.bit_stream if bundle.bit_stream is not None else bundle.real_sequence
        if src is not None and src.exact_interval(bundle.dps) is not None:
            src_ref = src

            def _legacy_enc(prec_bits: int) -> Any:
                req_dps = max(16, int(math.ceil(prec_bits * math.log10(2.0))) + 8)
                return src_ref.exact_interval(req_dps)

            creal = ComputableReal(enclosure_fn=_legacy_enc, is_certified=True, label=bundle.name)

    # Finite-prefix enclosure fallback from exact base-b digits
    if creal is None and exact_real is None and digits is not None and len(digits) >= 32:
        creal = _fixed_prefix_computable_real(digits[: min(len(digits), 1024)], base)
        notes.append("Continued fraction certified from finite base-b prefix outward-rounded interval enclosure.")

    if creal is None and exact_real is None and digits is None:
        return RegimeResult(
            regime="diophantine",
            canonical_symbol="sqrt(2), phi",
            score=None,
            applicable=False,
            rigor_tier=RigorTier.ASYMPTOTIC,
            notes=["Requires a ComputableReal, exact Fraction, or base-b digit stream."],
        )

    # 1. Continued fraction extraction
    terms: list[int] = []
    cf_terminates_rational: bool | None = None
    cf_fuel_exhausted = False
    cf_used_prec_bits = budget.initial_prec_bits
    cf_refinements_used = 0
    certified_enclosure = False

    if creal is not None and creal.exact_fraction is not None:
        terms, _ = _cf_from_fraction(creal.exact_fraction)
        cf_terminates_rational = True
        certified_enclosure = True
    elif creal is not None:
        cf_res = _cf_from_computable_real(creal, budget, max_terms=96)
        terms = cf_res["terms"]
        cf_fuel_exhausted = bool(cf_res["fuel_exhausted"])
        cf_used_prec_bits = int(cf_res["used_prec_bits"])
        cf_refinements_used = int(cf_res["refinements_used"])
        certified_enclosure = bool(creal.is_certified)
        if cf_res["terminated"]:
            cf_terminates_rational = True
        elif cf_fuel_exhausted or not certified_enclosure:
            cf_terminates_rational = None
            if cf_fuel_exhausted:
                notes.append(
                    f"Precision fuel exhausted at {cf_used_prec_bits} bits after {cf_refinements_used} "
                    "refinements; rationality termination is undecidable (None)."
                )
        else:
            cf_terminates_rational = False
    elif isinstance(exact_real, mpmath.mpf):
        # Bare uncertified mpf: never fabricate an artificial interval or tag EXACT
        terms = _cf_uncertified_from_bare_mpf(exact_real, max_terms=32)
        certified_enclosure = False
        cf_terminates_rational = None
        notes.append(
            "Bare mpmath.mpf provided without a ComputableReal enclosure; CF terms are uncertified "
            "and downgraded to ASYMPTOTIC (certified_enclosure=False)."
        )

    cf_rigidity_score: float | None = None
    is_rational = cf_terminates_rational is True

    if terms:
        tail = terms[1:]
        convs = _convergents(terms)
        max_pq = max(tail) if tail else 0
        khinchin_gm = (
            float(math.exp(sum(math.log(max(a, 1)) for a in tail) / len(tail)))
            if tail
            else 0.0
        )

        # Evaluate convergent gaps & Lagrange constants L_k = q_k^2 |x - p_k/q_k| strictly in mpmath.iv / Fraction
        lagrange_nontrivial_lo: list[float] = []
        lagrange_nontrivial_hi: list[float] = []
        lagrange_nontrivial_iv: list[Any] = []
        lagrange_all_lo: list[float] = []
        lagrange_all_hi: list[float] = []
        mu_vals: list[float] = []
        best_gaps: list[dict[str, Any]] = []

        use_convs = convs if is_rational else convs[:-1]

        if creal is not None and creal.exact_fraction is not None:
            xf = creal.exact_fraction
            for k_idx, (pk, qk) in enumerate(use_convs):
                err_f = abs(xf - Fraction(pk, qk))
                if err_f == 0:
                    continue
                l_f = (qk * qk) * err_f
                l_fl = float(l_f)
                lagrange_all_lo.append(l_fl)
                lagrange_all_hi.append(l_fl)
                if qk >= 2:
                    lagrange_nontrivial_lo.append(l_fl)
                    lagrange_nontrivial_hi.append(l_fl)
                    mu_k = float(-math.log(float(err_f)) / math.log(qk))
                    mu_vals.append(mu_k)
                else:
                    mu_k = None
                if k_idx < 10:
                    best_gaps.append(
                        {
                            "k": k_idx,
                            "p": str(pk) if len(str(pk)) > 18 else pk,
                            "q": str(qk) if len(str(qk)) > 18 else qk,
                            "abs_error_exact": err_f,
                            "lagrange_q2_err": l_fl,
                            "effective_mu": mu_k,
                        }
                    )
        elif creal is not None:
            # Ensure evaluation bits exceed 2 * log2(max q_k) + 96 (capped at budget.max_prec_bits)
            max_q_bits = max((qk.bit_length() for _, qk in use_convs), default=1)
            eval_bits = min(
                budget.max_prec_bits,
                max(cf_used_prec_bits, 2 * max_q_bits + 96),
            )
            with work_iv_prec(eval_bits):
                x_iv = creal.enclosure_fn(eval_bits)
                for k_idx, (pk, qk) in enumerate(use_convs):
                    pq_iv = certified_fraction_interval(Fraction(pk, qk), eval_bits)
                    err_iv = abs(x_iv - pq_iv)
                    if iv_is_exact_zero(err_iv):
                        continue
                    l_iv = (mpmath.iv.mpf(qk) ** 2) * err_iv
                    l_lo, l_hi = iv_to_float_bounds(l_iv)
                    lagrange_all_lo.append(l_lo)
                    lagrange_all_hi.append(l_hi)
                    mu_k: float | None = None
                    if qk >= 2:
                        lagrange_nontrivial_lo.append(l_lo)
                        lagrange_nontrivial_hi.append(l_hi)
                        lagrange_nontrivial_iv.append(l_iv)
                        if not iv_contains_zero(err_iv):
                            e_lo_raw, e_hi_raw = err_iv._mpi_
                            with mpmath.workprec(eval_bits):
                                e_mid = (
                                    mpmath.mp.make_mpf(e_lo_raw) + mpmath.mp.make_mpf(e_hi_raw)
                                ) / 2
                                if e_mid > 0:
                                    mu_k = float(-mpmath.log(e_mid) / mpmath.log(mpmath.mpf(qk)))
                                    mu_vals.append(mu_k)
                    if k_idx < 10:
                        best_gaps.append(
                            {
                                "k": k_idx,
                                "p": str(pk) if len(str(pk)) > 18 else pk,
                                "q": str(qk) if len(str(qk)) > 18 else qk,
                                "abs_error_interval": iv_to_full_dict(err_iv),
                                "lagrange_q2_err_lo": l_lo,
                                "lagrange_q2_err_hi": l_hi,
                                "effective_mu": mu_k,
                            }
                        )
        elif isinstance(exact_real, mpmath.mpf):
            raw = exact_real._mpf_
            bits = max(int(raw[3]) if raw[1] else 53, 64)
            with mpmath.workprec(bits):
                for k_idx, (pk, qk) in enumerate(use_convs):
                    err = abs(exact_real - mpmath.mpf(pk) / mpmath.mpf(qk))
                    if err == 0:
                        continue
                    l_k = float((mpmath.mpf(qk) ** 2) * err)
                    lagrange_all_lo.append(l_k)
                    lagrange_all_hi.append(l_k)
                    if qk >= 2:
                        lagrange_nontrivial_lo.append(l_k)
                        lagrange_nontrivial_hi.append(l_k)
                        mu_vals.append(float(-mpmath.log(err) / mpmath.log(mpmath.mpf(qk))))

        use_lo = lagrange_nontrivial_lo if lagrange_nontrivial_lo else lagrange_all_lo
        use_hi = lagrange_nontrivial_hi if lagrange_nontrivial_hi else lagrange_all_hi
        if use_lo:
            min_idx = min(range(len(use_lo)), key=lambda i: use_lo[i])
            min_lagrange_lo = float(use_lo[min_idx])
            min_lagrange_hi = float(use_hi[min_idx])
            min_lagrange = 0.5 * (min_lagrange_lo + min_lagrange_hi)
            if lagrange_nontrivial_iv and min_idx < len(lagrange_nontrivial_iv):
                witnesses["min_lagrange_interval"] = iv_to_full_dict(lagrange_nontrivial_iv[min_idx])
        else:
            min_lagrange = 0.0

        badly_approx_index = (
            0.0 if is_rational else min(1.0, min_lagrange / HURWITZ_PHI_CONSTANT)
        )
        mu_proxy_max = float(max(mu_vals)) if mu_vals else (1.0 if is_rational else 2.0)
        mu_proxy_median = (
            float(sorted(mu_vals)[len(mu_vals) // 2]) if mu_vals else mu_proxy_max
        )

        # Structured b^r(b^s - 1) rational repulsion in certified mpmath.iv
        repulsion: dict[str, Any] = {
            "min_scaled_gap": None,
            "min_scaled_gap_interval": None,
            "closest_structured_rational": None,
        }
        if creal is not None:
            repulsion = _structured_rational_repulsion_iv(creal, base=base, budget=budget)

        cf_tier = RigorTier.EXACT if certified_enclosure else RigorTier.ASYMPTOTIC

        metrics["certified_enclosure"] = MetricValue(
            name="certified_enclosure",
            value=bool(certified_enclosure),
            rigor_tier=RigorTier.EXACT,
            description="True iff continued fraction was derived from exact Fraction or outward-rounded ComputableReal.",
        )
        metrics["cf_certified_term_count"] = MetricValue(
            name="cf_certified_term_count",
            value=len(terms),
            rigor_tier=cf_tier,
            description="Number of certified continued-fraction partial quotients [a_0; a_1, ...].",
        )
        metrics["cf_terminates_rational"] = MetricValue(
            name="cf_terminates_rational",
            value=cf_terminates_rational,
            rigor_tier=cf_tier if cf_terminates_rational is not None else RigorTier.ASYMPTOTIC,
            description="True for exact rational/certified zero remainder, None if precision fuel exhausted or uncertified, False if non-terminating across max_terms.",
        )
        metrics["cf_fuel_exhausted"] = MetricValue(
            name="cf_fuel_exhausted",
            value=bool(cf_fuel_exhausted),
            rigor_tier=RigorTier.EXACT,
            description="True iff adaptive Möbius CF refinement hit PrecisionBudget limit before max_terms.",
        )
        metrics["cf_used_prec_bits"] = MetricValue(
            name="cf_used_prec_bits",
            value=int(cf_used_prec_bits),
            rigor_tier=RigorTier.EXACT,
            unit="bits",
            description="Peak binary precision bits used during adaptive Möbius continued-fraction expansion.",
        )
        metrics["cf_max_partial_quotient"] = MetricValue(
            name="cf_max_partial_quotient",
            value=int(max_pq),
            rigor_tier=cf_tier,
            description="Maximum certified partial quotient max_{k>=1} a_k (1 for phi, 2 for sqrt(2)).",
        )
        metrics["khinchin_geometric_mean"] = MetricValue(
            name="khinchin_geometric_mean",
            value=khinchin_gm,
            rigor_tier=RigorTier.ASYMPTOTIC,
            description="Geometric mean of certified partial quotients a_1..a_M (Khinchin K_0 ~ 2.68545).",
        )
        metrics["min_lagrange_constant"] = MetricValue(
            name="min_lagrange_constant",
            value=min_lagrange,
            rigor_tier=RigorTier.NUMERICAL_FLOAT64 if certified_enclosure else RigorTier.ASYMPTOTIC,
            description="Float64 summary of minimum convergent Lagrange margin min_{q_k>=2} q_k^2 |x - p_k/q_k| (certified interval in witnesses).",
        )
        metrics["badly_approximable_index"] = MetricValue(
            name="badly_approximable_index",
            value=badly_approx_index,
            rigor_tier=RigorTier.ASYMPTOTIC,
            description="Normalized Lagrange margin min_k L_k / (1/sqrt(5)) relative to golden ratio phi.",
        )
        metrics["irrationality_measure_proxy_max"] = MetricValue(
            name="irrationality_measure_proxy_max",
            value=mu_proxy_max,
            rigor_tier=RigorTier.ASYMPTOTIC,
            description="Maximum convergent exponent max_k (-ln|x - p_k/q_k| / ln q_k); Roth theorem gives limsup = 2 for algebraic irrationals.",
        )
        metrics["irrationality_measure_proxy_median"] = MetricValue(
            name="irrationality_measure_proxy_median",
            value=mu_proxy_median,
            rigor_tier=RigorTier.ASYMPTOTIC,
            description="Median convergent exponent across certified convergents.",
        )
        if repulsion["min_scaled_gap"] is not None:
            metrics["structured_rational_repulsion"] = MetricValue(
                name="structured_rational_repulsion",
                value=repulsion["min_scaled_gap"],
                rigor_tier=RigorTier.NUMERICAL_FLOAT64 if certified_enclosure else RigorTier.ASYMPTOTIC,
                description="Float64 summary of minimum scaled gap q^2 |x - p/q| to q = b^r(b^s - 1) (certified interval in witnesses).",
            )

        witnesses["continued_fraction_terms"] = terms[:32]
        witnesses["cf_refinements_used"] = cf_refinements_used
        witnesses["cf_used_prec_bits"] = cf_used_prec_bits
        witnesses["top_convergent_gaps"] = best_gaps
        witnesses["closest_structured_rational"] = repulsion["closest_structured_rational"]
        witnesses["structured_rational_repulsion_interval"] = repulsion["min_scaled_gap_interval"]

        if is_rational:
            cf_rigidity_score = 0.0
            notes.append("Terminating continued fraction confirms exact rational (zero irrational Diophantine rigidity).")
        else:
            bounded_pq_factor = 1.0 / (1.0 + math.log2(max(1, max_pq)) / 3.0)
            roth_factor = math.exp(-0.5 * abs(mu_proxy_max - 2.0))
            cf_rigidity_score = (
                0.55 * badly_approx_index + 0.25 * bounded_pq_factor + 0.20 * roth_factor
            )

    # 2. Superlinear block-complexity & carry-depth proxy on base-b digits
    superlinear_score: float | None = None
    if digits is not None and len(digits) >= 16:
        fc = compute_factor_complexity(digits, base)
        ratio = fc["max_unsat_p_over_n"]
        superlinear_score = min(1.0, max(0.0, (ratio - 4.0) / 20.0))
        metrics["superlinear_p_over_n"] = MetricValue(
            name="superlinear_p_over_n",
            value=ratio,
            rigor_tier=RigorTier.NUMERICAL_FLOAT64,
            description="Float64 summary of unsaturated factor complexity ratio p(n)/n (exact Fractions in automaticity witnesses).",
        )
        carry = _carry_communication_depth(digits, base)
        metrics["carry_max_doubling_chain"] = MetricValue(
            name="carry_max_doubling_chain",
            value=int(carry["max_doubling_carry_chain"]),
            rigor_tier=RigorTier.EMPIRICAL_PROXY,
            unit="digits",
            description="Longest exact carry propagation chain in base-b mantissa doubling M + M.",
        )
        metrics["carry_lsb_square_hamming_frac"] = MetricValue(
            name="carry_lsb_square_hamming_frac",
            value=carry["lsb_square_hamming_frac"],
            rigor_tier=RigorTier.EMPIRICAL_PROXY,
            description="Fraction of base-b digits in M^2 perturbed by toggling the LSB of truncated mantissa M.",
        )
        witnesses["carry_proxy"] = carry

    # Combine CF rigidity and superlinear factor growth (composite axis score is always ASYMPTOTIC)
    if cf_rigidity_score is not None and superlinear_score is not None:
        if is_rational:
            score = 0.0
        else:
            score = (0.65 * cf_rigidity_score + 0.35 * superlinear_score) * (
                0.25 + 0.75 * superlinear_score
            )
    elif cf_rigidity_score is not None:
        score = cf_rigidity_score
    else:
        score = superlinear_score

    return RegimeResult(
        regime="diophantine",
        canonical_symbol="sqrt(2), phi",
        score=score,
        applicable=score is not None,
        rigor_tier=RigorTier.ASYMPTOTIC,
        metrics=metrics,
        witnesses=witnesses,
        notes=notes,
    )
