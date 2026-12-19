"""Regime 4: Algebraic Carry & Diophantine Rigidity (sqrt(2) & phi baseline).

Uses arbitrary-precision interval arithmetic (mpmath.iv) and exact Fractions so
every emitted continued-fraction partial quotient and convergent is certified
with zero floating-point contamination.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Any

import mpmath

from transcendgram._precision import work_mp_and_iv_dps
from transcendgram.adapters import ArtifactBundle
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


def _cf_from_interval(
    iv_val: Any,
    *,
    dps: int,
    max_terms: int = 96,
) -> tuple[list[int], bool]:
    """Interval-certified continued-fraction partial quotients via mpmath.iv.

    Halts immediately if floor(lo) != floor(hi) so uncertified terms are never emitted.
    """
    terms: list[int] = []
    terminated = False
    with work_mp_and_iv_dps(dps + 32):
        r = mpmath.iv.mpf([iv_val.a, iv_val.b])
        for _ in range(max_terms):
            a_lo = int(mpmath.floor(mpmath.mpf(r.a)))
            a_hi = int(mpmath.floor(mpmath.mpf(r.b)))
            if a_lo != a_hi:
                break
            terms.append(a_lo)
            rem = r - a_lo
            rem_lo = mpmath.mpf(rem.a)
            rem_hi = mpmath.mpf(rem.b)
            if rem_lo == 0 and rem_hi == 0:
                terminated = True
                break
            if rem_lo <= 0 <= rem_hi:
                break
            r = mpmath.iv.mpf(1) / rem
    return terms, terminated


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


def _structured_rational_repulsion(
    x_mp: mpmath.mpf,
    base: int,
    dps: int,
) -> dict[str, Any]:
    """Minimum scaled distance q^2 |x - p/q| to structured periodic denominators q = b^r (b^s - 1)."""
    min_scaled = float("inf")
    best_witness: dict[str, Any] | None = None
    max_r = 8 if base == 2 else 4
    max_s = 10 if base == 2 else 5
    q_cap = 100_000

    with mpmath.workdps(min(max(dps, 64), 96)):
        x_local = mpmath.mpf(x_mp)
        for r in range(0, max_r + 1):
            br = base**r
            for s in range(1, max_s + 1):
                q = br * (base**s - 1)
                if q <= 0 or q > q_cap:
                    continue
                qx = mpmath.mpf(q) * x_local
                p = int(mpmath.nint(qx))
                err = abs(x_local - mpmath.mpf(p) / mpmath.mpf(q))
                scaled = float((mpmath.mpf(q) ** 2) * err)
                if scaled < min_scaled:
                    min_scaled = scaled
                    best_witness = {
                        "p": p,
                        "q": q,
                        "r": r,
                        "s": s,
                        "scaled_gap_q2_err": scaled,
                    }
    return {
        "min_scaled_gap": float(min_scaled) if math.isfinite(min_scaled) else None,
        "closest_structured_rational": best_witness,
    }


def _carry_communication_depth(digits: tuple[int, ...], base: int) -> dict[str, Any]:
    """Exact base-b integer mantissa carry-propagation & bit-sensitivity proxy."""
    k = min(len(digits), 512)
    if k < 8:
        return {"mean_square_carry_span": 0.0, "lsb_perturbation_hamming_frac": 0.0}

    # Build exact integer mantissa M = sum_{j=0}^{k-1} d_j b^{k-1-j}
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

    # Toggle LSB of M and compare M^2 vs (M+1)^2 in base b: (M+1)^2 - M^2 = 2M + 1
    sq0 = _to_base_digits(m_int * m_int, 2 * k + 2)
    sq1 = _to_base_digits((m_int + 1) * (m_int + 1), 2 * k + 2)
    diff_positions = [idx for idx, (a, b) in enumerate(zip(sq0, sq1)) if a != b]
    hamming_frac = len(diff_positions) / float(len(sq0))

    # Measure longest carry propagation chain in exact base-b addition M + M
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


def analyze_diophantine(bundle: ArtifactBundle) -> RegimeResult:
    """Evaluate Regime 4 (Algebraic Carry & Diophantine Rigidity) on an ArtifactBundle."""
    metrics: dict[str, MetricValue] = {}
    witnesses: dict[str, Any] = {}
    notes: list[str] = []

    dps = min(max(bundle.dps, 120), 240)
    exact_real: Fraction | mpmath.mpf | None = None
    iv_val: Any | None = None
    digits: tuple[int, ...] | None = None
    base = 2

    if bundle.bit_stream is not None:
        digits = bundle.bit_stream.digits()
        base = bundle.bit_stream.base
        exact_real = bundle.bit_stream.exact_real()
        iv_val = bundle.bit_stream.exact_interval(dps)
    if exact_real is None and bundle.real_sequence is not None:
        exact_real = bundle.real_sequence.exact_real()
        if iv_val is None:
            iv_val = bundle.real_sequence.exact_interval(dps)

    # Construct interval enclosure from digits if no explicit exact real was supplied
    if exact_real is None and iv_val is None and digits is not None and len(digits) >= 32:
        use_len = min(len(digits), max(64, int(math.ceil(dps / math.log10(base)))))
        num = 0
        for d in digits[:use_len]:
            num = num * base + d
        with work_mp_and_iv_dps(dps + 48):
            den = mpmath.mpf(base) ** use_len
            lo = mpmath.mpf(num) / den
            hi = mpmath.mpf(num + 1) / den
            iv_val = mpmath.iv.mpf([lo, hi])
            exact_real = (lo + hi) / 2
        notes.append("Continued fraction certified from finite base-b prefix interval enclosure.")

    if exact_real is None and iv_val is None and digits is None:
        return RegimeResult(
            regime="diophantine",
            canonical_symbol="sqrt(2), phi",
            score=None,
            applicable=False,
            rigor_tier=RigorTier.EXACT,
            notes=["Requires an exact real value, interval enclosure, or base-b digit stream."],
        )

    # 1. Exact continued fraction & convergents
    terms: list[int] = []
    terminated = False
    x_mp: mpmath.mpf | None = None

    if isinstance(exact_real, Fraction):
        terms, terminated = _cf_from_fraction(exact_real)
        with mpmath.workdps(dps + 32):
            x_mp = mpmath.mpf(exact_real.numerator) / mpmath.mpf(exact_real.denominator)
    elif iv_val is not None:
        terms, terminated = _cf_from_interval(iv_val, dps=dps, max_terms=96)
        with mpmath.workdps(dps + 32):
            x_mp = (mpmath.mpf(iv_val.a) + mpmath.mpf(iv_val.b)) / 2
    elif isinstance(exact_real, mpmath.mpf):
        with work_mp_and_iv_dps(dps + 32):
            eps = mpmath.mpf(10) ** (-(dps - 10))
            iv_auto = mpmath.iv.mpf([exact_real - eps, exact_real + eps])
            terms, terminated = _cf_from_interval(iv_auto, dps=dps, max_terms=96)
            x_mp = exact_real

    cf_rigidity_score: float | None = None
    is_rational = isinstance(exact_real, Fraction) or terminated

    if terms and x_mp is not None:
        tail = terms[1:]
        convs = _convergents(terms)
        max_pq = max(tail) if tail else 0
        khinchin_gm = (
            float(math.exp(sum(math.log(max(a, 1)) for a in tail) / len(tail)))
            if tail
            else 0.0
        )

        # Evaluate approximation gaps, Lagrange numbers L_k = q_k^2 |x - p_k/q_k|, and mu_k
        lagrange_vals_nontrivial: list[float] = []
        lagrange_vals_all: list[float] = []
        mu_vals: list[float] = []
        best_gaps: list[dict[str, Any]] = []
        with mpmath.workdps(dps + 48):
            # Exclude final convergent when interval-truncated to avoid residual boundary effect
            use_convs = convs if is_rational else convs[:-1]
            for k_idx, (pk, qk) in enumerate(use_convs):
                err = abs(x_mp - mpmath.mpf(pk) / mpmath.mpf(qk))
                if err == 0:
                    continue
                l_k = float((mpmath.mpf(qk) ** 2) * err)
                lagrange_vals_all.append(l_k)
                if qk >= 2:
                    lagrange_vals_nontrivial.append(l_k)
                    mu_k = float(-mpmath.log(err) / mpmath.log(mpmath.mpf(qk)))
                    mu_vals.append(mu_k)
                else:
                    mu_k = None
                if k_idx < 10:
                    best_gaps.append(
                        {
                            "k": k_idx,
                            "p": str(pk) if len(str(pk)) > 18 else pk,
                            "q": str(qk) if len(str(qk)) > 18 else qk,
                            "abs_error": float(err) if err > mpmath.mpf("1e-300") else str(err),
                            "lagrange_q2_err": l_k,
                            "effective_mu": mu_k,
                        }
                    )

        # Exclude only trivial integer-approximation convergents (q_k == 1) when measuring Lagrange margin
        use_lagrange = lagrange_vals_nontrivial if lagrange_vals_nontrivial else lagrange_vals_all
        min_lagrange = float(min(use_lagrange)) if use_lagrange else 0.0
        badly_approx_index = (
            0.0 if is_rational else min(1.0, min_lagrange / HURWITZ_PHI_CONSTANT)
        )
        mu_proxy_max = float(max(mu_vals)) if mu_vals else (1.0 if is_rational else 2.0)
        mu_proxy_median = (
            float(sorted(mu_vals)[len(mu_vals) // 2]) if mu_vals else mu_proxy_max
        )

        # Structured b^r(b^s - 1) rational repulsion
        repulsion = _structured_rational_repulsion(x_mp, base=base, dps=dps)

        metrics["cf_certified_term_count"] = MetricValue(
            name="cf_certified_term_count",
            value=len(terms),
            rigor_tier=RigorTier.EXACT,
            description="Number of interval-certified continued-fraction partial quotients [a_0; a_1, ...].",
        )
        metrics["cf_terminates_rational"] = MetricValue(
            name="cf_terminates_rational",
            value=bool(is_rational),
            rigor_tier=RigorTier.EXACT,
            description="True when continued fraction terminates identically (exact rational).",
        )
        metrics["cf_max_partial_quotient"] = MetricValue(
            name="cf_max_partial_quotient",
            value=int(max_pq),
            rigor_tier=RigorTier.EXACT,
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
            rigor_tier=RigorTier.EXACT,
            description="Minimum convergent Lagrange margin min_k q_k^2 |x - p_k/q_k| (Hurwitz max 1/sqrt(5) ~ 0.44721).",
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
                rigor_tier=RigorTier.EXACT,
                description="Minimum scaled gap q^2 |x - p/q| to structured base-b periodic rationals q = b^r(b^s - 1).",
            )

        witnesses["continued_fraction_terms"] = terms[:32]
        witnesses["top_convergent_gaps"] = best_gaps
        witnesses["closest_structured_rational"] = repulsion["closest_structured_rational"]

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
        # Linear automatic bound is ~3.33 for tau; superlinear algebraic exceeds 10..100+
        superlinear_score = min(1.0, max(0.0, (ratio - 4.0) / 20.0))
        metrics["superlinear_p_over_n"] = MetricValue(
            name="superlinear_p_over_n",
            value=ratio,
            rigor_tier=RigorTier.EXACT,
            description="Unsaturated factor complexity ratio p(n)/n (diverges to infinity for algebraic irrationals).",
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

    # Combine CF rigidity and superlinear factor growth
    if cf_rigidity_score is not None and superlinear_score is not None:
        if is_rational:
            score = 0.0
        else:
            # Gate by non-automaticity (superlinear complexity) so automatic constants like tau
            # cannot masquerade as algebraic Diophantine-rigid irrationals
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
        rigor_tier=RigorTier.EXACT if is_rational else RigorTier.ASYMPTOTIC,
        metrics=metrics,
        witnesses=witnesses,
        notes=notes,
    )
