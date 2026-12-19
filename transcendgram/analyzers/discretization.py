"""Regime 6: Continuous-to-Discrete Snag (gamma — Euler-Mascheroni).

Evaluates Euler-Maclaurin discrete-minus-continuous remainders, continuous-vs-
quantized residual overhang (preserving full complex phase residuals), exact
base-b rational grid termination, and threshold boundary-margin / support-flip
sensitivity under small perturbations epsilon.

Guardrail: Euler-Mascheroni (gamma) is NOT proven irrational or transcendental;
it is used strictly as an exact asymptotic continuous-to-discrete offset constant.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Any

import mpmath
import numpy as np

from transcendgram._precision import (
    ComputableReal,
    PrecisionBudget,
    certified_floor,
    iv_to_float_bounds,
    iv_to_full_dict,
    refine_until,
    work_iv_prec,
)
from transcendgram.adapters import (
    ArtifactBundle,
    extract_computable_real,
    upcast_numeric_array,
)
from transcendgram.schema import MetricValue, RegimeResult, RigorTier


def _fraction_terminates_in_base(frac: Fraction, base: int) -> bool:
    """Exact divisibility test: frac terminates in base b iff all prime factors of q divide b."""
    den = frac.denominator
    while True:
        g = math.gcd(den, base)
        if g == 1:
            break
        den //= g
    return den == 1


def _euler_maclaurin_diagnostics(
    values: np.ndarray,
    exact_integral: float | None,
) -> dict[str, Any]:
    """Compute discrete-sum minus continuous-integral Euler-Maclaurin remainder (float64)."""
    arr = upcast_numeric_array(values)
    vals = np.asarray(arr.real, dtype=np.float64).reshape(-1)
    n = len(vals)
    discrete_sum = float(np.sum(vals))
    trap_integral = float(np.trapezoid(vals)) if hasattr(np, "trapezoid") else float(np.trapz(vals))
    endpoint_term = 0.5 * float(vals[0] + vals[-1])

    used_exact = exact_integral is not None
    integral = float(exact_integral) if exact_integral is not None else trap_integral
    overhang = discrete_sum - integral
    trap_remainder = overhang - endpoint_term

    if n >= 3:
        f_prime_n = 0.5 * (3.0 * float(vals[-1]) - 4.0 * float(vals[-2]) + float(vals[-3]))
    elif n == 2:
        f_prime_n = float(vals[-1] - vals[-2])
    else:
        f_prime_n = 0.0
    asymptotic_offset = overhang - 0.5 * float(vals[-1]) - f_prime_n / 12.0

    scale = max(abs(float(vals[0])), float(np.max(np.abs(vals))), 1e-12)
    norm_overhang = abs(overhang) / scale
    return {
        "discrete_sum": discrete_sum,
        "continuous_integral": integral,
        "integral_exact": used_exact,
        "overhang": overhang,
        "trapezoidal_endpoint_term": endpoint_term,
        "euler_maclaurin_remainder": trap_remainder,
        "euler_maclaurin_asymptotic_offset": asymptotic_offset,
        "normalized_overhang": norm_overhang,
    }


def _boundary_flip_sensitivity(
    vals: np.ndarray,
    thresholds: tuple[float, ...] | None,
    q_step: float | None,
) -> dict[str, Any]:
    """Compute float64 threshold boundary margins and epsilon support-flip fractions."""
    up = upcast_numeric_array(vals)
    arr = np.asarray(up.real, dtype=np.float64).reshape(-1)
    n = len(arr)
    if n == 0:
        return {"min_margin": 0.0, "mean_margin": 0.0, "flip_rates": {}, "scale": 1.0}

    data_span = float(np.max(arr) - np.min(arr))
    data_scale = max(data_span, float(np.std(arr)), 1.0)

    if thresholds is not None and len(thresholds) > 0:
        th = np.asarray(thresholds, dtype=np.float64)
        margins = np.min(np.abs(arr[:, None] - th[None, :]), axis=1)
        ref_scale = data_scale
    elif q_step is not None and q_step > 0.0:
        phase = np.abs((arr / q_step) - np.floor(arr / q_step) - 0.5)
        margins = phase * q_step
        ref_scale = 0.5 * q_step
    else:
        mid = float(np.median(arr))
        margins = np.abs(arr - mid)
        ref_scale = data_scale

    min_margin = float(np.min(margins))
    mean_margin = float(np.mean(margins))

    eps_multipliers = (1e-6, 1e-4, 1e-2, 1e-1)
    flip_rates: dict[str, float] = {}
    for mult in eps_multipliers:
        eps = mult * ref_scale
        flip_rates[f"{mult:.0e}"] = float(np.mean(margins <= eps))

    return {
        "min_margin": min_margin,
        "mean_margin": mean_margin,
        "norm_mean_margin": min(1.0, mean_margin / max(ref_scale, 1e-30)),
        "flip_rates": flip_rates,
        "scale": ref_scale,
    }


def _creal_scale_overhang(
    creal: ComputableReal,
    base: int,
    k: int,
    budget: PrecisionBudget,
) -> tuple[float, dict[str, str]] | None:
    """Evaluate certified base-b mantissa overhang b^k * x - floor(b^k * x) in mpmath.iv."""
    min_bits = max(budget.initial_prec_bits, int(math.ceil(k * math.log2(base))) + 64)
    local_budget = PrecisionBudget(
        initial_prec_bits=min_bits,
        max_prec_bits=max(budget.max_prec_bits, min_bits * 4),
        max_refinements=max(budget.max_refinements, 6),
    )

    def _resolve(iv_val: Any, _cur_bits: int) -> Any:
        scaled = iv_val * (mpmath.iv.mpf(base) ** k)
        fl = certified_floor(scaled)
        if fl is None:
            return None
        return scaled - fl

    rem_iv, _used, exhausted = refine_until(creal, _resolve, local_budget)
    if exhausted or rem_iv is None:
        return None
    lo, hi = iv_to_float_bounds(rem_iv)
    return 0.5 * (lo + hi), iv_to_full_dict(rem_iv)


def analyze_discretization(bundle: ArtifactBundle) -> RegimeResult:
    """Evaluate Regime 6 (Continuous-to-Discrete Snag) on an ArtifactBundle."""
    metrics: dict[str, MetricValue] = {}
    witnesses: dict[str, Any] = {}
    notes: list[str] = [
        "Guardrail: Euler-Mascheroni (gamma) is NOT proven irrational or transcendental; used strictly as an asymptotic continuous-to-discrete constant."
    ]

    em_score: float | None = None
    quant_score: float | None = None
    flip_score: float | None = None
    real_overhang_score: float | None = None

    # 1. Euler-Maclaurin discretization remainder (float64)
    if bundle.real_sequence is not None and len(bundle.real_sequence.values()) >= 4:
        rseq = bundle.real_sequence
        raw_vals = upcast_numeric_array(rseq.values())
        exact_int = rseq.continuous_integral()
        if exact_int is not None:
            em = _euler_maclaurin_diagnostics(raw_vals, exact_int)
            metrics["euler_maclaurin_overhang"] = MetricValue(
                name="euler_maclaurin_overhang",
                value=em["overhang"],
                rigor_tier=RigorTier.NUMERICAL_FLOAT64,
                description="Float64 discrete sum minus supplied continuous integral: sum f(k) - int f(t) dt.",
            )
            metrics["euler_maclaurin_trapezoidal_remainder"] = MetricValue(
                name="euler_maclaurin_trapezoidal_remainder",
                value=em["euler_maclaurin_remainder"],
                rigor_tier=RigorTier.NUMERICAL_FLOAT64,
                description="Float64 residual overhang after subtracting trapezoidal endpoint correction (f_1 + f_N)/2.",
            )
            metrics["euler_maclaurin_asymptotic_offset"] = MetricValue(
                name="euler_maclaurin_asymptotic_offset",
                value=em["euler_maclaurin_asymptotic_offset"],
                rigor_tier=RigorTier.ASYMPTOTIC,
                description="First-order Euler-Maclaurin asymptotic offset estimate (converges to gamma for f(k)=1/k).",
            )
            witnesses["euler_maclaurin"] = em
            em_score = min(1.0, 1.0 - math.exp(-2.0 * em["normalized_overhang"]))

    # 2. Continuous-vs-quantized residual overhang (true complex/real L2) & threshold flip sensitivity
    cont_arr: np.ndarray | None = None
    quant_arr: np.ndarray | None = None
    q_step: float | None = None
    thresholds: tuple[float, ...] | None = None

    if bundle.real_sequence is not None and len(bundle.real_sequence.values()) >= 1:
        cont_arr = upcast_numeric_array(bundle.real_sequence.values()).reshape(-1)
        q_raw = bundle.real_sequence.quantized_values()
        quant_arr = None if q_raw is None else upcast_numeric_array(q_raw).reshape(-1)
        q_step = bundle.real_sequence.quantization_step()
        thresholds = bundle.real_sequence.thresholds()
    elif bundle.trajectory is not None and len(bundle.trajectory.states()) >= 1:
        cont_arr = upcast_numeric_array(bundle.trajectory.states()).reshape(-1)
        q_st = bundle.trajectory.quantized_states()
        quant_arr = None if q_st is None else upcast_numeric_array(q_st).reshape(-1)
        thresholds = bundle.trajectory.thresholds()
    elif bundle.operator is not None and bundle.operator.quantized_matrices() is not None:
        cont_arr = np.concatenate([upcast_numeric_array(m).reshape(-1) for m in bundle.operator.matrices()])
        quant_arr = np.concatenate(
            [upcast_numeric_array(m).reshape(-1) for m in bundle.operator.quantized_matrices()]  # type: ignore[union-attr]
        )

    if cont_arr is not None:
        if quant_arr is not None:
            # Preserve full complex residual (phase + magnitude error) instead of |cont| - |quant|
            residual = cont_arr - quant_arr
            abs_res = np.abs(residual)
            rms_err = float(np.sqrt(np.mean(abs_res**2)))
            rel_err = float(np.linalg.norm(residual) / max(float(np.linalg.norm(cont_arr)), 1e-30))
            max_err = float(np.max(abs_res))
            bennett_ratio = (
                rms_err / (q_step / math.sqrt(12.0))
                if (q_step is not None and q_step > 0.0)
                else None
            )
            metrics["quantization_rms_overhang"] = MetricValue(
                name="quantization_rms_overhang",
                value=rms_err,
                rigor_tier=RigorTier.NUMERICAL_FLOAT64,
                description="Float64/complex128 RMS continuous-minus-quantized residual ||x - Q(x)||_2 / sqrt(N).",
            )
            metrics["quantization_relative_overhang"] = MetricValue(
                name="quantization_relative_overhang",
                value=rel_err,
                rigor_tier=RigorTier.NUMERICAL_FLOAT64,
                description="Relative L2 continuous-vs-quantized overhang ||x - Q(x)||_2 / ||x||_2 (preserving complex phase).",
            )
            metrics["quantization_max_overhang"] = MetricValue(
                name="quantization_max_overhang",
                value=max_err,
                rigor_tier=RigorTier.NUMERICAL_FLOAT64,
                description="Maximum pointwise continuous-vs-quantized discrepancy |x_t - Q(x_t)|.",
            )
            if bennett_ratio is not None:
                metrics["quantization_bennett_ratio"] = MetricValue(
                    name="quantization_bennett_ratio",
                    value=bennett_ratio,
                    rigor_tier=RigorTier.ASYMPTOTIC,
                    description="RMS overhang normalized by uniform Bennett noise floor q / sqrt(12).",
                )
            if max_err <= 1e-14:
                quant_score = 0.0
            else:
                quant_score = min(
                    1.0,
                    1.0 - math.exp(-5.0 * max(rel_err, rms_err / max(q_step or 1.0, 1e-12))),
                )
            witnesses["quantization_summary"] = {
                "rms_overhang": rms_err,
                "relative_overhang": rel_err,
                "max_overhang": max_err,
                "q_step": q_step,
                "bennett_ratio": bennett_ratio,
            }

        if thresholds is not None or q_step is not None:
            bf = _boundary_flip_sensitivity(cont_arr, thresholds=thresholds, q_step=q_step)
            metrics["threshold_min_boundary_margin"] = MetricValue(
                name="threshold_min_boundary_margin",
                value=bf["min_margin"],
                rigor_tier=RigorTier.NUMERICAL_FLOAT64,
                description="Minimum Euclidean distance from any sample to a decision/quantization boundary (float64).",
            )
            metrics["support_flip_sensitivity_1e-2"] = MetricValue(
                name="support_flip_sensitivity_1e-2",
                value=bf["flip_rates"]["1e-02"],
                rigor_tier=RigorTier.NUMERICAL_FLOAT64,
                description="Fraction of samples whose discrete support flips under epsilon = 1e-2 * scale (float64).",
            )
            metrics["support_flip_sensitivity_1e-4"] = MetricValue(
                name="support_flip_sensitivity_1e-4",
                value=bf["flip_rates"]["1e-04"],
                rigor_tier=RigorTier.NUMERICAL_FLOAT64,
                description="Fraction of samples whose discrete support flips under epsilon = 1e-4 * scale (float64).",
            )
            witnesses["boundary_flip_sensitivity"] = bf
            flip_score = min(
                1.0,
                0.5 * bf["flip_rates"]["1e-02"]
                + 0.3 * bf["flip_rates"]["1e-01"]
                + 0.2 * bf["flip_rates"]["1e-04"],
            )

    # 3. Exact base-b grid termination & outward-rounded mantissa overhang
    creal: ComputableReal | None = None
    exact_real: Fraction | mpmath.mpf | None = None
    base = 2
    if bundle.bit_stream is not None:
        base = bundle.bit_stream.base
        creal = extract_computable_real(bundle.bit_stream)
        exact_real = bundle.bit_stream.exact_real()
    if creal is None and bundle.real_sequence is not None:
        creal = extract_computable_real(bundle.real_sequence)
    if exact_real is None and bundle.real_sequence is not None:
        exact_real = bundle.real_sequence.exact_real()

    frac_val: Fraction | None = None
    if isinstance(exact_real, Fraction):
        frac_val = exact_real
    elif creal is not None and creal.exact_fraction is not None:
        frac_val = creal.exact_fraction

    scales = (8, 16, 32, 64)
    if frac_val is not None:
        terminates_on_grid = _fraction_terminates_in_base(frac_val, base)
        overhangs_exact: dict[str, Fraction] = {}
        overhangs_float: list[float] = []
        for k in scales:
            scaled = frac_val * (base**k)
            rem = scaled - math.floor(scaled)
            overhangs_exact[str(k)] = rem
            overhangs_float.append(float(rem))
        mean_mantissa_overhang = float(np.mean(overhangs_float))
        metrics["base_grid_mean_mantissa_overhang"] = MetricValue(
            name="base_grid_mean_mantissa_overhang",
            value=mean_mantissa_overhang,
            rigor_tier=RigorTier.NUMERICAL_FLOAT64,
            description=f"Float64 mean normalized base-{base} truncation overhang b^k x - floor(b^k x) across k={scales} (exact Fractions in witnesses).",
        )
        metrics["terminates_on_base_grid"] = MetricValue(
            name="terminates_on_base_grid",
            value=bool(terminates_on_grid),
            rigor_tier=RigorTier.EXACT,
            description=f"Exact prime-factor divisibility test: True iff exact Fraction terminates on a finite base-{base} grid.",
        )
        witnesses["grid_mantissa_overhangs_exact"] = overhangs_exact
        witnesses["grid_mantissa_overhangs"] = {str(k): v for k, v in zip(scales, overhangs_float)}
        real_overhang_score = (
            0.0
            if terminates_on_grid
            else min(1.0, 2.0 * min(mean_mantissa_overhang, 1.0 - mean_mantissa_overhang))
        )
    elif creal is not None:
        budget = PrecisionBudget.from_dps(bundle.dps, max(bundle.max_dps, bundle.dps))
        overhangs_float = []
        overhang_intervals: dict[str, dict[str, str]] = {}
        for k in scales:
            res_k = _creal_scale_overhang(creal, base, k, budget)
            if res_k is not None:
                mid_f, iv_dict = res_k
                overhangs_float.append(mid_f)
                overhang_intervals[str(k)] = iv_dict
        if overhangs_float:
            mean_mantissa_overhang = float(np.mean(overhangs_float))
            metrics["base_grid_mean_mantissa_overhang"] = MetricValue(
                name="base_grid_mean_mantissa_overhang",
                value=mean_mantissa_overhang,
                rigor_tier=RigorTier.NUMERICAL_FLOAT64,
                description=f"Float64 summary of certified mpmath.iv base-{base} overhang b^k x - floor(b^k x) across k={scales}.",
            )
            # Without an exact Fraction, finite-scale base-grid termination is undecidable
            metrics["terminates_on_base_grid"] = MetricValue(
                name="terminates_on_base_grid",
                value=None,
                rigor_tier=RigorTier.ASYMPTOTIC,
                description=f"None (undecidable from finite-scale interval checks for non-Fraction ComputableReal).",
            )
            witnesses["grid_mantissa_overhang_intervals"] = overhang_intervals
            witnesses["grid_mantissa_overhangs"] = {
                str(k): v for k, v in zip(scales, overhangs_float)
            }
            real_overhang_score = min(
                1.0, 2.0 * min(mean_mantissa_overhang, 1.0 - mean_mantissa_overhang)
            )
    elif isinstance(exact_real, mpmath.mpf):
        raw = exact_real._mpf_
        bits = max(int(raw[3]) if raw[1] else 53, 128)
        overhangs_float = []
        with mpmath.workprec(bits):
            for k in scales:
                scaled = exact_real * (mpmath.mpf(base) ** k)
                rem = scaled - mpmath.floor(scaled)
                overhangs_float.append(float(rem))
        mean_mantissa_overhang = float(np.mean(overhangs_float))
        metrics["base_grid_mean_mantissa_overhang"] = MetricValue(
            name="base_grid_mean_mantissa_overhang",
            value=mean_mantissa_overhang,
            rigor_tier=RigorTier.ASYMPTOTIC,
            description=f"Uncertified bare-mpf base-{base} truncation overhang across k={scales}.",
        )
        metrics["terminates_on_base_grid"] = MetricValue(
            name="terminates_on_base_grid",
            value=None,
            rigor_tier=RigorTier.ASYMPTOTIC,
            description="None (undecidable for bare uncertified mpmath.mpf).",
        )
        real_overhang_score = min(
            1.0, 2.0 * min(mean_mantissa_overhang, 1.0 - mean_mantissa_overhang)
        )

    components: list[tuple[float, float]] = []
    if em_score is not None:
        components.append((0.50, em_score))
    if quant_score is not None:
        components.append((0.25, quant_score))
    if flip_score is not None:
        components.append((0.25, flip_score))
    if not components and real_overhang_score is not None:
        components.append((1.0, real_overhang_score))

    if not components:
        return RegimeResult(
            regime="discretization",
            canonical_symbol="gamma",
            score=None,
            applicable=False,
            rigor_tier=RigorTier.NUMERICAL_FLOAT64,
            notes=["No continuous-to-discrete pair, thresholded sequence, or exact real value provided."],
        )

    total_w = sum(w for w, _ in components)
    score = sum(w * v for w, v in components) / total_w
    summary_tier = (
        RigorTier.NUMERICAL_FLOAT64
        if (em_score is not None or quant_score is not None or flip_score is not None)
        else RigorTier.ASYMPTOTIC
    )

    return RegimeResult(
        regime="discretization",
        canonical_symbol="gamma",
        score=score,
        applicable=True,
        rigor_tier=summary_tier,
        metrics=metrics,
        witnesses=witnesses,
        notes=notes,
    )
