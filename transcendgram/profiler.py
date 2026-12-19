"""Unified TranscendgramReals profiling orchestrator and table formatter."""

from __future__ import annotations

from typing import Any

from transcendgram.adapters import (
    ArtifactBundle,
    BitStreamAdapter,
    OperatorAdapter,
    RealSequenceAdapter,
    TrajectoryAdapter,
    coerce_to_bundle,
)
from transcendgram.analyzers import (
    analyze_automaticity,
    analyze_bifurcation,
    analyze_decoy,
    analyze_diophantine,
    analyze_discretization,
    analyze_incompressibility,
    analyze_landauer,
    analyze_unitary,
)
from transcendgram.generators import get_builtin
from transcendgram.schema import (
    CANONICAL_REGIME_KEYS,
    DEFAULT_GUARDRAILS,
    RegimeResult,
    RunMetadata,
    TranscendgramReport,
)

LIBRARY_VERSION = "0.1.5"


def _infer_window_length(bundle: ArtifactBundle) -> int:
    if bundle.bit_stream is not None:
        return len(bundle.bit_stream.digits())
    if bundle.trajectory is not None:
        return len(bundle.trajectory.states())
    if bundle.real_sequence is not None:
        return len(bundle.real_sequence.values())
    if bundle.operator is not None:
        return len(bundle.operator.matrices())
    return 0


def _collect_top_witnesses(regimes: dict[str, RegimeResult]) -> dict[str, Any]:
    """Lift key structural witnesses to the top-level report schema."""
    witnesses: dict[str, Any] = {}

    u = regimes["unitary"]
    if "unitary_defect_frobenius_max" in u.metrics:
        witnesses["unitary_defect_frobenius_max"] = u.metrics["unitary_defect_frobenius_max"].value
    if "dominant_frequencies" in u.witnesses:
        witnesses["dominant_frequencies"] = u.witnesses["dominant_frequencies"][:3]

    la = regimes["landauer"]
    if "negative_singular_contraction_bits" in la.metrics:
        witnesses["negative_singular_contraction_bits"] = la.metrics["negative_singular_contraction_bits"].value

    auto = regimes["automaticity"]
    if auto.applicable:
        witnesses["stammering_tuples"] = auto.witnesses.get("stammering_tuples", [])
        witnesses["dfao_state_count"] = auto.metrics["dfao_state_count"].value
        witnesses["max_unsat_p_over_n"] = auto.metrics["max_unsat_p_over_n"].value

    dio = regimes["diophantine"]
    if dio.applicable and "continued_fraction_terms" in dio.witnesses:
        witnesses["continued_fraction_terms"] = dio.witnesses["continued_fraction_terms"]
        if "badly_approximable_index" in dio.metrics:
            witnesses["badly_approximable_index"] = dio.metrics["badly_approximable_index"].value
        if "cf_used_prec_bits" in dio.metrics:
            witnesses["cf_used_prec_bits"] = dio.metrics["cf_used_prec_bits"].value

    dec = regimes["decoy"]
    if dec.applicable:
        witnesses["normality_vs_mdl_divergence"] = dec.metrics["normality_vs_mdl_divergence"].value
        witnesses["best_compressor"] = dec.witnesses.get("best_compressor")

    disc = regimes["discretization"]
    if disc.applicable and "euler_maclaurin" in disc.witnesses:
        witnesses["euler_maclaurin_remainder"] = disc.witnesses["euler_maclaurin"]["euler_maclaurin_remainder"]
        witnesses["euler_maclaurin_asymptotic_offset"] = disc.witnesses["euler_maclaurin"][
            "euler_maclaurin_asymptotic_offset"
        ]

    bif = regimes["bifurcation"]
    if bif.applicable:
        if "ftle_spectrum" in bif.witnesses:
            witnesses["ftle_spectrum"] = bif.witnesses["ftle_spectrum"]
        if "period_doubling_crossings" in bif.witnesses:
            witnesses["period_doubling_crossings"] = bif.witnesses["period_doubling_crossings"]
        if "feigenbaum_delta_estimates" in bif.witnesses:
            witnesses["feigenbaum_delta_estimates"] = bif.witnesses["feigenbaum_delta_estimates"]

    inc = regimes["incompressibility"]
    if inc.applicable:
        witnesses["empirical_min_description_ratio"] = inc.metrics["min_description_ratio"].value
        witnesses["nist_pass_fraction"] = inc.metrics["nist_pass_fraction"].value

    return witnesses


def profile(
    artifact: ArtifactBundle
    | BitStreamAdapter
    | RealSequenceAdapter
    | TrajectoryAdapter
    | OperatorAdapter,
    *,
    dps: int | None = None,
    max_dps: int | None = None,
    seed: int | str | None = None,
) -> TranscendgramReport:
    """Profile any Phase-1 bundle or Phase-2 adapter across all eight Transcendgram regimes."""
    bundle = coerce_to_bundle(
        artifact,
        dps=dps if dps is not None else 120,
        max_dps=max_dps if max_dps is not None else 4096,
        seed=seed,
    )
    if dps is not None:
        bundle.dps = dps
    if max_dps is not None:
        bundle.max_dps = max(max_dps, bundle.dps)
    else:
        bundle.max_dps = max(bundle.max_dps, bundle.dps)
    if seed is not None and bundle.seed is None:
        bundle.seed = seed

    regimes: dict[str, RegimeResult] = {
        "unitary": analyze_unitary(bundle),
        "landauer": analyze_landauer(bundle),
        "automaticity": analyze_automaticity(bundle),
        "diophantine": analyze_diophantine(bundle),
        "decoy": analyze_decoy(bundle),
        "discretization": analyze_discretization(bundle),
        "bifurcation": analyze_bifurcation(bundle),
        "incompressibility": analyze_incompressibility(bundle),
    }

    regime_vector = {k: regimes[k].score for k in CANONICAL_REGIME_KEYS}
    base = bundle.bit_stream.base if bundle.bit_stream is not None else 2
    meta = RunMetadata(
        library_version=LIBRARY_VERSION,
        artifact_name=bundle.name,
        artifact_kind=bundle.kind,
        seed=bundle.seed,
        dps=bundle.dps,
        max_dps=bundle.max_dps,
        base=base,
        window_length=_infer_window_length(bundle),
        extra=dict(bundle.metadata),
    )

    return TranscendgramReport(
        metadata=meta,
        regime_vector=regime_vector,
        regimes=regimes,
        witnesses=_collect_top_witnesses(regimes),
        guardrails=list(DEFAULT_GUARDRAILS),
    )


def profile_builtin(name: str, **kwargs: Any) -> TranscendgramReport:
    """Instantiate and profile a canonical built-in calibration constant or system."""
    bundle = get_builtin(name, **kwargs)
    return profile(bundle)


def _witness_oneliner(res: RegimeResult) -> str:
    if not res.applicable:
        return "n/a"
    r = res.regime
    m = res.metrics
    if r == "unitary":
        if "unitary_defect_frobenius_max" in m:
            return f"defect={m['unitary_defect_frobenius_max'].value:.2e}, C_spec={m['spectral_concentration'].value:.3f}"
        return f"C_spec={m['spectral_concentration'].value:.3f}, parseval={m['parseval_residual'].value:.1e}"
    if r == "landauer":
        if "negative_singular_contraction_bits" in m:
            return f"contraction={m['negative_singular_contraction_bits'].value:.3f} b/step"
        if "shannon_entropy_rate_h2" in m:
            return f"h2={m['shannon_entropy_rate_h2'].value:.3f} b/sym, drop={m['conditional_entropy_drop_multi'].value:.3f}"
        return "computed"
    if r == "automaticity":
        dfao = m["dfao_state_count"].value
        st = m["stammering_significant_count"].value
        pn = m["max_unsat_p_over_n"].value
        return f"p(n)/n={pn:.2f}, DFAO={dfao}, stammer={st}"
    if r == "diophantine":
        cf = res.witnesses.get("continued_fraction_terms", [])[:6]
        bai = m["badly_approximable_index"].value if "badly_approximable_index" in m else None
        cf_str = "[" + ",".join(str(x) for x in cf) + ("..." if len(res.witnesses.get("continued_fraction_terms", [])) > 6 else "]")
        if bai is not None:
            return f"CF={cf_str} rigid={bai:.3f}"
        return f"CF={cf_str}"
    if r == "decoy":
        norm = m["borel_normality_score"].value
        mdl = m["best_mdl_ratio"].value
        best = res.witnesses.get("best_compressor", "?")
        return f"norm={norm:.3f}, MDL={mdl:.3f} ({best})"
    if r == "discretization":
        if "euler_maclaurin_asymptotic_offset" in m:
            return f"EM_offset={m['euler_maclaurin_asymptotic_offset'].value:.6f}"
        if "quantization_relative_overhang" in m:
            return f"q_rel={m['quantization_relative_overhang'].value:.2e}"
        if "base_grid_mean_mantissa_overhang" in m:
            return f"grid_overhang={m['base_grid_mean_mantissa_overhang'].value:.3f}"
        return "computed"
    if r == "bifurcation":
        parts: list[str] = []
        if "ftle_max_nats" in m:
            parts.append(f"FTLE={m['ftle_max_nats'].value:.4f}")
        if "feigenbaum_delta_estimate" in m:
            parts.append(f"delta~{m['feigenbaum_delta_estimate'].value:.4f}")
        elif "period_doubling_crossings_detected" in m:
            parts.append(f"doublings={m['period_doubling_crossings_detected'].value}")
        elif "eigenvalue_dist_to_minus_one" in m:
            parts.append(f"d(-1)={m['eigenvalue_dist_to_minus_one'].value:.3f}")
        return ", ".join(parts) or "computed"
    if r == "incompressibility":
        mr = m["min_description_ratio"].value
        npf = m["nist_pass_fraction"].value
        return f"K_ub={mr:.3f}, NIST={npf:.2f}"
    return ""


def format_report_table(report: TranscendgramReport) -> str:
    """Render a concise ASCII Transcendgram profile table for terminal output."""
    meta = report.metadata
    lines = [
        f"Transcendgram Profile :: {meta.artifact_name} ({meta.artifact_kind})",
        f"  dps={meta.dps}  max_dps={meta.max_dps}  base={meta.base}  window={meta.window_length}  seed={meta.seed}",
        "-" * 98,
        f"{'Regime':<18} {'Symbol':<12} {'Score':>7}  {'RigorTier':<18} {'Key Structural Witness'}",
        "-" * 98,
    ]
    for key in CANONICAL_REGIME_KEYS:
        res = report.regimes[key]
        score_str = f"{res.score:7.4f}" if res.score is not None else "    n/a"
        lines.append(
            f"{res.regime:<18} {res.canonical_symbol:<12} {score_str}  "
            f"{res.rigor_tier.value:<18} {_witness_oneliner(res)}"
        )
    lines.append("-" * 98)
    return "\n".join(lines)
