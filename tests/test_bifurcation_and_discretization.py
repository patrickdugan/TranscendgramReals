"""Calibration tests: Bifurcation (Feigenbaum delta) and Discretization Snag (gamma)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from transcendgram import SimpleRealSequence, profile, profile_builtin
from transcendgram.analyzers.bifurcation import FEIGENBAUM_DELTA_REF


def test_logistic_sweep_detects_period_doubling_minus_one_and_feigenbaum_delta() -> None:
    rep = profile_builtin("logistic_sweep", steps=2048)
    bif = rep.regimes["bifurcation"]

    crossings = rep.witnesses["period_doubling_crossings"]
    # Build lookup by (from_period, to_period)
    by_pair = {(c["from_period"], c["to_period"]): c for c in crossings}

    assert (1, 2) in by_pair
    assert (2, 4) in by_pair
    assert (4, 8) in by_pair
    assert (8, 16) in by_pair

    # Exact known logistic period-doubling thresholds & eigenvalue crossing -1
    assert by_pair[(1, 2)]["mu"] == pytest.approx(3.0, abs=1e-5)
    assert by_pair[(2, 4)]["mu"] == pytest.approx(1.0 + math.sqrt(6.0), abs=1e-5)
    assert by_pair[(4, 8)]["mu"] == pytest.approx(3.54409036, abs=1e-5)
    assert by_pair[(8, 16)]["mu"] == pytest.approx(3.56440727, abs=1e-4)

    for pair in ((1, 2), (2, 4), (4, 8), (8, 16)):
        c = by_pair[pair]
        assert c["cycle_multiplier_at_crossing"] == pytest.approx(-1.0, abs=1e-4)
        assert c["multiplier_before"] > -1.0
        assert c["multiplier_after"] < -1.0

    # Feigenbaum scaling ratio estimate converges close to delta ~ 4.6692016
    delta_est = bif.metrics["feigenbaum_delta_estimate"].value
    assert delta_est == pytest.approx(FEIGENBAUM_DELTA_REF, rel=0.02)
    assert bif.score is not None and bif.score > 0.75


def test_logistic_regimes_periodic_vs_feigenbaum_vs_chaotic() -> None:
    rep_per = profile_builtin("logistic_periodic", steps=1024)
    rep_feig = profile_builtin("logistic_feigenbaum", steps=2048)
    rep_chaos = profile_builtin("logistic_chaotic", steps=2048)

    # Periodic (mu=3.2): negative FTLE, exact period 2
    assert rep_per.regimes["bifurcation"].metrics["ftle_max_nats"].value < -0.1
    assert rep_per.regimes["bifurcation"].metrics["detected_attractor_period"].value == 2
    assert rep_per.regime_vector["bifurcation"] < 0.2

    # Feigenbaum accumulation (mu_inf): FTLE near 0, high local expansion std
    assert abs(rep_feig.regimes["bifurcation"].metrics["ftle_max_nats"].value) < 0.05
    assert rep_feig.regimes["bifurcation"].metrics["ftle_local_expansion_std"].value > 0.3
    assert rep_feig.regime_vector["bifurcation"] > 0.5

    # Chaotic (mu=4.0): exact Lyapunov exponent ln(2) ~ 0.693147
    assert rep_chaos.regimes["bifurcation"].metrics["ftle_max_nats"].value == pytest.approx(
        math.log(2.0), abs=0.05
    )
    assert rep_chaos.regime_vector["bifurcation"] > 0.80


def test_euler_mascheroni_discretization_and_boundary_flip_sensitivity() -> None:
    rep_gamma = profile_builtin("gamma", n_digits=2048, dps=160, harmonic_n=2048)
    disc = rep_gamma.regimes["discretization"]

    # Exact Euler-Maclaurin asymptotic offset recovers gamma = 0.5772156649...
    gamma_ref = 0.5772156649015329
    assert disc.metrics["euler_maclaurin_asymptotic_offset"].value == pytest.approx(
        gamma_ref, abs=1e-6
    )
    assert disc.metrics["euler_maclaurin_trapezoidal_remainder"].value == pytest.approx(
        gamma_ref - 0.5, abs=1e-3
    )

    # Guardrail explicitly states open irrationality/transcendence status of gamma & delta
    guardrails_joined = " ".join(rep_gamma.guardrails).lower()
    assert "gamma" in guardrails_joined and "delta" in guardrails_joined
    assert "not proven irrational" in guardrails_joined

    # Dyadic rational 3/8 terminates cleanly on base-2 grid (zero overhang)
    rep_dyadic = profile_builtin("rational", p=3, q=8, base=2, n_digits=512)
    assert rep_dyadic.regimes["discretization"].metrics["terminates_on_base_grid"].value is True
    assert rep_dyadic.regime_vector["discretization"] == 0.0

    # Fragile near-threshold sequence vs well-separated grid-aligned sequence
    fragile = SimpleRealSequence(
        _name="boundary_hugging",
        _values=np.full(256, 0.50001, dtype=np.float64),
        _quantized_values=np.full(256, 0.5, dtype=np.float64),
        _thresholds=(0.5,),
        _quantization_step=0.1,
    )
    safe = SimpleRealSequence(
        _name="grid_aligned",
        _values=np.array([0.0, 1.0] * 128, dtype=np.float64),
        _quantized_values=np.array([0.0, 1.0] * 128, dtype=np.float64),
        _thresholds=(0.5,),
        _quantization_step=0.5,
    )
    rep_frag = profile(fragile)
    rep_safe = profile(safe)
    assert rep_frag.regimes["discretization"].metrics["support_flip_sensitivity_1e-2"].value == 1.0
    assert rep_safe.regimes["discretization"].metrics["support_flip_sensitivity_1e-2"].value == 0.0
    assert rep_frag.regime_vector["discretization"] > rep_safe.regime_vector["discretization"]
