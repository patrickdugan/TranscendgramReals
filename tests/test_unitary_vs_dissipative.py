"""Calibration separation tests: Unitary Rotation vs. Dissipative Contraction."""

from __future__ import annotations

import math

import pytest

from transcendgram import profile_builtin


@pytest.mark.parametrize("dim", [1, 2])
def test_unitary_rotation_zero_defect_zero_landauer_zero_ftle(dim: int) -> None:
    rep = profile_builtin("unitary_rotation", steps=1024, dim=dim)
    u = rep.regimes["unitary"]
    la = rep.regimes["landauer"]
    bif = rep.regimes["bifurcation"]

    assert u.metrics["unitary_defect_frobenius_max"].value < 1e-12
    assert u.metrics["max_relative_norm_drift"].value < 1e-12
    assert u.metrics["parseval_residual"].value < 1e-12
    assert u.score is not None and u.score > 0.95

    assert la.metrics["negative_singular_contraction_bits"].value < 1e-12
    assert la.metrics["net_volume_contraction_bits"].value < 1e-12
    assert la.score is not None and la.score < 1e-12

    assert abs(bif.metrics["ftle_max_nats"].value) < 1e-12
    assert bif.metrics["ftle_local_expansion_std"].value < 1e-12
    assert bif.score is not None and bif.score < 0.15


@pytest.mark.parametrize("scale,dim", [(0.5, 2), (0.75, 2), (0.5, 1)])
def test_dissipative_contraction_negative_ftle_and_positive_erasure(scale: float, dim: int) -> None:
    rep = profile_builtin("dissipative_contraction", scale=scale, steps=512, dim=dim)
    u = rep.regimes["unitary"]
    la = rep.regimes["landauer"]
    bif = rep.regimes["bifurcation"]

    expected_bits_erased = -dim * math.log2(scale)
    expected_ftle_nats = math.log(scale)

    assert u.metrics["unitary_defect_frobenius_max"].value > 0.1
    assert u.metrics["max_relative_norm_drift"].value > 0.9
    assert u.score is not None and u.score < 0.30

    assert la.metrics["negative_singular_contraction_bits"].value == pytest.approx(
        expected_bits_erased, rel=1e-6
    )
    assert la.metrics["landauer_erasure_nats_per_step"].value == pytest.approx(
        expected_bits_erased * math.log(2.0), rel=1e-6
    )
    assert la.score is not None and la.score > 0.50

    assert bif.metrics["ftle_max_nats"].value == pytest.approx(expected_ftle_nats, abs=1e-6)
    assert bif.metrics["ftle_max_nats"].value < 0.0
