"""Phase 1.5 regression tests: interval soundness, lazy Mobius CF, float32 seal, and strict RigorTier.EXACT compliance."""

from __future__ import annotations

import json
import math
from fractions import Fraction
from typing import Any

import mpmath
import numpy as np
import pytest

from transcendgram import (
    CANONICAL_REGIME_KEYS,
    ArtifactBundle,
    ComputableReal,
    PrecisionBudget,
    RigorTier,
    SimpleBitStream,
    SimpleOperator,
    SimpleRealSequence,
    SimpleTrajectory,
    certified_fraction_interval,
    profile,
    profile_builtin,
    work_iv_prec,
)
from transcendgram._precision import dps_to_prec_bits, iv_width_le_pow2
from transcendgram.analyzers.bifurcation import analyze_bifurcation
from transcendgram.analyzers.unitary import analyze_unitary
from transcendgram.generators import (
    generate_euler_mascheroni,
    generate_phi,
    generate_pi,
    generate_rational,
    generate_sqrt2,
)
from transcendgram.schema import MetricValue, _to_json_safe


def _raw_mpf_to_fraction(raw: tuple[int, int, int, int]) -> Fraction:
    sign, man, exp, _bc = raw
    if man == 0:
        return Fraction(0, 1)
    val = Fraction(man << exp, 1) if exp >= 0 else Fraction(man, 1 << (-exp))
    return -val if sign else val


def test_rational_interval_strictly_outward_rounded() -> None:
    bundle = generate_rational(1, 7, base=2, n_digits=256)
    assert bundle.bit_stream is not None
    creal = bundle.bit_stream.computable_real()
    assert creal is not None
    assert creal.is_certified is True
    assert creal.exact_fraction == Fraction(1, 7)

    for prec_bits in (64, 200, 600):
        iv_val = creal.enclosure(prec_bits)
        a_raw, b_raw = iv_val._mpi_
        lo_f = _raw_mpf_to_fraction(a_raw)
        hi_f = _raw_mpf_to_fraction(b_raw)
        # Non-dyadic 1/7 must be strictly bracketed (never a degenerate [v, v] point interval)
        assert lo_f < Fraction(1, 7) < hi_f


def test_certified_euler_mascheroni_enclosure_contains_reference_and_shrinks() -> None:
    bundle = generate_euler_mascheroni(n_digits=512, dps=100, harmonic_n=256)
    assert bundle.bit_stream is not None
    creal = bundle.bit_stream.computable_real()
    assert creal is not None
    assert creal.is_certified is True

    widths: list[mpmath.mpf] = []
    for dps in (50, 160, 400):
        prec_bits = dps_to_prec_bits(dps)
        iv_val = creal.enclosure(prec_bits)
        assert iv_width_le_pow2(iv_val, prec_bits)

        with mpmath.workprec(prec_bits + 256):
            ref = +mpmath.euler
            lo = mpmath.mp.make_mpf(iv_val._mpi_[0])
            hi = mpmath.mp.make_mpf(iv_val._mpi_[1])
            assert lo <= ref <= hi
            widths.append(hi - lo)

    # Enclosure widths strictly shrink as precision grows from 50 -> 160 -> 400 dps
    assert widths[0] > widths[1] > widths[2] > 0


def test_lazy_mobius_cf_resumption_and_fuel_exhaustion() -> None:
    # Start with tiny initial_dps=20 and allow adaptive escalation up to max_dps=512
    for name, gen_fn, expected_prefix in [
        ("sqrt2", generate_sqrt2, [1] + [2] * 24),
        ("phi", generate_phi, [1] * 25),
        ("pi", generate_pi, [3, 7, 15, 1, 292, 1, 1, 1, 2, 1, 3, 1, 14]),
    ]:
        bundle = gen_fn(n_digits=256, dps=20, max_dps=512)
        rep = profile(bundle, dps=20, max_dps=512)
        dio = rep.regimes["diophantine"]

        init_bits = dps_to_prec_bits(20)
        used_bits = dio.metrics["cf_used_prec_bits"].value
        assert used_bits > init_bits, f"{name}: expected adaptive escalation beyond {init_bits} bits"
        assert dio.witnesses["cf_refinements_used"] >= 1
        assert dio.metrics["certified_enclosure"].value is True
        assert dio.metrics["cf_fuel_exhausted"].value is False

        cf_terms = rep.witnesses["continued_fraction_terms"]
        assert cf_terms[: len(expected_prefix)] == expected_prefix

    # Tight fuel cap (max_dps=30) on sqrt2 must exhaust fuel cleanly and mark rationality undecidable (None)
    tight_bundle = generate_sqrt2(n_digits=256, dps=15, max_dps=30)
    tight_rep = profile(tight_bundle, dps=15, max_dps=30)
    tight_dio = tight_rep.regimes["diophantine"]
    assert tight_dio.metrics["cf_fuel_exhausted"].value is True
    assert tight_dio.metrics["cf_terminates_rational"].value is None

    # Constructed near-rational x = 1/3 + 10^-200 under max_dps=30 must also exhaust fuel -> None
    def _near_rational_enc(prec_bits: int) -> Any:
        with work_iv_prec(prec_bits + 32):
            return certified_fraction_interval(Fraction(1, 3), prec_bits + 32) + (
                mpmath.iv.mpf(10) ** (-200)
            )

    near_creal = ComputableReal(enclosure_fn=_near_rational_enc, is_certified=True, label="near_1_3")
    near_stream = SimpleBitStream(
        _name="near_1_3",
        _digits=(0, 1) * 64,
        _base=2,
        _computable_real=near_creal,
    )
    near_rep = profile(
        ArtifactBundle(name="near_1_3", kind="near_rational", bit_stream=near_stream, dps=15, max_dps=30)
    )
    assert near_rep.regimes["diophantine"].metrics["cf_fuel_exhausted"].value is True
    assert near_rep.regimes["diophantine"].metrics["cf_terminates_rational"].value is None


def test_bare_mpf_without_computable_real_is_downgraded_and_uncertified() -> None:
    with mpmath.workdps(80):
        bare_pi = +mpmath.pi
    stream = SimpleBitStream(
        _name="bare_pi",
        _digits=(0, 0, 1, 0, 0, 1, 0, 0) * 16,
        _base=2,
        _exact_real=bare_pi,
    )
    rep = profile(stream)
    dio = rep.regimes["diophantine"]
    assert dio.metrics["certified_enclosure"].value is False
    assert dio.metrics["cf_terminates_rational"].value is None
    assert dio.metrics["cf_certified_term_count"].rigor_tier == RigorTier.ASYMPTOTIC
    assert dio.metrics["cf_max_partial_quotient"].rigor_tier == RigorTier.ASYMPTOTIC


def test_float32_and_complex64_passthrough_sealed() -> None:
    theta = 0.7
    t = np.arange(128, dtype=np.float64)
    rot64 = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]], dtype=np.float64)
    rot32 = rot64.astype(np.float32)
    v0_32 = np.array([1.0, 0.0], dtype=np.float32)
    states32 = np.stack([np.cos(theta * t), np.sin(theta * t)], axis=1).astype(np.float32)
    jacs32 = np.repeat(rot32[None, :, :], 127, axis=0)
    cseq64 = np.exp(1j * theta * t).astype(np.complex64)

    # Reference Simple* wrappers must upcast immediately in __post_init__
    op = SimpleOperator(_name="op32", _matrices=(rot32,), _initial_state=v0_32)
    assert op.matrices()[0].dtype == np.float64
    assert op.initial_state() is not None and op.initial_state().dtype == np.float64

    traj = SimpleTrajectory(_name="traj32", _states=states32, _jacobians=jacs32)
    assert traj.states().dtype == np.float64
    assert traj.jacobians() is not None and traj.jacobians().dtype == np.float64

    rseq = SimpleRealSequence(_name="cseq64", _values=cseq64)
    assert rseq.values().dtype == np.complex128

    # Custom third-party Phase-2 adapter returning raw float32 must also be upcast inside analyzers
    class _RawFloat32Trajectory:
        @property
        def name(self) -> str:
            return "raw_f32_traj"

        def states(self) -> np.ndarray:
            return states32

        def jacobians(self) -> np.ndarray:
            return jacs32

        def quantized_states(self) -> None:
            return None

        def thresholds(self) -> None:
            return None

        def parameter_sweep(self) -> None:
            return None

        def metadata(self) -> dict[str, Any]:
            return {}

    rep_custom = profile(_RawFloat32Trajectory())
    rep_wrapped = profile(traj)
    assert rep_custom.regimes["unitary"].metrics["parseval_residual"].value == pytest.approx(
        rep_wrapped.regimes["unitary"].metrics["parseval_residual"].value, abs=1e-12
    )
    assert rep_custom.regimes["bifurcation"].metrics["ftle_max_nats"].value == pytest.approx(
        rep_wrapped.regimes["bifurcation"].metrics["ftle_max_nats"].value, abs=1e-12
    )


def test_discretization_large_dyadic_fraction_and_complex_phase_residual() -> None:
    # Fraction(1, 2**65) terminates on a finite base-2 grid (exceeding k=64 finite scale check!)
    dyadic_65 = generate_rational(1, 1 << 65, base=2, n_digits=128)
    rep_b2 = profile(dyadic_65)
    disc_b2 = rep_b2.regimes["discretization"]
    assert disc_b2.metrics["terminates_on_base_grid"].value is True
    assert disc_b2.metrics["terminates_on_base_grid"].rigor_tier == RigorTier.EXACT
    assert disc_b2.score == 0.0

    # Same Fraction(1, 2**65) does NOT terminate in base 3
    dyadic_65_b3 = generate_rational(1, 1 << 65, base=3, n_digits=128)
    rep_b3 = profile(dyadic_65_b3)
    assert rep_b3.regimes["discretization"].metrics["terminates_on_base_grid"].value is False
    assert rep_b3.regimes["discretization"].metrics["terminates_on_base_grid"].rigor_tier == RigorTier.EXACT

    # Complex quantization pure phase rotation (1.0 + 0j vs 0.0 + 1j): |1 - 1j| == sqrt(2)
    cseq = SimpleRealSequence(
        _name="complex_phase_quant",
        _values=np.array([1.0 + 0.0j, 1.0 + 0.0j], dtype=np.complex128),
        _quantized_values=np.array([0.0 + 1.0j, 0.0 + 1.0j], dtype=np.complex128),
    )
    rep_c = profile(cseq)
    disc_c = rep_c.regimes["discretization"]
    assert disc_c.metrics["quantization_rms_overhang"].value == pytest.approx(math.sqrt(2.0), rel=1e-12)
    assert disc_c.metrics["quantization_max_overhang"].value == pytest.approx(math.sqrt(2.0), rel=1e-12)
    assert disc_c.metrics["quantization_relative_overhang"].value == pytest.approx(math.sqrt(2.0), rel=1e-12)
    assert disc_c.score is not None and disc_c.score > 0.9


def test_rank_deficiency_subsampling_disclosure_and_backward_cusum() -> None:
    # Rank-deficient operator explicitly flags rank_deficient=True and zero_singular_value_count=1
    proj = SimpleOperator(
        _name="rank_deficient_proj",
        _matrices=(np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.float64),),
    )
    rep_p = profile(proj)
    la = rep_p.regimes["landauer"]
    assert la.witnesses["rank_deficient"] is True
    assert la.witnesses["zero_singular_value_count"] == 1
    assert la.metrics["negative_singular_contraction_bits"].rigor_tier == RigorTier.NUMERICAL_FLOAT64

    # Subsampling disclosure when steps > max_exact_steps
    n_steps = 64
    jacs = np.repeat(np.eye(2, dtype=np.float64)[None, :, :], n_steps, axis=0)
    states = np.ones((n_steps + 1, 2), dtype=np.float64)
    bundle = ArtifactBundle(
        name="subsampled_test",
        trajectory=SimpleTrajectory(_name="sub_traj", _states=states, _jacobians=jacs),
    )
    u_sub = analyze_unitary(bundle, max_exact_steps=16)
    assert u_sub.witnesses["subsampled"] is True
    assert u_sub.witnesses["sample_stride"] == 4
    assert u_sub.metrics["unitary_defect_frobenius_max"].rigor_tier == RigorTier.ASYMPTOTIC

    b_sub = analyze_bifurcation(bundle, max_exact_steps=16)
    assert b_sub.witnesses["subsampled"] is True
    assert b_sub.witnesses["sample_stride"] == 4
    assert b_sub.metrics["jacobian_spectral_radius_mean"].rigor_tier == RigorTier.ASYMPTOTIC

    # NIST Cumulative Sums exposes BOTH forward and backward p-values and uses min
    rep_om = profile_builtin("omega_proxy", n_digits=2048, seed=0, dps=120)
    nist = rep_om.regimes["incompressibility"].witnesses["nist_battery"]
    assert "cumulative_sums_forward" in nist
    assert "cumulative_sums_backward" in nist
    assert nist["p_values"]["cumulative_sums"] == min(
        nist["cumulative_sums_forward"], nist["cumulative_sums_backward"]
    )


def test_schema_json_serialization_preserves_full_mpf_and_iv_precision_under_ambient_dps15() -> None:
    with mpmath.workdps(160):
        pi_160 = +mpmath.pi
    iv_1_7 = certified_fraction_interval(Fraction(1, 7), prec_bits=560)

    # Confirm ambient context is default 15 dps
    assert mpmath.mp.dps == 15

    mv_mpf = MetricValue(name="pi_160", value=pi_160, rigor_tier=RigorTier.ASYMPTOTIC)
    mv_iv = MetricValue(name="iv_1_7", value=iv_1_7, rigor_tier=RigorTier.EXACT)

    s_mpf = mv_mpf.to_dict()["value"]
    assert isinstance(s_mpf, str)
    # Must preserve >= 160 significant digits rather than truncating to 15
    assert len(s_mpf.replace(".", "")) >= 160
    assert s_mpf.startswith("3.14159265358979323846264338327950288419716939937510")

    d_iv = mv_iv.to_dict()["value"]
    assert isinstance(d_iv, dict) and "lo" in d_iv and "hi" in d_iv
    assert len(d_iv["lo"].replace(".", "")) >= 160
    assert len(d_iv["hi"].replace(".", "")) >= 160
    assert d_iv["lo"] != d_iv["hi"]

    # Round-trip JSON serializability check
    encoded = json.dumps(_to_json_safe({"pi": pi_160, "iv": iv_1_7}))
    parsed = json.loads(encoded)
    assert parsed["pi"] == s_mpf
    assert parsed["iv"] == d_iv


def test_strict_rigor_tier_exact_audit_across_canonical_panel() -> None:
    """Enforce that NO float64 linear algebra, float summary, heuristic score, or subsampled metric carries EXACT."""
    panel = [
        ("rational", {"n_digits": 512, "dps": 100}),
        ("sqrt2", {"n_digits": 512, "dps": 100}),
        ("phi", {"n_digits": 512, "dps": 100}),
        ("tau", {"n_digits": 1024, "dps": 100}),
        ("C_2", {"n_digits": 1024, "dps": 100}),
        ("gamma", {"n_digits": 512, "dps": 100, "harmonic_n": 256}),
        ("omega_proxy", {"n_digits": 1024, "seed": 0, "dps": 100}),
        ("unitary_rotation", {"steps": 256}),
        ("dissipative_contraction", {"scale": 0.75, "steps": 256}),
        ("logistic_chaotic", {"steps": 512}),
    ]

    forbidden_exact_regimes = {"unitary", "landauer", "bifurcation", "incompressibility"}

    for name, kw in panel:
        rep = profile_builtin(name, **kw)
        for key in CANONICAL_REGIME_KEYS:
            res = rep.regimes[key]
            # Composite heuristic axis score is NEVER RigorTier.EXACT
            assert res.rigor_tier != RigorTier.EXACT, (
                f"{name}.{key}: composite RegimeResult.rigor_tier must never be EXACT"
            )
            for mname, mv in res.metrics.items():
                if mv.rigor_tier == RigorTier.EXACT:
                    assert key not in forbidden_exact_regimes, (
                        f"{name}.{key}.{mname}: regime {key!r} must not emit EXACT float64/proxy metric"
                    )
                    # EXACT metrics must strictly be exact int, bool, Fraction, or None (never float)
                    assert not isinstance(mv.value, (float, np.floating)), (
                        f"{name}.{key}.{mname}: float metric ({mv.value!r}) must not be tagged EXACT"
                    )
                    assert isinstance(mv.value, (int, bool, Fraction, type(None))), (
                        f"{name}.{key}.{mname}: unexpected EXACT value type {type(mv.value).__name__}"
                    )
