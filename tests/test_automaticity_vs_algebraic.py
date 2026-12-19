"""Calibration separation tests: Automaticity (tau) vs. Algebraic (sqrt(2), phi) vs. Rational."""

from __future__ import annotations

from fractions import Fraction

from transcendgram import RigorTier, profile_builtin
from transcendgram.analyzers.automaticity import compute_factor_complexity


def _brlek_thue_morse_p(n: int) -> int:
    """Exact Brlek (1989) / de Luca-Varricchio (1989) factor complexity of Thue-Morse."""
    if n == 1:
        return 2
    if n == 2:
        return 4
    # Write n = 2^r + q with 0 < q <= 2^r
    r = (n - 1).bit_length() - 1
    two_r = 1 << r
    q = n - two_r
    if q <= (two_r >> 1):
        return 3 * two_r + 4 * (q - 1)
    return 4 * two_r + 2 * (q - 1)


def test_thue_morse_exact_brlek_complexity_and_dfao_collapse() -> None:
    rep = profile_builtin("tau", n_digits=4096, dps=160)
    auto = rep.regimes["automaticity"]
    assert auto.applicable

    # Exact Brlek factor complexity match for n = 1..16
    p_of_n = auto.witnesses["p_of_n"]
    for n in range(1, 17):
        assert p_of_n[str(n)] == _brlek_thue_morse_p(n), f"Mismatch at n={n}"

    # Linear complexity p(n)/n <= 10/3 and exact 2-state minimal DFAO collapse
    assert auto.metrics["max_unsat_p_over_n"].value <= 10.0 / 3.0 + 1e-9
    assert auto.metrics["linear_complexity_indicator"].value is True
    assert auto.metrics["is_eventually_periodic"].value is False
    assert auto.metrics["dfao_collapsed"].value is True
    assert auto.metrics["dfao_state_count"].value == 2
    assert auto.metrics["dfao_collapsed"].rigor_tier == RigorTier.EXACT

    # Valid non-periodic Adamczewski-Bugeaud stammering witnesses across multiple dyadic scales
    assert auto.metrics["adamczewski_bugeaud_witness_found"].value is True
    assert auto.metrics["stammering_distinct_dyadic_scales"].value >= 4
    assert auto.metrics["stammering_max_excess_match"].value >= 512
    stammers = auto.witnesses["stammering_tuples"]
    assert len(stammers) >= 4
    for w in stammers:
        assert w["w"] >= Fraction(3, 2)
        assert w["lead_ratio"] <= Fraction(4, 1)

    # High automaticity score, low Diophantine rigidity
    assert auto.score is not None and auto.score >= 0.95
    dio = rep.regimes["diophantine"]
    assert dio.score is not None and dio.score < 0.15


def test_sqrt2_and_phi_superlinear_complexity_and_diophantine_rigidity() -> None:
    rep_sqrt2 = profile_builtin("sqrt2", n_digits=4096, dps=160)
    rep_phi = profile_builtin("phi", n_digits=4096, dps=160)
    rep_pi = profile_builtin("pi", n_digits=2048, dps=160)
    rep_rat = profile_builtin("rational", p=1, q=7, base=2, n_digits=2048, dps=120)

    # sqrt(2): superlinear p(n)/n, fails DFAO collapse, zero significant stammering
    auto_s2 = rep_sqrt2.regimes["automaticity"]
    assert auto_s2.metrics["max_unsat_p_over_n"].value > 30.0
    assert auto_s2.metrics["linear_complexity_indicator"].value is False
    assert auto_s2.metrics["dfao_collapsed"].value is False
    assert auto_s2.metrics["dfao_state_count"].value is None
    assert auto_s2.metrics["adamczewski_bugeaud_witness_found"].value is False
    assert auto_s2.score is not None and auto_s2.score < 0.10

    # Exact interval-certified continued fractions
    cf_s2 = rep_sqrt2.witnesses["continued_fraction_terms"]
    assert cf_s2[0] == 1
    assert all(a == 2 for a in cf_s2[1:25]), f"Unexpected sqrt(2) CF terms: {cf_s2[:25]}"

    cf_phi = rep_phi.witnesses["continued_fraction_terms"]
    assert all(a == 1 for a in cf_phi[:25]), f"Unexpected phi CF terms: {cf_phi[:25]}"

    # Diophantine rigidity ordering: phi (Hurwitz max) > sqrt(2) > pi > rational (0)
    bai_phi = rep_phi.regimes["diophantine"].metrics["badly_approximable_index"].value
    bai_s2 = rep_sqrt2.regimes["diophantine"].metrics["badly_approximable_index"].value
    bai_pi = rep_pi.regimes["diophantine"].metrics["badly_approximable_index"].value
    bai_rat = rep_rat.regimes["diophantine"].metrics["badly_approximable_index"].value

    assert bai_phi > 0.97
    assert 0.75 < bai_s2 < 0.85
    assert bai_pi < 0.02
    assert bai_rat == 0.0

    assert rep_phi.regime_vector["diophantine"] > rep_sqrt2.regime_vector["diophantine"] > 0.75
    assert rep_rat.regime_vector["diophantine"] == 0.0

    # Rational must be explicitly flagged periodic & terminating CF
    assert rep_rat.regimes["automaticity"].metrics["is_eventually_periodic"].value is True
    assert rep_rat.regimes["automaticity"].metrics["adamczewski_bugeaud_witness_found"].value is False
    assert rep_rat.regimes["diophantine"].metrics["cf_terminates_rational"].value is True
    assert rep_rat.witnesses["continued_fraction_terms"] == [0, 7]


def test_factor_complexity_exact_periodic_bound() -> None:
    # Periodic 001001001... has exact p(n) = 3 for all n >= 2
    digits = tuple(([0, 0, 1] * 200))
    fc = compute_factor_complexity(digits, base=2, max_n=12)
    assert fc["p_of_n"][1] == 2
    for n in range(2, 13):
        assert fc["p_of_n"][n] == 3
