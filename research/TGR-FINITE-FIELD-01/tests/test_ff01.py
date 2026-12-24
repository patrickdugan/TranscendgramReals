"""Pytest suite for TGR-FINITE-FIELD-01."""

from __future__ import annotations

import copy
import json
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.benchmark import generate_benchmark_splits, score_prediction
from src.ff import FiniteField, is_prime, prime_field
from src.operators import (
    apply_pow_factored_blocks,
    apply_pow_naive,
    apply_pow_unfactored_minpoly,
    char_poly,
    circulant_matrix,
    companion_matrix,
    decompose_operator_primary,
    linear_ca_matrix,
    mat_eval_poly,
    mat_zero,
    minimal_poly,
)
from src.poly import (
    build_poly_factor_cert,
    factor_berlekamp,
    factor_cz,
    factor_naive_trial,
    factor_sympy_baseline,
    factor_yz_queries,
    poly_deg,
    poly_from_ints,
    poly_from_json,
    poly_mul,
    poly_pow,
    poly_reconstruct,
    poly_sqf_list,
    poly_xgcd,
    rabin_is_irreducible,
)
from src.verify import verify_operator_decomp_cert, verify_poly_factor_cert


def test_field_arithmetic_extension_and_primality() -> None:
    assert is_prime(2) and is_prime(13) and is_prime(257)
    assert not is_prime(1) and not is_prime(9) and not is_prime(561)
    with pytest.raises(ValueError):
        FiniteField(2, (1, 0, 1))  # X^2 + 1 = (X + 1)^2 reducible over GF(2)
    F = FiniteField(3, (1, 0, 1))  # GF(9) = F_3[Z]/(Z^2 + 1)
    assert F.q == 9
    for a in F.iter_elements():
        if not F.is_zero(a):
            assert F.mul(a, F.inv(a)) == F.one
            assert F.pow(a, F.q - 1) == F.one


def test_all_factorizers_agree_prime_and_extension() -> None:
    cases = [
        (prime_field(2), [1, 1, 0, 1]),          # irred cubic
        (prime_field(2), [1, 0, 0, 0, 1]),       # (X+1)^4 (pure char 2)
        (prime_field(3), [1, 0, 0, 2]),          # X^3 + 2 = (X + 2)^3 over GF(3)
        (prime_field(5), [6, 0, -5, 0, 1]),      # X^4 - 5X^2 + 6
        (prime_field(7), [6, 0, -5, 0, 1]),
        (prime_field(11), [6, 0, -5, 0, 1]),
        (prime_field(23), [6, 0, -5, 0, 1]),
        (FiniteField(2, (1, 1, 1)), [[1, 1], [0, 0], [1, 0]]),  # X^2 + (1+Z) over GF(4)
        (FiniteField(3, (1, 0, 1)), [[1, 0], [0, 0], [0, 0], [1, 0]]),  # X^3 + 1 over GF(9)
    ]
    for F, coeffs in cases:
        g = poly_from_ints(F, coeffs)
        lc_yz, facs_yz, stats = factor_yz_queries(F, g)
        lc_b, facs_b = factor_berlekamp(F, g)
        lc_cz, facs_cz = factor_cz(F, g, seed=7)
        assert (lc_yz, facs_yz) == (lc_b, facs_b) == (lc_cz, facs_cz)
        assert stats.total_query_size <= stats.bound_2_s_minus_1
        cert = build_poly_factor_cert(F, g, lc_yz, facs_yz, "yz_queries")
        ok, msg = verify_poly_factor_cert(cert)
        assert ok, msg
        if F.is_prime_field:
            for sm in ("gf_factor", "gf_berlekamp", "gf_zassenhaus", "gf_shoup"):
                lc_s, facs_s = factor_sympy_baseline(F, g, sm)
                assert (lc_s, facs_s) == (lc_yz, facs_yz), f"mismatch with {sm}"
        if F.q <= 7 and poly_deg(g) <= 5:
            lc_n, facs_n = factor_naive_trial(F, g)
            assert (lc_n, facs_n) == (lc_yz, facs_yz)


def test_inseparable_extension_pth_power() -> None:
    # (X^2 + (1 + Z))^3 over GF(9): pure 3rd power, derivative identically 0!
    # Check: (1 + Z)^4 = (2Z)^2 = 4 Z^2 = -1 != 1 in GF(9), so -(1+Z) is nonsquare.
    F = FiniteField(3, (1, 0, 1))
    P = poly_from_ints(F, [[1, 1], [0, 0], [1, 0]])
    assert rabin_is_irreducible(F, P)
    H = poly_pow(F, P, 3)
    lc, sqf = poly_sqf_list(F, H)
    assert lc == F.one and sqf == [(P, 3)]
    lc_y, facs_y, stats = factor_yz_queries(F, H)
    assert (lc_y, facs_y) == (F.one, [(P, 3)])
    assert stats.leaf_contractions == 1
    assert stats.total_query_size == 0  # single distinct factor -> zero split queries!


def test_operator_primary_decomp_and_verifier_rejections() -> None:
    F = prime_field(2)
    A = linear_ca_matrix(F, 8, center=0, periodic=False)
    m_A = minimal_poly(F, A)
    c_A = char_poly(F, A)
    assert mat_eval_poly(F, m_A, A) == mat_zero(F, 8, 8)
    assert mat_eval_poly(F, c_A, A) == mat_zero(F, 8, 8)

    cert, stats = decompose_operator_primary(F, A, factor_method="yz_queries", include_idempotents=True)
    ok, msg = verify_operator_decomp_cert(cert)
    assert ok, msg
    assert stats["num_blocks"] >= 2

    # Inflated multiplicity must be rejected by zero-trust verifier.
    bad_mult = copy.deepcopy(cert)
    bad_mult["blocks"][0]["mult"] += 1
    ok_m, _ = verify_operator_decomp_cert(bad_mult)
    assert not ok_m

    # Corrupted idempotent must be rejected.
    bad_idem = copy.deepcopy(cert)
    bad_idem["idempotents"][0][0][0] = 1 - bad_idem["idempotents"][0][0][0]
    ok_i, _ = verify_operator_decomp_cert(bad_idem)
    assert not ok_i

    # Powering agreement.
    v = [F.elem(i % 2) for i in range(8)]
    k = 100003
    U = [[F.elem_from_json(x) for x in r] for r in cert["U"]]
    U_inv = [[F.elem_from_json(x) for x in r] for r in cert["U_inv"]]
    bmods = [
        (
            [[F.elem_from_json(x) for x in r] for r in b["block"]],
            poly_pow(F, poly_from_json(F, b["irred_poly"]), int(b["mult"])),
        )
        for b in cert["blocks"]
    ]
    assert apply_pow_naive(F, A, v, k) == apply_pow_unfactored_minpoly(F, m_A, A, v, k)
    assert apply_pow_naive(F, A, v, k) == apply_pow_factored_blocks(F, U, U_inv, bmods, v, k)


def test_benchmark_controls_and_partial_credit_gap() -> None:
    train, holdout, controls = generate_benchmark_splits(seed=20261224)
    assert len(train) == 36
    assert len(holdout) == 36
    assert len(controls) == 24
    # Every gold certificate passes zero-trust verification.
    for row in train + holdout:
        ok, msg = verify_poly_factor_cert(row["certificate"])
        assert ok, f"{row['id']}: {msg}"
    # Every tampered control fails exact certification while merged_reducible gets >= 0.50 partial credit.
    merged_partials = []
    for ctl in controls:
        sc = score_prediction(ctl["base_certificate"], ctl["tampered_certificate"])
        assert sc["exact_certified"] == 0.0, f"{ctl['id']} unexpectedly scored exact=1"
        if ctl["mutation"] == "merged_reducible":
            merged_partials.append(sc["partial_credit"])
    assert merged_partials and min(merged_partials) >= 0.5


def test_committed_fixtures_self_verify() -> None:
    fx = ROOT / "fixtures"
    if not (fx / "receipt.json").exists():
        pytest.skip("fixtures not generated yet")
    op_fx = json.loads((fx / "operators_fixture.json").read_text(encoding="utf-8"))
    for entry in op_fx:
        ok, msg = verify_operator_decomp_cert(entry["certificate"])
        assert ok, f"fixture {entry['name']}: {msg}"
    for fname in ("benchmark_train.jsonl", "benchmark_holdout.jsonl"):
        for line in (fx / fname).read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            ok, msg = verify_poly_factor_cert(row["certificate"])
            assert ok, f"{fname}/{row['id']}: {msg}"
    for line in (fx / "benchmark_controls.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        ok, _ = verify_poly_factor_cert(row["tampered_certificate"])
        assert not ok, f"control {row['id']} should fail verification"
