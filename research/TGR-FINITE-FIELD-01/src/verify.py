"""Zero-trust independent certificate verifier for TGR-FINITE-FIELD-01.

Intentionally does NOT import any factorization algorithm (no Cantor-Zassenhaus,
no Berlekamp, no Ye-Zhang queries, no SymPy galoistools). Verifies certificates
solely via exact finite-field arithmetic, multiplication/reconstruction,
explicit Bezout coprimality witnesses, Rabin irreducibility checks (with
verified prime factorizations of degrees), and matrix similarity checks.
"""

from __future__ import annotations

from typing import Any

from .ff import FiniteField, is_prime
from .operators import (
    mat_add,
    mat_block_diag,
    mat_eval_poly,
    mat_eye,
    mat_from_json,
    mat_mul,
    mat_zero,
)
from .poly import (
    poly_add,
    poly_deg,
    poly_from_json,
    poly_gcd,
    poly_mul,
    poly_one,
    poly_pow,
    poly_pow_mod,
    poly_reconstruct,
    poly_sub,
    poly_x,
)


def _verify_degree_prime_factors(deg: int, pairs: list[list[int]]) -> tuple[bool, str, list[int]]:
    if deg < 1:
        return False, f"degree {deg} < 1", []
    if deg == 1:
        if pairs:
            return False, "degree 1 must have empty prime factorization", []
        return True, "ok", []
    prod = 1
    prev = 1
    primes: list[int] = []
    for item in pairs:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            return False, "malformed deg_prime_factors entry", []
        pr, ex = int(item[0]), int(item[1])
        if pr <= prev or ex < 1 or not is_prime(pr):
            return False, f"invalid prime factor entry {(pr, ex)}", []
        prev = pr
        prod *= pr**ex
        primes.append(pr)
    if prod != deg:
        return False, f"prime factorization product {prod} != degree {deg}", []
    return True, "ok", primes


def _verify_rabin_with_witness(F: FiniteField, poly, deg_prime_factors: list[list[int]]) -> tuple[bool, str]:
    d = poly_deg(poly)
    if d < 1:
        return False, "factor must have degree >= 1"
    if poly[-1] != F.one:
        return False, "factor is not monic"
    ok, msg, primes = _verify_degree_prime_factors(d, deg_prime_factors)
    if not ok:
        return False, msg
    if d == 1:
        return True, "ok"
    x = poly_x(F)
    q = F.q
    one = poly_one(F)
    for pr in primes:
        h = poly_pow_mod(F, x, q ** (d // pr), poly)
        if poly_gcd(F, poly, poly_sub(F, h, x)) != one:
            return False, f"reducible: nontrivial gcd with X^(q^({d}//{pr})) - X"
    h = poly_pow_mod(F, x, q**d, poly)
    if h != x:
        return False, f"reducible: X^(q^{d}) != X mod factor"
    return True, "ok"


def verify_poly_factor_cert(cert: dict[str, Any]) -> tuple[bool, str]:
    """Independently verify a polynomial factorization certificate."""
    try:
        if cert.get("schema") != "tgr-ff01-poly-cert-v1":
            return False, f"unexpected schema {cert.get('schema')!r}"
        F = FiniteField.from_spec(cert["field"], check_params=True)
        target = poly_from_json(F, cert["input_poly"])
        if not target:
            return False, "input polynomial must be nonzero"
        lc = F.elem_from_json(cert["lc"])
        if F.is_zero(lc):
            return False, "leading coefficient cannot be zero"
        raw_factors = cert["factors"]
        parsed_polys = []
        parsed_pairs = []
        for idx, entry in enumerate(raw_factors):
            fp = poly_from_json(F, entry["poly"])
            mult = int(entry["mult"])
            if mult < 1:
                return False, f"factor {idx} has nonpositive multiplicity {mult}"
            ok, msg = _verify_rabin_with_witness(F, fp, entry.get("deg_prime_factors", []))
            if not ok:
                return False, f"factor {idx} failed irreducibility check: {msg}"
            parsed_polys.append(fp)
            parsed_pairs.append((fp, mult))
        # Check distinctness.
        if len(set(parsed_polys)) != len(parsed_polys):
            return False, "duplicate irreducible factors in certificate"
        # Check pairwise Bezout coprimality witnesses.
        bez_list = cert.get("pairwise_bezout", [])
        expected_pairs = {(i, j) for i in range(len(parsed_polys)) for j in range(i + 1, len(parsed_polys))}
        seen_pairs: set[tuple[int, int]] = set()
        one = poly_one(F)
        for bw in bez_list:
            i, j = int(bw["i"]), int(bw["j"])
            if (i, j) not in expected_pairs or (i, j) in seen_pairs:
                return False, f"unexpected or duplicate bezout pair {(i, j)}"
            s = poly_from_json(F, bw["s"])
            t = poly_from_json(F, bw["t"])
            lhs = poly_add(F, poly_mul(F, s, parsed_polys[i]), poly_mul(F, t, parsed_polys[j]))
            if lhs != one:
                return False, f"invalid bezout witness for pair {(i, j)}"
            seen_pairs.add((i, j))
        if seen_pairs != expected_pairs:
            return False, "missing pairwise bezout witnesses"
        # Independent multiplication/reconstruction check.
        recon = poly_reconstruct(F, lc, parsed_pairs)
        if recon != target:
            return False, "reconstructed product does not match input polynomial"
        return True, "ok"
    except Exception as exc:  # noqa: BLE001
        return False, f"verification error: {type(exc).__name__}: {exc}"


def verify_operator_decomp_cert(cert: dict[str, Any]) -> tuple[bool, str]:
    """Independently verify a primary block decomposition certificate for A in M_n(F)."""
    try:
        if cert.get("schema") != "tgr-ff01-operator-cert-v1":
            return False, f"unexpected schema {cert.get('schema')!r}"
        F = FiniteField.from_spec(cert["field"], check_params=True)
        n = int(cert["n"])
        if n < 1:
            return False, "dimension n must be >= 1"
        A = mat_from_json(F, cert["operator"])
        U = mat_from_json(F, cert["U"])
        U_inv = mat_from_json(F, cert["U_inv"])
        if len(A) != n or any(len(r) != n for r in A):
            return False, "operator shape mismatch"
        if len(U) != n or any(len(r) != n for r in U):
            return False, "U shape mismatch"
        if len(U_inv) != n or any(len(r) != n for r in U_inv):
            return False, "U_inv shape mismatch"
        I_n = mat_eye(F, n)
        if mat_mul(F, U, U_inv) != I_n or mat_mul(F, U_inv, U) != I_n:
            return False, "U * U_inv != I or U_inv * U != I"

        m_A = poly_from_json(F, cert["minimal_poly"])
        if not m_A or m_A[-1] != F.one:
            return False, "minimal_poly must be monic nonzero"
        if mat_eval_poly(F, m_A, A) != mat_zero(F, n, n):
            return False, "minimal_poly(A) != 0"

        blocks = cert["blocks"]
        if not blocks:
            return False, "empty block list"
        parsed_irreds = []
        block_mats = []
        prim_pairs = []
        total_dim = 0
        for idx, blk in enumerate(blocks):
            fi = poly_from_json(F, blk["irred_poly"])
            ai = int(blk["mult"])
            dim = int(blk["dim"])
            if ai < 1 or dim < 1:
                return False, f"block {idx} has nonpositive mult or dim"
            ok, msg = _verify_rabin_with_witness(F, fi, blk.get("deg_prime_factors", []))
            if not ok:
                return False, f"block {idx} failed irreducibility check: {msg}"
            Bi = mat_from_json(F, blk["block"])
            if len(Bi) != dim or any(len(r) != dim for r in Bi):
                return False, f"block {idx} shape mismatch"
            pi_pow = poly_pow(F, fi, ai)
            if mat_eval_poly(F, pi_pow, Bi) != mat_zero(F, dim, dim):
                return False, f"block {idx} not annihilated by P_i(B_i)^{ai}"
            if ai > 1:
                pi_prev = poly_pow(F, fi, ai - 1)
                if mat_eval_poly(F, pi_prev, Bi) == mat_zero(F, dim, dim):
                    return False, f"block {idx} has inflated multiplicity {ai} (P_i(B_i)^{ai - 1} == 0)"
            elif mat_eval_poly(F, fi, Bi) != mat_zero(F, dim, dim):
                return False, f"block {idx} not annihilated by P_i(B_i)"
            parsed_irreds.append(fi)
            prim_pairs.append((fi, ai))
            block_mats.append(Bi)
            total_dim += dim

        if total_dim != n:
            return False, f"sum of block dims {total_dim} != n={n}"
        if len(set(parsed_irreds)) != len(parsed_irreds):
            return False, "duplicate irreducible factors across blocks"

        # Verify minimal_poly == prod P_i^{a_i}.
        if poly_reconstruct(F, F.one, prim_pairs) != m_A:
            return False, "product of P_i^{a_i} does not equal minimal_poly"

        # Verify pairwise Bezout coprimality witnesses.
        expected_pairs = {
            (i, j) for i in range(len(parsed_irreds)) for j in range(i + 1, len(parsed_irreds))
        }
        seen_pairs: set[tuple[int, int]] = set()
        one = poly_one(F)
        for bw in cert.get("pairwise_bezout", []):
            i, j = int(bw["i"]), int(bw["j"])
            if (i, j) not in expected_pairs or (i, j) in seen_pairs:
                return False, f"unexpected or duplicate bezout pair {(i, j)}"
            s = poly_from_json(F, bw["s"])
            t = poly_from_json(F, bw["t"])
            if poly_add(F, poly_mul(F, s, parsed_irreds[i]), poly_mul(F, t, parsed_irreds[j])) != one:
                return False, f"invalid bezout witness for pair {(i, j)}"
            seen_pairs.add((i, j))
        if seen_pairs != expected_pairs:
            return False, "missing pairwise bezout witnesses"

        # Independent similarity reconstruction check: A * U == U * block_diag(B_i).
        D = mat_block_diag(F, block_mats)
        if mat_mul(F, A, U) != mat_mul(F, U, D):
            return False, "similarity check A * U != U * block_diag(B_i) failed"

        # Verify CRT witnesses for each block's annihilator splitting.
        for idx, blk in enumerate(blocks):
            pi_pow = poly_pow(F, parsed_irreds[idx], int(blk["mult"]))
            other_pow = poly_one(F)
            for j, (fj, aj) in enumerate(prim_pairs):
                if j != idx:
                    other_pow = poly_mul(F, other_pow, poly_pow(F, fj, aj))
            si = poly_from_json(F, blk["crt_s"])
            ti = poly_from_json(F, blk["crt_t"])
            if poly_add(F, poly_mul(F, si, pi_pow), poly_mul(F, ti, other_pow)) != one:
                return False, f"block {idx} invalid CRT Bezout witness"

        # Optional explicit idempotent check (sum E_i = I, E_i^2 = E_i, E_i E_j = 0, A E_i = E_i A).
        if "idempotents" in cert:
            idems = [mat_from_json(F, raw_e) for raw_e in cert["idempotents"]]
            if len(idems) != len(blocks):
                return False, "idempotent count mismatch"
            Z_n = mat_zero(F, n, n)
            acc = Z_n
            for i, Ei in enumerate(idems):
                if len(Ei) != n or any(len(r) != n for r in Ei):
                    return False, f"idempotent {i} shape mismatch"
                if mat_mul(F, Ei, Ei) != Ei:
                    return False, f"idempotent {i} not idempotent (E_i^2 != E_i)"
                if mat_mul(F, A, Ei) != mat_mul(F, Ei, A):
                    return False, f"idempotent {i} does not commute with A"
                pi_pow = poly_pow(F, parsed_irreds[i], int(blocks[i]["mult"]))
                if mat_mul(F, mat_eval_poly(F, pi_pow, A), Ei) != Z_n:
                    return False, f"P_i(A)^{{a_i}} * E_i != 0 for block {i}"
                for j in range(i + 1, len(idems)):
                    if mat_mul(F, Ei, idems[j]) != Z_n:
                        return False, f"idempotents {i}, {j} not orthogonal"
                acc = mat_add(F, acc, Ei)
            if acc != I_n:
                return False, "idempotents do not sum to I"

        return True, "ok"
    except Exception as exc:  # noqa: BLE001
        return False, f"verification error: {type(exc).__name__}: {exc}"
