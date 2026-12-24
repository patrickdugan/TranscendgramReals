"""Structured finite-field linear operators and certified primary decomposition.

Covers:
- Matrix arithmetic over arbitrary F_{p^e}
- Characteristic-free characteristic polynomial (upper Hessenberg recurrence)
- Krylov minimal polynomial computation (exact, no factorization required)
- Certified primary block decomposition A = U diag(B_1, ..., B_s) U^{-1}
  via CRT Bezout idempotents E_i = t_i(A) v_i(A) where P_i(B_i)^{a_i} = 0
- Structured operator families (circulant, skew-circulant, LFSR companion,
  1D linear cellular automata Rule 90 / Rule 150, similarity-conjugated blocks,
  random dense negative control)
- Downstream operator powering comparison: naive matrix power vs unfactored
  minimal-polynomial powering vs factored CRT block powering.
"""

from __future__ import annotations

import random
from typing import Any, Sequence

from .ff import Elem, FiniteField, factor_int_small
from .poly import (
    Poly,
    factor_with_method,
    poly_add,
    poly_const,
    poly_deg,
    poly_eval,
    poly_from_ints,
    poly_monic,
    poly_mul,
    poly_one,
    poly_pow,
    poly_pow_mod,
    poly_quo,
    poly_sub,
    poly_to_json,
    poly_x,
    poly_xgcd,
)

Matrix = list[list[Elem]]
Vector = list[Elem]


def mat_zero(F: FiniteField, r: int, c: int) -> Matrix:
    z = F.zero
    return [[z] * c for _ in range(r)]


def mat_eye(F: FiniteField, n: int) -> Matrix:
    z, one = F.zero, F.one
    return [[one if i == j else z for j in range(n)] for i in range(n)]


def mat_add(F: FiniteField, A: Matrix, B: Matrix) -> Matrix:
    return [[F.add(aij, bij) for aij, bij in zip(ra, rb)] for ra, rb in zip(A, B)]


def mat_sub(F: FiniteField, A: Matrix, B: Matrix) -> Matrix:
    return [[F.sub(aij, bij) for aij, bij in zip(ra, rb)] for ra, rb in zip(A, B)]


def mat_scale(F: FiniteField, A: Matrix, s: Elem) -> Matrix:
    return [[F.mul(aij, s) for aij in row] for row in A]


def mat_mul(F: FiniteField, A: Matrix, B: Matrix) -> Matrix:
    m = len(A)
    k = len(A[0]) if m else 0
    n = len(B[0]) if B else 0
    z = F.zero
    C = [[z] * n for _ in range(m)]
    for i in range(m):
        row_a = A[i]
        row_c = C[i]
        for t in range(k):
            at = row_a[t]
            if at == z:
                continue
            row_b = B[t]
            for j in range(n):
                btj = row_b[j]
                if btj != z:
                    row_c[j] = F.add(row_c[j], F.mul(at, btj))
    return C


def mat_vec(F: FiniteField, A: Matrix, v: Vector) -> Vector:
    z = F.zero
    out: Vector = []
    for row in A:
        acc = z
        for aij, vj in zip(row, v):
            if aij != z and vj != z:
                acc = F.add(acc, F.mul(aij, vj))
        out.append(acc)
    return out


def mat_pow(F: FiniteField, A: Matrix, exp: int) -> Matrix:
    n = len(A)
    res = mat_eye(F, n)
    cur = [row[:] for row in A]
    e = exp
    while e > 0:
        if e & 1:
            res = mat_mul(F, res, cur)
        cur = mat_mul(F, cur, cur)
        e >>= 1
    return res


def mat_eval_poly(F: FiniteField, p: Poly, A: Matrix) -> Matrix:
    """Evaluate p(A) via Horner's method."""
    n = len(A)
    if not p:
        return mat_zero(F, n, n)
    acc = mat_scale(F, mat_eye(F, n), p[-1])
    for c in reversed(p[:-1]):
        acc = mat_mul(F, acc, A)
        if not F.is_zero(c):
            for i in range(n):
                acc[i][i] = F.add(acc[i][i], c)
    return acc


def mat_inv(F: FiniteField, A: Matrix) -> Matrix:
    n = len(A)
    z = F.zero
    one = F.one
    aug = [A[i][:] + [one if i == j else z for j in range(n)] for i in range(n)]
    for col in range(n):
        piv = None
        for r in range(col, n):
            if aug[r][col] != z:
                piv = r
                break
        if piv is None:
            raise ValueError("matrix is singular")
        aug[col], aug[piv] = aug[piv], aug[col]
        inv_p = F.inv(aug[col][col])
        aug[col] = [F.mul(v, inv_p) for v in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != z:
                fac = aug[r][col]
                aug[r] = [F.sub(aug[r][j], F.mul(fac, aug[col][j])) for j in range(2 * n)]
    return [row[n:] for row in aug]


def mat_col_basis(F: FiniteField, cols: Sequence[Vector]) -> list[Vector]:
    """Select a linearly independent subset of column vectors (in order)."""
    if not cols:
        return []
    n = len(cols[0])
    z = F.zero
    echelon: list[tuple[int, list[Elem]]] = []
    basis: list[Vector] = []
    for v in cols:
        w = v[:]
        for piv, row in echelon:
            fac = w[piv]
            if fac != z:
                w = [F.sub(w[i], F.mul(fac, row[i])) for i in range(n)]
        piv = next((i for i in range(n) if w[i] != z), None)
        if piv is not None:
            inv_p = F.inv(w[piv])
            w = [F.mul(x, inv_p) for x in w]
            echelon.append((piv, w))
            echelon.sort(key=lambda t: t[0])
            basis.append(v[:])
    return basis


def mat_from_cols(cols: Sequence[Vector]) -> Matrix:
    if not cols:
        return []
    n = len(cols[0])
    return [[cols[j][i] for j in range(len(cols))] for i in range(n)]


def mat_cols(A: Matrix) -> list[Vector]:
    if not A:
        return []
    n_cols = len(A[0])
    return [[A[i][j] for i in range(len(A))] for j in range(n_cols)]


def mat_block_diag(F: FiniteField, blocks: Sequence[Matrix]) -> Matrix:
    total = sum(len(b) for b in blocks)
    M = mat_zero(F, total, total)
    off = 0
    for b in blocks:
        sz = len(b)
        for i in range(sz):
            for j in range(sz):
                M[off + i][off + j] = b[i][j]
        off += sz
    return M


def mat_to_json(F: FiniteField, A: Matrix) -> list[list[int | list[int]]]:
    return [[F.elem_to_json(x) for x in row] for row in A]


def mat_from_json(F: FiniteField, raw: Sequence[Sequence[int | Sequence[int]]]) -> Matrix:
    return [[F.elem_from_json(x) for x in row] for row in raw]


# ---------------------------------------------------------------------------
# Characteristic-free characteristic polynomial (upper Hessenberg) & minpoly
# ---------------------------------------------------------------------------


def _hessenberg_form(F: FiniteField, A: Matrix) -> Matrix:
    """Similarity-reduce A to upper Hessenberg form over F (characteristic-free)."""
    n = len(A)
    H = [row[:] for row in A]
    z = F.zero
    for k in range(n - 2):
        piv = None
        for i in range(k + 1, n):
            if H[i][k] != z:
                piv = i
                break
        if piv is None:
            continue
        if piv != k + 1:
            # Swap rows k+1 and piv, then cols k+1 and piv.
            H[k + 1], H[piv] = H[piv], H[k + 1]
            for i in range(n):
                H[i][k + 1], H[i][piv] = H[i][piv], H[i][k + 1]
        inv_p = F.inv(H[k + 1][k])
        for i in range(k + 2, n):
            if H[i][k] != z:
                fac = F.mul(H[i][k], inv_p)
                # Row_i <- Row_i - fac * Row_{k+1}
                for j in range(k, n):
                    H[i][j] = F.sub(H[i][j], F.mul(fac, H[k + 1][j]))
                # Col_{k+1} <- Col_{k+1} + fac * Col_i (similarity transform!)
                for j in range(n):
                    H[j][k + 1] = F.add(H[j][k + 1], F.mul(fac, H[j][i]))
    return H


def char_poly(F: FiniteField, A: Matrix) -> Poly:
    """Exact characteristic polynomial det(X I - A) via upper Hessenberg recurrence."""
    n = len(A)
    if n == 0:
        return poly_one(F)
    H = _hessenberg_form(F, A)
    x = poly_x(F)
    # p[k] = det(X I_k - H[:k, :k])
    polys: list[Poly] = [poly_one(F)]
    for k in range(1, n + 1):
        # Expand along last column (k-1).
        lin = poly_sub(F, x, poly_const(F, H[k - 1][k - 1]))
        pk = poly_mul(F, lin, polys[k - 1])
        sub_prod = F.one
        for j in range(k - 2, -1, -1):
            sub_prod = F.mul(sub_prod, H[j + 1][j])
            if F.is_zero(sub_prod):
                break
            hij = H[j][k - 1]
            if not F.is_zero(hij):
                term = poly_mul(F, poly_const(F, F.neg(F.mul(sub_prod, hij))), polys[j])
                pk = poly_add(F, pk, term)
        polys.append(pk)
    return poly_monic(F, polys[n])[1]


def vector_minimal_poly(F: FiniteField, A: Matrix, v: Vector) -> Poly:
    """Least-degree monic polynomial p such that p(A) v = 0."""
    n = len(A)
    z = F.zero
    one = F.one
    if all(x == z for x in v):
        return poly_one(F)
    basis_rows: list[tuple[int, list[Elem], list[Elem]]] = []
    cur = v[:]
    for k in range(n + 1):
        w = cur[:]
        comb = [z] * (k + 1)
        comb[k] = one
        for piv, brow, bcomb in basis_rows:
            fac = w[piv]
            if fac != z:
                w = [F.sub(w[i], F.mul(fac, brow[i])) for i in range(n)]
                comb = [
                    F.sub(comb[i], F.mul(fac, bcomb[i] if i < len(bcomb) else z))
                    for i in range(k + 1)
                ]
        piv = next((i for i in range(n) if w[i] != z), None)
        if piv is None:
            return tuple(comb)
        inv_p = F.inv(w[piv])
        w = [F.mul(x, inv_p) for x in w]
        comb = [F.mul(x, inv_p) for x in comb]
        basis_rows.append((piv, w, comb))
        basis_rows.sort(key=lambda t: t[0])
        cur = mat_vec(F, A, cur)
    raise RuntimeError("vector minimal polynomial failed to terminate")


def minimal_poly(F: FiniteField, A: Matrix) -> Poly:
    """Exact minimal polynomial m_A(X) = lcm_i m_{A, e_i}(X)."""
    from .poly import poly_gcd

    n = len(A)
    lcm = poly_one(F)
    z, one = F.zero, F.one
    for i in range(n):
        ei = [one if j == i else z for j in range(n)]
        mi = vector_minimal_poly(F, A, ei)
        g = poly_gcd(F, lcm, mi)
        lcm = poly_mul(F, lcm, poly_quo(F, mi, g))
        if poly_deg(lcm) == n:
            break
    return poly_monic(F, lcm)[1]


# ---------------------------------------------------------------------------
# Companion & structured operator constructors
# ---------------------------------------------------------------------------


def companion_matrix(F: FiniteField, monic_p: Poly) -> Matrix:
    """Companion matrix C(p) whose char/min poly is monic_p (deg >= 1)."""
    d = poly_deg(monic_p)
    if d < 1 or monic_p[-1] != F.one:
        raise ValueError("companion matrix requires monic polynomial of degree >= 1")
    M = mat_zero(F, d, d)
    one = F.one
    for i in range(1, d):
        M[i][i - 1] = one
    for i in range(d):
        M[i][d - 1] = F.neg(monic_p[i])
    return M


def circulant_matrix(F: FiniteField, first_col: Sequence[Elem]) -> Matrix:
    n = len(first_col)
    return [[first_col[(i - j) % n] for j in range(n)] for i in range(n)]


def skew_circulant_matrix(F: FiniteField, first_col: Sequence[Elem], alpha: Elem) -> Matrix:
    """Multiplication by sum_i c_i X^i in F[X]/(X^n - alpha)."""
    n = len(first_col)
    M = mat_zero(F, n, n)
    for j in range(n):
        for i in range(n):
            idx = i - j
            if idx >= 0:
                M[i][j] = first_col[idx]
            else:
                M[i][j] = F.mul(alpha, first_col[idx + n])
    return M


def linear_ca_matrix(F: FiniteField, n: int, center: int, periodic: bool = False) -> Matrix:
    """1D linear cellular automaton over F: Rule 90 (center=0) or Rule 150 (center=1)."""
    M = mat_zero(F, n, n)
    one = F.one
    c = F.elem(center)
    for i in range(n):
        if center % F.p != 0:
            M[i][i] = c
        if i - 1 >= 0:
            M[i][i - 1] = one
        elif periodic and n > 1:
            M[i][n - 1] = one
        if i + 1 < n:
            M[i][i + 1] = one
        elif periodic and n > 1:
            M[i][0] = one
    return M


def random_invertible_matrix(F: FiniteField, n: int, seed: int) -> Matrix:
    rng = random.Random(seed)
    while True:
        M = [
            [tuple(rng.randrange(F.p) for _ in range(F.e)) for _ in range(n)]
            for _ in range(n)
        ]
        try:
            _ = mat_inv(F, M)
            return M
        except ValueError:
            continue


def random_dense_matrix(F: FiniteField, n: int, seed: int) -> Matrix:
    rng = random.Random(seed)
    return [
        [tuple(rng.randrange(F.p) for _ in range(F.e)) for _ in range(n)]
        for _ in range(n)
    ]


# ---------------------------------------------------------------------------
# Certified primary block decomposition of A in M_n(F)
# ---------------------------------------------------------------------------


def decompose_operator_primary(
    F: FiniteField,
    A: Matrix,
    factor_method: str = "yz_queries",
    seed: int = 0,
    include_idempotents: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Decompose A into certified primary invariant blocks A = U diag(B_i) U^{-1}.

    Returns (certificate_dict, stats_dict).
    """
    n = len(A)
    m_A = minimal_poly(F, A)
    lc, factors, fmeta = factor_with_method(F, m_A, factor_method, seed=seed)
    assert lc == F.one

    blocks: list[dict[str, Any]] = []
    all_cols: list[Vector] = []
    idempotents_json: list[list[list[int | list[int]]]] = []
    idempotents_mat: list[Matrix] = []
    block_mats: list[Matrix] = []

    for fi, ai in factors:
        pi_pow = poly_pow(F, fi, ai)
        vi = poly_quo(F, m_A, pi_pow)
        g, si, ti = poly_xgcd(F, pi_pow, vi)
        assert g == poly_one(F)
        # E_i = (t_i * v_i)(A) is projection onto ker(P_i(A)^{a_i}) along ker(v_i(A)).
        ei_poly = poly_mul(F, ti, vi)
        Ei = mat_eval_poly(F, ei_poly, A)
        idempotents_mat.append(Ei)
        if include_idempotents:
            idempotents_json.append(mat_to_json(F, Ei))
        basis_cols = mat_col_basis(F, mat_cols(Ei))
        if not basis_cols:
            raise RuntimeError("empty primary component (unexpected)")
        all_cols.extend(basis_cols)
        blocks.append(
            {
                "irred_poly": poly_to_json(F, fi),
                "mult": ai,
                "deg_prime_factors": [
                    [pr, ex] for pr, ex in factor_int_small(poly_deg(fi))
                ],
                "dim": len(basis_cols),
                "crt_s": poly_to_json(F, si),
                "crt_t": poly_to_json(F, ti),
            }
        )

    U = mat_from_cols(all_cols)
    U_inv = mat_inv(F, U)
    diag_A = mat_mul(F, mat_mul(F, U_inv, A), U)
    off = 0
    for blk in blocks:
        dim = blk["dim"]
        Bi = [row[off : off + dim] for row in diag_A[off : off + dim]]
        blk["block"] = mat_to_json(F, Bi)
        block_mats.append(Bi)
        off += dim

    pairwise_bezout: list[dict[str, Any]] = []
    for i in range(len(factors)):
        fi = factors[i][0]
        for j in range(i + 1, len(factors)):
            fj = factors[j][0]
            g, s, t = poly_xgcd(F, fi, fj)
            assert g == poly_one(F)
            pairwise_bezout.append(
                {
                    "i": i,
                    "j": j,
                    "s": poly_to_json(F, s),
                    "t": poly_to_json(F, t),
                }
            )

    cert: dict[str, Any] = {
        "schema": "tgr-ff01-operator-cert-v1",
        "field": F.to_spec(),
        "n": n,
        "operator": mat_to_json(F, A),
        "minimal_poly": poly_to_json(F, m_A),
        "algorithm": factor_method,
        "U": mat_to_json(F, U),
        "U_inv": mat_to_json(F, U_inv),
        "blocks": blocks,
        "pairwise_bezout": pairwise_bezout,
    }
    if include_idempotents:
        cert["idempotents"] = idempotents_json

    stats = {
        "minpoly_deg": poly_deg(m_A),
        "num_blocks": len(blocks),
        "block_dims": [b["dim"] for b in blocks],
        "max_block_dim": max(b["dim"] for b in blocks),
        "factor_meta": fmeta,
    }
    return cert, stats


# ---------------------------------------------------------------------------
# Operator powering baselines: A^k v
# ---------------------------------------------------------------------------


def apply_pow_naive(F: FiniteField, A: Matrix, v: Vector, k: int) -> Vector:
    Ak = mat_pow(F, A, k)
    return mat_vec(F, Ak, v)


def apply_pow_unfactored_minpoly(F: FiniteField, m_A: Poly, A: Matrix, v: Vector, k: int) -> Vector:
    """Compute A^k v = (X^k mod m_A)(A) v using Horner on vectors — NO factorization."""
    rk = poly_pow_mod(F, poly_x(F), k, m_A)
    if not rk:
        return [F.zero] * len(v)
    # Horner on vector: acc = r_d * v; acc = A * acc + r_j * v.
    acc = [F.mul(rk[-1], x) for x in v]
    for c in reversed(rk[:-1]):
        acc = mat_vec(F, A, acc)
        if not F.is_zero(c):
            acc = [F.add(ai, F.mul(c, xi)) for ai, xi in zip(acc, v)]
    return acc


def apply_pow_factored_blocks(
    F: FiniteField,
    U: Matrix,
    U_inv: Matrix,
    block_mods: Sequence[tuple[Matrix, Poly]],
    v: Vector,
    k: int,
) -> Vector:
    """Compute A^k v using precomputed primary block decomposition."""
    w = mat_vec(F, U_inv, v)
    out_w: Vector = []
    off = 0
    for Bi, mod_i in block_mods:
        dim = len(Bi)
        wi = w[off : off + dim]
        rk = poly_pow_mod(F, poly_x(F), k, mod_i)
        if not rk:
            out_w.extend([F.zero] * dim)
        else:
            acc = [F.mul(rk[-1], x) for x in wi]
            for c in reversed(rk[:-1]):
                acc = mat_vec(F, Bi, acc)
                if not F.is_zero(c):
                    acc = [F.add(ai, F.mul(c, xi)) for ai, xi in zip(acc, wi)]
            out_w.extend(acc)
        off += dim
    return mat_vec(F, U, out_w)
