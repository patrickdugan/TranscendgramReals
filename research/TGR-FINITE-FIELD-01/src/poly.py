"""Univariate polynomials and exact factorization over F_q = F_{p^e}.

Implements:
- Core polynomial arithmetic (strip, add, sub, mul, divmod, gcd, xgcd, pow_mod, deriv)
- Squarefree decomposition handling characteristic p (via inverse Frobenius contraction)
- Distinct-degree factorization (DDF) + Cantor-Zassenhaus equal-degree factorization (EDF)
- Deterministic Berlekamp factorization over arbitrary F_q
- Ye & Zhang (Dec 2026) Lemma `lem::queries` + `lem::enumeration`:
  fixed-algebra kernel of z -> z^q on F[X]/(G) *before* squarefree decomposition,
  minimal-polynomial splitting via small-field enumeration, primary-leaf p-power contraction,
  plus exact query-size accounting verifying sum(n_i) <= 2(s - 1)
- Rabin irreducibility check and explicit Bezout/primality certificate construction
- Optional SymPy galoistools baselines for prime fields F_p
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Sequence

from .ff import Elem, FiniteField, factor_int_small

Poly = tuple[Elem, ...]  # Low-to-high coefficients; zero polynomial is ()


def poly_strip(F: FiniteField, a: Sequence[Elem]) -> Poly:
    vals = list(a)
    z = F.zero
    while vals and vals[-1] == z:
        vals.pop()
    return tuple(vals)


def poly_from_ints(F: FiniteField, coeffs: Sequence[int | Sequence[int]]) -> Poly:
    return poly_strip(F, [F.elem(c) for c in coeffs])


def poly_to_json(F: FiniteField, a: Poly) -> list[int | list[int]]:
    return [F.elem_to_json(c) for c in a]


def poly_from_json(F: FiniteField, raw: Sequence[int | Sequence[int]]) -> Poly:
    return poly_strip(F, [F.elem_from_json(c) for c in raw])


def poly_deg(a: Poly) -> int:
    return len(a) - 1


def poly_is_zero(a: Poly) -> bool:
    return len(a) == 0


def poly_one(F: FiniteField) -> Poly:
    return (F.one,)


def poly_x(F: FiniteField) -> Poly:
    return (F.zero, F.one)


def poly_const(F: FiniteField, c: Elem) -> Poly:
    return () if F.is_zero(c) else (c,)


def poly_lc(F: FiniteField, a: Poly) -> Elem:
    return F.zero if not a else a[-1]


def poly_monic(F: FiniteField, a: Poly) -> tuple[Elem, Poly]:
    if not a:
        return F.zero, ()
    lc = a[-1]
    if lc == F.one:
        return lc, a
    inv_lc = F.inv(lc)
    return lc, tuple(F.mul(c, inv_lc) for c in a)


def poly_add(F: FiniteField, a: Poly, b: Poly) -> Poly:
    n = max(len(a), len(b))
    z = F.zero
    res = [F.add(a[i] if i < len(a) else z, b[i] if i < len(b) else z) for i in range(n)]
    return poly_strip(F, res)


def poly_sub(F: FiniteField, a: Poly, b: Poly) -> Poly:
    n = max(len(a), len(b))
    z = F.zero
    res = [F.sub(a[i] if i < len(a) else z, b[i] if i < len(b) else z) for i in range(n)]
    return poly_strip(F, res)


def poly_scale(F: FiniteField, a: Poly, c: Elem) -> Poly:
    if not a or F.is_zero(c):
        return ()
    if c == F.one:
        return a
    return poly_strip(F, [F.mul(ai, c) for ai in a])


def poly_mul(F: FiniteField, a: Poly, b: Poly) -> Poly:
    if not a or not b:
        return ()
    z = F.zero
    res = [z] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai == z:
            continue
        for j, bj in enumerate(b):
            if bj != z:
                res[i + j] = F.add(res[i + j], F.mul(ai, bj))
    return poly_strip(F, res)


def poly_divmod(F: FiniteField, a: Poly, b: Poly) -> tuple[Poly, Poly]:
    if not b:
        raise ZeroDivisionError("polynomial division by zero")
    da = len(a) - 1
    db = len(b) - 1
    if da < db:
        return (), a
    z = F.zero
    inv_lb = F.inv(b[-1])
    rem = list(a)
    q = [z] * (da - db + 1)
    for i in range(da - db, -1, -1):
        c = rem[i + db]
        if c != z:
            fac = F.mul(c, inv_lb)
            q[i] = fac
            for j in range(db + 1):
                if b[j] != z:
                    rem[i + j] = F.sub(rem[i + j], F.mul(fac, b[j]))
    return poly_strip(F, q), poly_strip(F, rem)


def poly_mod(F: FiniteField, a: Poly, b: Poly) -> Poly:
    return poly_divmod(F, a, b)[1]


def poly_quo(F: FiniteField, a: Poly, b: Poly) -> Poly:
    q, r = poly_divmod(F, a, b)
    if r:
        raise ValueError("inexact polynomial division")
    return q


def poly_pow(F: FiniteField, a: Poly, exp: int) -> Poly:
    if exp < 0:
        raise ValueError("negative exponent")
    res = poly_one(F)
    cur = a
    e = exp
    while e > 0:
        if e & 1:
            res = poly_mul(F, res, cur)
        cur = poly_mul(F, cur, cur)
        e >>= 1
    return res


def poly_pow_mod(F: FiniteField, base: Poly, exp: int, mod: Poly) -> Poly:
    res = poly_one(F)
    cur = poly_mod(F, base, mod)
    e = exp
    while e > 0:
        if e & 1:
            res = poly_mod(F, poly_mul(F, res, cur), mod)
        cur = poly_mod(F, poly_mul(F, cur, cur), mod)
        e >>= 1
    return res


def poly_eval(F: FiniteField, a: Poly, x: Elem) -> Elem:
    acc = F.zero
    for c in reversed(a):
        acc = F.add(F.mul(acc, x), c)
    return acc


def poly_deriv(F: FiniteField, a: Poly) -> Poly:
    if len(a) <= 1:
        return ()
    p = F.p
    res = [F.mul(a[i], F.elem(i % p)) for i in range(1, len(a))]
    return poly_strip(F, res)


def poly_gcd(F: FiniteField, a: Poly, b: Poly) -> Poly:
    x, y = a, b
    while y:
        _, r = poly_divmod(F, x, y)
        x, y = y, r
    return poly_monic(F, x)[1] if x else ()


def poly_xgcd(F: FiniteField, a: Poly, b: Poly) -> tuple[Poly, Poly, Poly]:
    """Extended gcd returning (g, s, t) with g monic (or ()) and s*a + t*b = g."""
    old_r, r = a, b
    old_s, s = poly_one(F), ()
    old_t, t = (), poly_one(F)
    while r:
        q, rem = poly_divmod(F, old_r, r)
        old_r, r = r, rem
        old_s, s = s, poly_sub(F, old_s, poly_mul(F, q, s))
        old_t, t = t, poly_sub(F, old_t, poly_mul(F, q, t))
    if not old_r:
        return (), (), ()
    inv_lc = F.inv(old_r[-1])
    return (
        poly_scale(F, old_r, inv_lc),
        poly_scale(F, old_s, inv_lc),
        poly_scale(F, old_t, inv_lc),
    )


def poly_frobenius_pth_root(F: FiniteField, a: Poly) -> Poly:
    """Given a(X) = b(X^p) in F_{p^e}[X], return b^{(-1)}(X) such that b_root(X)^p = a(X)."""
    p = F.p
    res = []
    for i in range(0, len(a), p):
        # Inverse of x -> x^p in F_{p^e} is x -> x^{p^{e-1}}.
        res.append(F.frob_p_pow(a[i], F.e - 1))
    return poly_strip(F, res)


def _is_pth_power_poly(F: FiniteField, a: Poly) -> bool:
    p = F.p
    z = F.zero
    for i, c in enumerate(a):
        if i % p != 0 and c != z:
            return False
    return True


def poly_sqf_list(F: FiniteField, f: Poly) -> tuple[Elem, list[tuple[Poly, int]]]:
    """Squarefree decomposition over F_{p^e} (handles char p and non-monic input)."""
    if not f:
        raise ValueError("cannot decompose zero polynomial")
    lc, g = poly_monic(F, f)
    if poly_deg(g) == 0:
        return lc, []

    res: list[tuple[Poly, int]] = []
    i = 1
    while poly_deg(g) > 0:
        gp = poly_deriv(F, g)
        if not gp:
            # g is a p-th power: g = h^p
            g = poly_frobenius_pth_root(F, g)
            i *= F.p
            continue
        c = poly_gcd(F, g, gp)
        w = poly_quo(F, g, c)  # product of distinct irreducibles with p \nmid mult
        j = 1
        while poly_deg(w) > 0:
            y = poly_gcd(F, w, c)
            z = poly_quo(F, w, y)
            if poly_deg(z) > 0:
                res.append((z, i * j))
            w = y
            c = poly_quo(F, c, y)
            j += 1
        if poly_deg(c) > 0:
            # c contains only p-th power factors.
            g = poly_frobenius_pth_root(F, c)
            i *= F.p
        else:
            break
    return lc, _canonicalize_factors(res)


def _canonicalize_factors(factors: Sequence[tuple[Poly, int]]) -> list[tuple[Poly, int]]:
    merged: dict[Poly, int] = {}
    for fac, mult in factors:
        if poly_deg(fac) <= 0:
            continue
        merged[fac] = merged.get(fac, 0) + mult
    return sorted(merged.items(), key=lambda kv: (len(kv[0]), kv[0]))


def poly_reconstruct(F: FiniteField, lc: Elem, factors: Sequence[tuple[Poly, int]]) -> Poly:
    acc = poly_const(F, lc)
    for fac, mult in factors:
        acc = poly_mul(F, acc, poly_pow(F, fac, mult))
    return acc


def rabin_is_irreducible(F: FiniteField, f: Poly) -> bool:
    """Rabin irreducibility test over F_{p^e}."""
    d = poly_deg(f)
    if d < 1:
        return False
    if f[-1] != F.one:
        return False
    if d == 1:
        return True
    x = poly_x(F)
    q = F.q
    one = poly_one(F)
    prime_divs = [pr for pr, _ in factor_int_small(d)]
    for pr in prime_divs:
        h = poly_pow_mod(F, x, q ** (d // pr), f)
        if poly_gcd(F, f, poly_sub(F, h, x)) != one:
            return False
    h = poly_pow_mod(F, x, q**d, f)
    return h == x


# ---------------------------------------------------------------------------
# Baseline 1: Distinct-degree + Cantor-Zassenhaus (over F_p and F_{p^e})
# ---------------------------------------------------------------------------


def poly_ddf(F: FiniteField, f: Poly) -> list[tuple[Poly, int]]:
    """Distinct-degree factorization of monic squarefree f over F_{p^e}."""
    res: list[tuple[Poly, int]] = []
    x = poly_x(F)
    h = x
    g = f
    q = F.q
    k = 1
    while poly_deg(g) >= 2 * k:
        h = poly_pow_mod(F, h, q, g)
        d = poly_gcd(F, g, poly_sub(F, h, x))
        if poly_deg(d) > 0:
            res.append((d, k))
            g = poly_quo(F, g, d)
            h = poly_mod(F, h, g)
        k += 1
    if poly_deg(g) > 0:
        res.append((g, poly_deg(g)))
    return res


def _cz_trace_poly(F: FiniteField, t: Poly, k: int, mod: Poly) -> Poly:
    """Trace map sum_{j=0}^{e*k - 1} t^{2^j} mod `mod` for char 2."""
    assert F.p == 2
    acc = t
    cur = t
    for _ in range(F.e * k - 1):
        cur = poly_mod(F, poly_mul(F, cur, cur), mod)
        acc = poly_add(F, acc, cur)
    return acc


def poly_edf_cz(F: FiniteField, f: Poly, k: int, seed: int = 0) -> list[Poly]:
    """Cantor-Zassenhaus equal-degree factorization of monic squarefree f."""
    if poly_deg(f) == k:
        return [f]
    rng = random.Random(seed)
    factors = [f]
    out: list[Poly] = []
    one = poly_one(F)
    q = F.q
    while factors:
        cur = factors.pop()
        if poly_deg(cur) == k:
            out.append(cur)
            continue
        # Sample random nonconstant polynomial of degree < deg(cur).
        while True:
            d_cur = poly_deg(cur)
            t = poly_strip(
                F,
                [tuple(rng.randrange(F.p) for _ in range(F.e)) for _ in range(d_cur)],
            )
            if poly_deg(t) <= 0:
                continue
            g = poly_gcd(F, t, cur)
            if poly_deg(g) > 0 and g != cur:
                factors.append(g)
                factors.append(poly_quo(F, cur, g))
                break
            if F.p == 2:
                b = _cz_trace_poly(F, t, k, cur)
            else:
                exp = (q**k - 1) // 2
                b = poly_sub(F, poly_pow_mod(F, t, exp, cur), one)
            g = poly_gcd(F, b, cur)
            if poly_deg(g) > 0 and g != cur:
                factors.append(g)
                factors.append(poly_quo(F, cur, g))
                break
    return sorted(out, key=lambda poly: (len(poly), poly))


def factor_cz(F: FiniteField, f: Poly, seed: int = 0) -> tuple[Elem, list[tuple[Poly, int]]]:
    lc, sqf = poly_sqf_list(F, f)
    out: list[tuple[Poly, int]] = []
    for idx, (sf, mult) in enumerate(sqf):
        for g, deg_g in poly_ddf(F, sf):
            for irr in poly_edf_cz(F, g, deg_g, seed=seed + 1009 * idx + 31 * deg_g):
                out.append((irr, mult))
    return lc, _canonicalize_factors(out)


# ---------------------------------------------------------------------------
# Linear algebra helper over F for nullspace / minimal polynomial
# ---------------------------------------------------------------------------


def _nullspace_basis(F: FiniteField, mat: list[list[Elem]]) -> list[list[Elem]]:
    """Return a basis of ker(mat) where mat is m x n (row-major)."""
    if not mat:
        return []
    m = len(mat)
    n = len(mat[0])
    z = F.zero
    one = F.one
    a = [row[:] for row in mat]
    pivots: list[int] = []
    r = 0
    for c in range(n):
        piv = None
        for i in range(r, m):
            if a[i][c] != z:
                piv = i
                break
        if piv is None:
            continue
        a[r], a[piv] = a[piv], a[r]
        inv_p = F.inv(a[r][c])
        a[r] = [F.mul(v, inv_p) for v in a[r]]
        for i in range(m):
            if i != r and a[i][c] != z:
                fac = a[i][c]
                a[i] = [F.sub(a[i][j], F.mul(fac, a[r][j])) for j in range(n)]
        pivots.append(c)
        r += 1
        if r == m:
            break
    pivot_set = set(pivots)
    free_cols = [c for c in range(n) if c not in pivot_set]
    basis: list[list[Elem]] = []
    for fc in free_cols:
        vec = [z] * n
        vec[fc] = one
        for row_idx, pc in enumerate(pivots):
            if a[row_idx][fc] != z:
                vec[pc] = F.neg(a[row_idx][fc])
        basis.append(vec)
    return basis


def _frob_fixed_basis(F: FiniteField, modulus: Poly) -> list[Poly]:
    """Basis of {z in F[X]/(modulus) : z^q == z}."""
    d = poly_deg(modulus)
    if d <= 0:
        return []
    xq = poly_pow_mod(F, poly_x(F), F.q, modulus)
    z = F.zero
    one = F.one
    # Build (Q - I) matrix where column j is (x^{q*j} mod modulus) - x^j.
    q_minus_i = [[z] * d for _ in range(d)]
    cur = poly_one(F)
    for j in range(d):
        for i in range(d):
            val = cur[i] if i < len(cur) else z
            if i == j:
                val = F.sub(val, one)
            q_minus_i[i][j] = val
        if j + 1 < d:
            cur = poly_mod(F, poly_mul(F, cur, xq), modulus)
    ns = _nullspace_basis(F, q_minus_i)
    return [poly_strip(F, vec) for vec in ns]


def _minimal_poly_in_quotient(F: FiniteField, z_poly: Poly, modulus: Poly) -> Poly:
    """Least-degree monic polynomial T such that T(z_poly) == 0 mod `modulus`."""
    d = poly_deg(modulus)
    z = F.zero
    one = F.one
    powers: list[Poly] = [poly_one(F)]
    # Incremental Gaussian elimination on rows of coefficients (in row-echelon form).
    basis_rows: list[tuple[int, list[Elem], list[Elem]]] = []  # (pivot_col, reduced_vec, coeff_comb)

    for k in range(d + 1):
        pk = powers[-1]
        vec = [pk[i] if i < len(pk) else z for i in range(d)]
        comb = [z] * (k + 1)
        comb[k] = one
        for piv, brow, bcomb in basis_rows:
            fac = vec[piv]
            if fac != z:
                vec = [F.sub(vec[i], F.mul(fac, brow[i])) for i in range(d)]
                # pad bcomb to k+1
                comb = [
                    F.sub(comb[i], F.mul(fac, bcomb[i] if i < len(bcomb) else z))
                    for i in range(k + 1)
                ]
        piv = next((i for i in range(d) if vec[i] != z), None)
        if piv is None:
            return poly_strip(F, comb)
        inv_p = F.inv(vec[piv])
        vec = [F.mul(v, inv_p) for v in vec]
        comb = [F.mul(v, inv_p) for v in comb]
        basis_rows.append((piv, vec, comb))
        basis_rows.sort(key=lambda t: t[0])
        powers.append(poly_mod(F, poly_mul(F, pk, z_poly), modulus))
    raise RuntimeError("minimal polynomial failed to terminate (unexpected)")


# ---------------------------------------------------------------------------
# Baseline 2: Deterministic Berlekamp over arbitrary F_q
# ---------------------------------------------------------------------------


def factor_berlekamp(F: FiniteField, f: Poly) -> tuple[Elem, list[tuple[Poly, int]]]:
    """Deterministic Berlekamp factorization over F_{p^e} (small q)."""
    lc, sqf = poly_sqf_list(F, f)
    out: list[tuple[Poly, int]] = []
    one = poly_one(F)
    for sf, mult in sqf:
        basis = _frob_fixed_basis(F, sf)
        k = len(basis)
        if k == 1:
            out.append((sf, mult))
            continue
        factors = [sf]
        for b in basis:
            if poly_deg(b) <= 0:
                continue
            new_factors: list[Poly] = []
            n_cur = len(factors)
            for idx, cur in enumerate(factors):
                if len(new_factors) + (n_cur - idx) >= k:
                    new_factors.append(cur)
                    continue
                rem = cur
                for c in F.iter_elements():
                    if poly_deg(rem) <= 0:
                        break
                    g = poly_gcd(F, rem, poly_sub(F, b, poly_const(F, c)))
                    if poly_deg(g) > 0 and g != rem:
                        new_factors.append(g)
                        rem = poly_quo(F, rem, g)
                if poly_deg(rem) > 0:
                    new_factors.append(rem)
            factors = new_factors
            if len(factors) == k:
                break
        for g in factors:
            out.append((g, mult))
    return lc, _canonicalize_factors(out)


# ---------------------------------------------------------------------------
# Ye & Zhang (Dec 2026) lem::queries + lem::enumeration (unconditional core)
# ---------------------------------------------------------------------------


@dataclass
class YZQueryStats:
    """Empirical diagnostics for Ye-Zhang lem::queries + lem::enumeration."""

    num_distinct_factors: int = 0
    query_sizes: list[int] = field(default_factory=list)
    total_query_size: int = 0
    max_query_size: int = 0
    bound_2_s_minus_1: int = 0
    enumeration_evals: int = 0
    leaf_contractions: int = 0


def factor_yz_queries(
    F: FiniteField, f: Poly, max_q: int = 4096
) -> tuple[Elem, list[tuple[Poly, int]], YZQueryStats]:
    """Exact implementation of Ye & Zhang (2026) lem::queries + lem::enumeration.

    Crucially, computes the fixed algebra ker(z -> z^q - z) on F[X]/(G) *before*
    squarefree decomposition, partitions primary factors via minimal polynomials of
    nonconstant fixed elements, answers split queries by enumerating F (valid when
    q <= max_q), and extracts irreducible bases at primary leaves via p^j contraction
    and inverse Frobenius.
    """
    stats = YZQueryStats()
    if not f:
        raise ValueError("cannot factor zero polynomial")
    lc, G = poly_monic(F, f)
    if poly_deg(G) == 0:
        return lc, [], stats
    if F.q > max_q:
        raise ValueError(f"q={F.q} exceeds small-field enumeration cap max_q={max_q}")

    fixed_basis = _frob_fixed_basis(F, G)
    s = len(fixed_basis)
    stats.num_distinct_factors = s
    stats.bound_2_s_minus_1 = 2 * (s - 1) if s >= 1 else 0

    def _split_primary(H: Poly) -> list[Poly]:
        nonlocal stats
        # Reduce fixed basis modulo H.
        nonconst = None
        for b in fixed_basis:
            r = poly_mod(F, b, H)
            if poly_deg(r) > 0:
                nonconst = r
                break
        if nonconst is None:
            return [H]
        mp = _minimal_poly_in_quotient(F, nonconst, H)
        n = poly_deg(mp)
        assert n >= 2
        stats.query_sizes.append(n)
        stats.total_query_size += n
        if n > stats.max_query_size:
            stats.max_query_size = n
        # Small-field enumeration (lem::enumeration): evaluate mp at every element of F.
        roots: list[Elem] = []
        for c in F.iter_elements():
            stats.enumeration_evals += n + 1
            if F.is_zero(poly_eval(F, mp, c)):
                roots.append(c)
                if len(roots) == n:
                    break
        assert len(roots) == n, f"expected {n} roots of split query, found {len(roots)}"
        parts: list[Poly] = []
        for c in roots:
            part = poly_gcd(F, H, poly_sub(F, nonconst, poly_const(F, c)))
            assert poly_deg(part) > 0
            parts.extend(_split_primary(part))
        return parts

    primaries = _split_primary(G)
    assert len(primaries) == s

    # Leaf extraction (lem::queries step 3): H = P^a.
    out: list[tuple[Poly, int]] = []
    p = F.p
    e = F.e
    z = F.zero
    for H in primaries:
        pos_exps = [idx for idx, c in enumerate(H) if idx > 0 and c != z]
        j = 0
        while all(idx % (p ** (j + 1)) == 0 for idx in pos_exps):
            j += 1
        if j > 0:
            stats.leaf_contractions += 1
        step = p**j
        B = tuple(H[idx] for idx in range(0, len(H), step))
        Q = poly_quo(F, B, poly_gcd(F, B, poly_deriv(F, B)))
        # Raise coefficients of Q to p^h with h + j == 0 mod e.
        h = (-j) % e
        if h != 0:
            P = tuple(F.frob_p_pow(c, h) for c in Q)
        else:
            P = Q
        _, P = poly_monic(F, P)
        mult = poly_deg(H) // poly_deg(P)
        out.append((P, mult))
    return lc, _canonicalize_factors(out), stats


# ---------------------------------------------------------------------------
# Baseline 3: Naive trial division (tiny fields/degrees only)
# ---------------------------------------------------------------------------


def factor_naive_trial(
    F: FiniteField, f: Poly, max_checks: int = 20000
) -> tuple[Elem, list[tuple[Poly, int]]]:
    """Enumerate monic polynomials by increasing degree and divide out factors."""
    lc, g = poly_monic(F, f)
    if poly_deg(g) == 0:
        return lc, []
    out: list[tuple[Poly, int]] = []
    checks = 0
    k = 1
    while 2 * k <= poly_deg(g):
        # Iterate all monic polynomials of degree k: c_0, ..., c_{k-1} in F, c_k = 1.
        cur_coeffs = [0] * (F.e * k)
        while True:
            checks += 1
            if checks > max_checks:
                raise ValueError("naive trial division exceeded max_checks")
            cand = tuple(
                tuple(cur_coeffs[i * F.e : (i + 1) * F.e]) for i in range(k)
            ) + (F.one,)
            while poly_deg(g) >= k:
                q, r = poly_divmod(F, g, cand)
                if not r:
                    out.append((cand, 1))
                    g = q
                else:
                    break
            if 2 * k > poly_deg(g):
                break
            # Increment base-p digits.
            idx = 0
            while idx < len(cur_coeffs):
                cur_coeffs[idx] += 1
                if cur_coeffs[idx] < F.p:
                    break
                cur_coeffs[idx] = 0
                idx += 1
            else:
                break
        k += 1
    if poly_deg(g) > 0:
        out.append((g, 1))
    return lc, _canonicalize_factors(out)


# ---------------------------------------------------------------------------
# Optional SymPy galoistools baselines (prime fields F_p only)
# ---------------------------------------------------------------------------


def _to_sympy_high_low(F: FiniteField, a: Poly) -> list[int]:
    if not F.is_prime_field:
        raise ValueError("sympy galoistools baseline supports prime fields F_p only")
    if not a:
        return []
    return [c[0] for c in reversed(a)]


def _from_sympy_high_low(F: FiniteField, a: Sequence[int]) -> Poly:
    return poly_strip(F, [(int(c) % F.p,) for c in reversed(a)])


def factor_sympy_baseline(
    F: FiniteField, f: Poly, method: str = "gf_factor"
) -> tuple[Elem, list[tuple[Poly, int]]]:
    """Run SymPy galoistools prime-field factorization baseline.

    method in {'gf_factor', 'gf_berlekamp', 'gf_zassenhaus', 'gf_shoup'}.
    """
    if not F.is_prime_field:
        raise ValueError(f"sympy {method} supports prime fields F_p only, got {F.label()}")
    from sympy.polys.domains import ZZ
    from sympy.polys.galoistools import (
        gf_berlekamp,
        gf_factor,
        gf_shoup,
        gf_sqf_list,
        gf_zassenhaus,
    )

    p = F.p
    hl = _to_sympy_high_low(F, f)
    if method == "gf_factor":
        lc_s, facs = gf_factor(hl, p, ZZ)
        return (int(lc_s) % p,), _canonicalize_factors(
            [(_from_sympy_high_low(F, fac), int(m)) for fac, m in facs]
        )
    lc_s, sqf = gf_sqf_list(hl, p, ZZ)
    fn_map = {
        "gf_berlekamp": gf_berlekamp,
        "gf_zassenhaus": gf_zassenhaus,
        "gf_shoup": gf_shoup,
    }
    if method not in fn_map:
        raise ValueError(f"unknown sympy method {method!r}")
    fn = fn_map[method]
    out: list[tuple[Poly, int]] = []
    for sf, mult in sqf:
        for fac in fn(sf, p, ZZ):
            out.append((_from_sympy_high_low(F, fac), int(mult)))
    return (int(lc_s) % p,), _canonicalize_factors(out)


# ---------------------------------------------------------------------------
# Certificate builder (includes Bezout witnesses and degree prime factorizations)
# ---------------------------------------------------------------------------


def build_poly_factor_cert(
    F: FiniteField,
    f: Poly,
    lc: Elem,
    factors: Sequence[tuple[Poly, int]],
    algorithm: str,
) -> dict[str, Any]:
    """Package factorization with pairwise Bezout witnesses & degree factorizations."""
    canon = _canonicalize_factors(factors)
    bezout: list[dict[str, Any]] = []
    for i in range(len(canon)):
        fi = canon[i][0]
        for j in range(i + 1, len(canon)):
            fj = canon[j][0]
            g, s, t = poly_xgcd(F, fi, fj)
            if g != poly_one(F):
                raise ValueError(f"factors {i} and {j} are not coprime")
            bezout.append(
                {
                    "i": i,
                    "j": j,
                    "s": poly_to_json(F, s),
                    "t": poly_to_json(F, t),
                }
            )
    return {
        "schema": "tgr-ff01-poly-cert-v1",
        "field": F.to_spec(),
        "input_poly": poly_to_json(F, f),
        "algorithm": algorithm,
        "lc": F.elem_to_json(lc),
        "factors": [
            {
                "poly": poly_to_json(F, fac),
                "mult": mult,
                "deg_prime_factors": [
                    [pr, ex] for pr, ex in factor_int_small(poly_deg(fac))
                ],
            }
            for fac, mult in canon
        ],
        "pairwise_bezout": bezout,
    }


def factor_with_method(
    F: FiniteField, f: Poly, method: str, seed: int = 0
) -> tuple[Elem, list[tuple[Poly, int]], dict[str, Any]]:
    """Dispatch helper returning (lc, factors, extra_meta)."""
    meta: dict[str, Any] = {}
    if method == "cz":
        lc, facs = factor_cz(F, f, seed=seed)
    elif method == "berlekamp":
        lc, facs = factor_berlekamp(F, f)
    elif method == "yz_queries":
        lc, facs, stats = factor_yz_queries(F, f)
        meta = {
            "num_distinct_factors": stats.num_distinct_factors,
            "query_sizes": stats.query_sizes,
            "total_query_size": stats.total_query_size,
            "max_query_size": stats.max_query_size,
            "bound_2_s_minus_1": stats.bound_2_s_minus_1,
            "bound_satisfied": stats.total_query_size <= stats.bound_2_s_minus_1,
            "enumeration_evals": stats.enumeration_evals,
            "leaf_contractions": stats.leaf_contractions,
        }
    elif method == "naive":
        lc, facs = factor_naive_trial(F, f)
    elif method.startswith("sympy_"):
        lc, facs = factor_sympy_baseline(F, f, method[len("sympy_") :])
    else:
        raise ValueError(f"unknown method {method!r}")
    return lc, facs, meta
