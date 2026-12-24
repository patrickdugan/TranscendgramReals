"""Exact arithmetic over finite fields F_p and F_{p^e} = F_p[Z]/(b(Z)).

Pure Python standard library only. Elements are canonical tuples of ints
(c_0, c_1, ..., c_{e-1}) in [0, p-1] representing sum_i c_i Z^i mod b(Z).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Sequence


def is_prime(n: int) -> bool:
    """Deterministic primality check (exact for all n < 2^64 via Miller-Rabin)."""
    if n < 2:
        return False
    small = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    for sp in small:
        if n == sp:
            return True
        if n % sp == 0:
            return False
    if n < 37 * 37:
        return True
    # Deterministic bases valid for all 64-bit integers.
    d = n - 1
    s = 0
    while d % 2 == 0:
        d //= 2
        s += 1
    bases = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    for a in bases:
        if a >= n:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def factor_int_small(n: int) -> list[tuple[int, int]]:
    """Deterministic prime factorization by trial division (for degrees/small ints)."""
    if n <= 0:
        raise ValueError("n must be positive")
    factors: list[tuple[int, int]] = []
    d = 2
    rem = n
    while d * d <= rem:
        if rem % d == 0:
            e = 0
            while rem % d == 0:
                rem //= d
                e += 1
            factors.append((d, e))
        d = 3 if d == 2 else d + 2
    if rem > 1:
        factors.append((rem, 1))
    return factors


def _fp_poly_strip(a: Sequence[int], p: int) -> tuple[int, ...]:
    vals = [c % p for c in a]
    while vals and vals[-1] == 0:
        vals.pop()
    return tuple(vals)


def _fp_poly_mul(a: tuple[int, ...], b: tuple[int, ...], p: int) -> tuple[int, ...]:
    if not a or not b:
        return ()
    res = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai == 0:
            continue
        for j, bj in enumerate(b):
            if bj:
                res[i + j] = (res[i + j] + ai * bj) % p
    return _fp_poly_strip(res, p)


def _fp_poly_divmod(
    a: tuple[int, ...], b: tuple[int, ...], p: int
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    if not b:
        raise ZeroDivisionError("polynomial division by zero over F_p")
    da = len(a) - 1
    db = len(b) - 1
    if da < db:
        return (), a
    inv_lb = pow(b[-1], p - 2, p)
    rem = list(a)
    q = [0] * (da - db + 1)
    for i in range(da - db, -1, -1):
        coeff = rem[i + db]
        if coeff:
            fac = (coeff * inv_lb) % p
            q[i] = fac
            for j in range(db + 1):
                rem[i + j] = (rem[i + j] - fac * b[j]) % p
    return _fp_poly_strip(q, p), _fp_poly_strip(rem, p)


def _fp_poly_sub(a: tuple[int, ...], b: tuple[int, ...], p: int) -> tuple[int, ...]:
    n = max(len(a), len(b))
    res = [((a[i] if i < len(a) else 0) - (b[i] if i < len(b) else 0)) % p for i in range(n)]
    return _fp_poly_strip(res, p)


def _fp_poly_gcd(a: tuple[int, ...], b: tuple[int, ...], p: int) -> tuple[int, ...]:
    x, y = a, b
    while y:
        _, r = _fp_poly_divmod(x, y, p)
        x, y = y, r
    if not x:
        return ()
    inv_lc = pow(x[-1], p - 2, p)
    return tuple((c * inv_lc) % p for c in x)


def _fp_poly_xgcd(
    a: tuple[int, ...], b: tuple[int, ...], p: int
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    old_r, r = a, b
    old_s, s = (1,), ()
    old_t, t = (), (1,)
    while r:
        q, rem = _fp_poly_divmod(old_r, r, p)
        old_r, r = r, rem
        old_s, s = s, _fp_poly_sub(old_s, _fp_poly_mul(q, s, p), p)
        old_t, t = t, _fp_poly_sub(old_t, _fp_poly_mul(q, t, p), p)
    if not old_r:
        return (), (), ()
    inv_lc = pow(old_r[-1], p - 2, p)
    scale = lambda poly: tuple((c * inv_lc) % p for c in poly)
    return scale(old_r), scale(old_s), scale(old_t)


def _fp_poly_pow_mod(
    base: tuple[int, ...], exp: int, mod: tuple[int, ...], p: int
) -> tuple[int, ...]:
    res: tuple[int, ...] = (1,)
    cur = _fp_poly_divmod(base, mod, p)[1]
    e = exp
    while e > 0:
        if e & 1:
            res = _fp_poly_divmod(_fp_poly_mul(res, cur, p), mod, p)[1]
        cur = _fp_poly_divmod(_fp_poly_mul(cur, cur, p), mod, p)[1]
        e >>= 1
    return res


def _fp_is_irreducible(b: tuple[int, ...], p: int) -> bool:
    deg = len(b) - 1
    if deg < 1:
        return False
    if b[-1] != 1:
        return False
    if deg == 1:
        return True
    x = (0, 1)
    # Check gcd(b, x^{p^{deg/r}} - x) == 1 for prime divisors r of deg.
    for r, _ in factor_int_small(deg):
        h = _fp_poly_pow_mod(x, p ** (deg // r), b, p)
        if _fp_poly_gcd(b, _fp_poly_sub(h, x, p), p) != (1,):
            return False
    # Check x^{p^deg} == x (mod b).
    h = _fp_poly_pow_mod(x, p**deg, b, p)
    return h == x


Elem = tuple[int, ...]


@dataclass(frozen=True)
class FiniteField:
    """Finite field F_{p^e} = F_p[Z]/(modulus), modulus monic irreducible over F_p.

    For prime fields (e == 1), modulus defaults to (0, 1) (i.e., Z).
    """

    p: int
    modulus: tuple[int, ...] = (0, 1)
    check_params: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.p, int) or isinstance(self.p, bool) or self.p < 2:
            raise ValueError(f"p must be a prime integer >= 2, got {self.p!r}")
        mod = _fp_poly_strip(self.modulus, self.p)
        if len(mod) < 2 or mod[-1] != 1:
            raise ValueError(f"modulus must be monic of degree >= 1, got {self.modulus!r}")
        object.__setattr__(self, "modulus", mod)
        if self.check_params:
            if not is_prime(self.p):
                raise ValueError(f"p={self.p} is not prime")
            if not _fp_is_irreducible(mod, self.p):
                raise ValueError(f"modulus={mod} is not irreducible over F_{self.p}")

    @property
    def e(self) -> int:
        return len(self.modulus) - 1

    @property
    def q(self) -> int:
        return self.p ** self.e

    @property
    def is_prime_field(self) -> bool:
        return self.e == 1

    @property
    def M_bits(self) -> int:
        return (self.p - 1).bit_length() if self.p > 2 else 1

    @property
    def zero(self) -> Elem:
        return (0,) * self.e

    @property
    def one(self) -> Elem:
        return (1,) + (0,) * (self.e - 1)

    @property
    def gen(self) -> Elem:
        """Generator Z of F_{p^e} over F_p (equals 0 if e == 1)."""
        if self.e == 1:
            return (0,)
        return (0, 1) + (0,) * (self.e - 2)

    def elem(self, val: int | Sequence[int]) -> Elem:
        if isinstance(val, int):
            return (val % self.p,) + (0,) * (self.e - 1)
        if len(val) == 0:
            return self.zero
        if len(val) > self.e:
            rem = _fp_poly_divmod(_fp_poly_strip(val, self.p), self.modulus, self.p)[1]
            return rem + (0,) * (self.e - len(rem))
        return tuple(c % self.p for c in val) + (0,) * (self.e - len(val))

    def is_zero(self, a: Elem) -> bool:
        return all(c == 0 for c in a)

    def is_one(self, a: Elem) -> bool:
        return a == self.one

    def is_in_prime_field(self, a: Elem) -> bool:
        return all(c == 0 for c in a[1:])

    def add(self, a: Elem, b: Elem) -> Elem:
        p = self.p
        if self.e == 1:
            return ((a[0] + b[0]) % p,)
        return tuple((ai + bi) % p for ai, bi in zip(a, b))

    def sub(self, a: Elem, b: Elem) -> Elem:
        p = self.p
        if self.e == 1:
            return ((a[0] - b[0]) % p,)
        return tuple((ai - bi) % p for ai, bi in zip(a, b))

    def neg(self, a: Elem) -> Elem:
        p = self.p
        if self.e == 1:
            return ((-a[0]) % p,)
        return tuple((-ai) % p for ai in a)

    def mul(self, a: Elem, b: Elem) -> Elem:
        p = self.p
        if self.e == 1:
            return ((a[0] * b[0]) % p,)
        pa = _fp_poly_strip(a, p)
        pb = _fp_poly_strip(b, p)
        if not pa or not pb:
            return self.zero
        prod = _fp_poly_mul(pa, pb, p)
        rem = _fp_poly_divmod(prod, self.modulus, p)[1]
        return rem + (0,) * (self.e - len(rem))

    def inv(self, a: Elem) -> Elem:
        if self.is_zero(a):
            raise ZeroDivisionError("division by zero in finite field")
        if self.e == 1:
            return (pow(a[0], self.p - 2, self.p),)
        g, s, _ = _fp_poly_xgcd(_fp_poly_strip(a, self.p), self.modulus, self.p)
        if g != (1,):
            raise ZeroDivisionError(f"non-unit {a} (modulus may be reducible)")
        return s + (0,) * (self.e - len(s))

    def div(self, a: Elem, b: Elem) -> Elem:
        return self.mul(a, self.inv(b))

    def pow(self, a: Elem, exp: int) -> Elem:
        if exp < 0:
            return self.pow(self.inv(a), -exp)
        if self.e == 1:
            return (pow(a[0], exp, self.p),)
        res = self.one
        cur = a
        e = exp
        while e > 0:
            if e & 1:
                res = self.mul(res, cur)
            cur = self.mul(cur, cur)
            e >>= 1
        return res

    def frob_p_pow(self, a: Elem, k: int = 1) -> Elem:
        """Apply a -> a^{p^k}."""
        kk = k % self.e
        if kk == 0:
            return a
        return self.pow(a, self.p ** kk)

    def iter_elements(self) -> Iterator[Elem]:
        """Enumerate all elements of F_{p^e} in lexicographic order."""
        e = self.e
        p = self.p
        cur = [0] * e
        while True:
            yield tuple(cur)
            idx = 0
            while idx < e:
                cur[idx] += 1
                if cur[idx] < p:
                    break
                cur[idx] = 0
                idx += 1
            else:
                return

    def label(self) -> str:
        if self.e == 1:
            return f"GF({self.p})"
        terms = []
        for i, c in enumerate(self.modulus):
            if c == 0:
                continue
            if i == 0:
                terms.append(f"{c}")
            elif i == 1:
                terms.append("Z" if c == 1 else f"{c}*Z")
            else:
                terms.append(f"Z^{i}" if c == 1 else f"{c}*Z^{i}")
        return f"GF({self.p}^{self.e})[Z/({' + '.join(reversed(terms))})]"

    def to_spec(self) -> dict:
        return {"p": self.p, "modulus": list(self.modulus)}

    @classmethod
    def from_spec(cls, spec: dict, check_params: bool = True) -> "FiniteField":
        return cls(
            p=int(spec["p"]),
            modulus=tuple(int(c) for c in spec["modulus"]),
            check_params=check_params,
        )

    def elem_to_json(self, a: Elem) -> int | list[int]:
        if self.e == 1:
            return a[0]
        return list(a)

    def elem_from_json(self, raw: int | Sequence[int]) -> Elem:
        return self.elem(raw)


def prime_field(p: int) -> FiniteField:
    return FiniteField(p=p, modulus=(0, 1))
