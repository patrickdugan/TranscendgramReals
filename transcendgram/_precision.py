"""Lazy fuel-bounded ComputableReal and outward-rounded interval precision core.

Provides synchronized bit-precision contexts for ``mpmath.mp`` and ``mpmath.iv``,
zero-rounding endpoint inspection directly on raw ``mpf`` dyadic tuples,
outward-rounded rational intervals, and fuel-bounded refinement loops.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Callable, Iterator

import mpmath
from mpmath.libmp import finf, fnan, fninf, fzero, mpf_le, mpf_lt, mpf_sub, to_str

_SPECIAL_RAW = (finf, fninf, fnan)


class PrecisionExhaustedError(RuntimeError):
    """Raised when a ComputableReal refinement exhausts its PrecisionBudget."""


def dps_to_prec_bits(dps: int) -> int:
    """Convert decimal digits of precision to binary precision bits with safety margin."""
    if dps < 1:
        raise ValueError(f"dps must be >= 1, got {dps}")
    return int(math.ceil(dps * math.log2(10.0))) + 16


@contextmanager
def work_iv_prec(prec_bits: int) -> Iterator[None]:
    """Synchronized context manager setting both mpmath.iv.prec and mpmath.mp.prec.

    Guarantees ``mpmath.mp.prec >= mpmath.iv.prec`` for the entire block so
    endpoint inspections never round downward against ambient precision.
    """
    if prec_bits < 16:
        prec_bits = 16
    old_mp_prec = mpmath.mp.prec
    old_iv_prec = mpmath.iv.prec
    mpmath.iv.prec = prec_bits
    mpmath.mp.prec = prec_bits
    try:
        yield
    finally:
        mpmath.mp.prec = old_mp_prec
        mpmath.iv.prec = old_iv_prec


@contextmanager
def work_mp_and_iv_dps(dps: int) -> Iterator[None]:
    """Thin dps wrapper delegating to ``work_iv_prec`` with ``mp.prec >= iv.prec``."""
    with work_iv_prec(dps_to_prec_bits(dps)):
        yield


@dataclass(frozen=True)
class PrecisionBudget:
    """Fuel budget bounding lazy bit-precision escalation for ComputableReal queries."""

    initial_prec_bits: int = 400
    max_prec_bits: int = 16384
    max_refinements: int = 10

    def __post_init__(self) -> None:
        if self.initial_prec_bits < 16:
            raise ValueError(f"initial_prec_bits must be >= 16, got {self.initial_prec_bits}")
        if self.max_prec_bits < self.initial_prec_bits:
            raise ValueError(
                f"max_prec_bits ({self.max_prec_bits}) must be >= initial_prec_bits ({self.initial_prec_bits})"
            )
        if self.max_refinements < 0:
            raise ValueError(f"max_refinements must be >= 0, got {self.max_refinements}")

    @classmethod
    def from_dps(
        cls,
        initial_dps: int,
        max_dps: int = 4096,
        *,
        max_refinements: int = 10,
    ) -> PrecisionBudget:
        init_bits = dps_to_prec_bits(initial_dps)
        max_bits = max(init_bits, dps_to_prec_bits(max(initial_dps, max_dps)))
        return cls(
            initial_prec_bits=init_bits,
            max_prec_bits=max_bits,
            max_refinements=max_refinements,
        )


@dataclass(frozen=True)
class RefineHint:
    """Optional sentinel returned by a ``resolve_fn`` to suggest the next precision target."""

    next_bits: int


@dataclass(frozen=True)
class ComputableReal:
    """Lazy certified interval enclosure generator for a real number.

    ``enclosure_fn(prec_bits)`` must return an ``mpmath.iv.mpf`` whose interval
    provably contains the mathematical value, evaluated at precision ``>= prec_bits``.
    """

    enclosure_fn: Callable[[int], Any]
    exact_fraction: Fraction | None = None
    is_certified: bool = True
    label: str = ""

    def enclosure(self, prec_bits: int) -> Any:
        """Evaluate the enclosure inside a synchronized ``work_iv_prec`` context."""
        with work_iv_prec(prec_bits):
            return self.enclosure_fn(prec_bits)


def _is_raw_finite(raw: tuple[Any, ...]) -> bool:
    return raw not in _SPECIAL_RAW and raw[1] is not None


def _raw_mpf_exact_floor(raw: tuple[int, int, int, int]) -> int:
    """Exact mathematical floor of a raw mpmath dyadic tuple ``(sign, man, exp, bc)``.

    Operates strictly in arbitrary-precision Python integers with zero floating-point
    rounding, regardless of ambient ``mpmath.mp.prec``.
    """
    if not _is_raw_finite(raw):
        raise ValueError(f"Cannot compute exact floor of non-finite mpf tuple: {raw!r}")
    sign, man, exp, _bc = raw
    if man == 0:
        return 0
    if exp >= 0:
        val = man << exp
        return -val if sign else val
    shift = -exp
    if sign == 0:
        return man >> shift
    # Negative non-zero dyadic -(man / 2^shift): floor is -ceil(man / 2^shift)
    return -((man - 1) >> shift) - 1


def _extract_mpi(iv_x: Any) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
    if hasattr(iv_x, "_mpi_"):
        a_raw, b_raw = iv_x._mpi_
        return a_raw, b_raw
    if hasattr(iv_x, "_mpf_"):
        return iv_x._mpf_, iv_x._mpf_
    raise TypeError(f"Expected mpmath.iv.mpf or mpmath.mpf, got {type(iv_x).__name__}")


def certified_floor(iv_x: Any) -> int | None:
    """Return exact integer floor iff both endpoints of ``iv_x`` share the same floor.

    Uses exact integer dyadic arithmetic on ``iv_x._mpi_`` so endpoints are never
    rounded downward before taking ``floor``. Returns ``None`` when the interval
    straddles an integer boundary or is non-finite.
    """
    a_raw, b_raw = _extract_mpi(iv_x)
    if not (_is_raw_finite(a_raw) and _is_raw_finite(b_raw)):
        return None
    lo_int = _raw_mpf_exact_floor(a_raw)
    hi_int = _raw_mpf_exact_floor(b_raw)
    if lo_int == hi_int:
        return lo_int
    return None


def certified_nearest_int(iv_x: Any) -> int | None:
    """Return exact nearest integer iff ``iv_x`` does not straddle a half-integer."""
    a_raw, b_raw = _extract_mpi(iv_x)
    if not (_is_raw_finite(a_raw) and _is_raw_finite(b_raw)):
        return None
    # Shift by +1/2 via exact dyadic integer check: floor(2*x + 1) // 2 if not straddling odd int
    # Equivalently, floor(x + 1/2) on exact dyadic: multiply by 2, add 1, divide by 2!
    def _floor_plus_half(raw: tuple[int, int, int, int]) -> int:
        sign, man, exp, _bc = raw
        # x + 1/2 = (2*x + 1) / 2
        if man == 0:
            return 0
        # Represent 2*x + 1 exactly as a dyadic shifted by exp_2 = exp + 1
        # Wait: simpler and 100% exact via Fraction-free bit shift!
        # Let target_exp = min(exp, -1); represent both x and 1/2 at 2^target_exp.
        if exp >= 0:
            val = man << exp
            return -val if sign else val
        # exp <= -1: x = (-1)^sign * man / 2^(-exp), 1/2 = 2^(-exp - 1) / 2^(-exp)
        shift = -exp
        signed_num = -man if sign else man
        shifted = signed_num + (1 << (shift - 1))
        return shifted >> shift

    lo_n = _floor_plus_half(a_raw)
    hi_n = _floor_plus_half(b_raw)
    if lo_n == hi_n:
        return lo_n
    return None


def iv_contains_zero(iv_x: Any) -> bool:
    """True iff 0 lies in the closed interval [iv_x.a, iv_x.b] (exact endpoint comparison)."""
    a_raw, b_raw = _extract_mpi(iv_x)
    if not (_is_raw_finite(a_raw) and _is_raw_finite(b_raw)):
        return True
    return bool(mpf_le(a_raw, fzero) and mpf_le(fzero, b_raw))


def iv_is_exact_zero(iv_x: Any) -> bool:
    """True iff both endpoints of ``iv_x`` are identically zero."""
    a_raw, b_raw = _extract_mpi(iv_x)
    return a_raw == fzero and b_raw == fzero


def iv_width_le_pow2(iv_x: Any, neg_exp: int) -> bool:
    """Exact check whether interval width ``hi - lo <= 2**(-neg_exp)``."""
    a_raw, b_raw = _extract_mpi(iv_x)
    if not (_is_raw_finite(a_raw) and _is_raw_finite(b_raw)):
        return False
    req_prec = max(int(a_raw[3]), int(b_raw[3]), neg_exp) + 64
    diff = mpf_sub(b_raw, a_raw, req_prec, "u")
    bound = (0, 1, -neg_exp, 1)
    return bool(mpf_le(diff, bound))


def iv_union(iv_a: Any, iv_b: Any) -> Any:
    """Exact outward hull [min(a.lo, b.lo), max(a.hi, b.hi)] without midpoint rounding."""
    a_lo, a_hi = _extract_mpi(iv_a)
    b_lo, b_hi = _extract_mpi(iv_b)
    lo_raw = a_lo if mpf_le(a_lo, b_lo) else b_lo
    hi_raw = a_hi if mpf_le(b_hi, a_hi) else b_hi
    return mpmath.iv.make_mpf((lo_raw, hi_raw))


def certified_fraction_interval(frac: Fraction, prec_bits: int) -> Any:
    """Return strictly outward-rounded ``mpmath.iv.mpf`` enclosing exact ``frac``.

    Never emits a degenerate point interval ``[v, v]`` for non-dyadic rationals.
    """
    with work_iv_prec(prec_bits):
        return mpmath.iv.mpf(frac.numerator) / mpmath.iv.mpf(frac.denominator)


def refine_until(
    creal: ComputableReal,
    resolve_fn: Callable[[Any, int], Any],
    budget: PrecisionBudget,
) -> tuple[Any, int, bool]:
    """Iteratively refine ``creal`` until ``resolve_fn`` succeeds or fuel is exhausted.

    ``resolve_fn(iv_val, cur_bits)`` returns:
      - ``None`` to request precision doubling,
      - ``RefineHint(next_bits)`` to request a specific precision escalation, or
      - any other resolved value to terminate immediately.

    Returns ``(result, used_bits, fuel_exhausted)``.
    """
    cur_bits = budget.initial_prec_bits
    used_bits = cur_bits

    for attempt in range(budget.max_refinements + 1):
        used_bits = cur_bits
        with work_iv_prec(cur_bits):
            iv_val = creal.enclosure_fn(cur_bits)
            res = resolve_fn(iv_val, cur_bits)
        if res is not None and not isinstance(res, RefineHint):
            return res, used_bits, False
        if attempt >= budget.max_refinements or cur_bits >= budget.max_prec_bits:
            return None, used_bits, True
        if isinstance(res, RefineHint):
            next_bits = max(cur_bits + 1, min(budget.max_prec_bits, res.next_bits))
        else:
            next_bits = min(budget.max_prec_bits, cur_bits * 2)
        if next_bits <= cur_bits:
            return None, used_bits, True
        cur_bits = next_bits

    return None, used_bits, True


def raw_mpf_to_full_str(raw: tuple[Any, ...], min_prec_bits: int = 53) -> str:
    """Serialize a raw mpmath mpf tuple using its full bit precision (never ambient dps=15)."""
    if raw == finf:
        return "Infinity"
    if raw == fninf:
        return "-Infinity"
    if raw == fnan:
        return "NaN"
    if raw == fzero:
        return "0.0"
    bits = max(int(raw[3]), min_prec_bits)
    dps = int(math.ceil(bits * math.log10(2.0))) + 2
    return str(to_str(raw, dps))


def mpf_to_full_str(obj: Any) -> str:
    """Serialize an ``mpmath.mpf`` at full precision using ``obj.context.prec`` and mantissa width."""
    raw = obj._mpf_
    ctx_prec = int(getattr(getattr(obj, "context", None), "prec", 53))
    bits = max(int(raw[3]) if _is_raw_finite(raw) else 53, ctx_prec)
    dps = int(math.ceil(bits * math.log10(2.0))) + 2
    with mpmath.workprec(bits + 16):
        return str(mpmath.nstr(obj, n=dps))


def iv_to_full_dict(obj: Any) -> dict[str, str]:
    """Serialize an ``mpmath.iv.mpf`` as ``{"lo": ..., "hi": ...}`` at full endpoint precision."""
    a_raw, b_raw = _extract_mpi(obj)
    ctx_prec = int(getattr(getattr(obj, "context", None), "prec", 53))
    return {
        "lo": raw_mpf_to_full_str(a_raw, min_prec_bits=ctx_prec),
        "hi": raw_mpf_to_full_str(b_raw, min_prec_bits=ctx_prec),
    }


def iv_to_float_bounds(iv_x: Any) -> tuple[float, float]:
    """Convert interval endpoints to Python float64 lower/upper bounds for summary reporting."""
    a_raw, b_raw = _extract_mpi(iv_x)
    # Direct raw conversion at 64 bits avoids ambient dps truncation
    lo = float(mpmath.mp.make_mpf(a_raw))
    hi = float(mpmath.mp.make_mpf(b_raw))
    return lo, hi


def iv_lt_zero(iv_x: Any) -> bool:
    """Exact check whether entire interval is strictly negative (hi < 0)."""
    _a_raw, b_raw = _extract_mpi(iv_x)
    if not _is_raw_finite(b_raw):
        return False
    return bool(mpf_lt(b_raw, fzero))
