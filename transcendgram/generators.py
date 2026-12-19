"""Exact canonical generators for calibration across all eight Transcendgram regimes.

All real constants are backed by lazy fuel-bounded ``ComputableReal`` outward-rounded
interval enclosures (``mpmath.iv``), including a mathematically certified alternating
Euler-Maclaurin bracket for Euler-Mascheroni (gamma). Rational expansions use exact
``Fraction`` long division and strictly outward-rounded rational intervals.
"""

from __future__ import annotations

import functools
import hashlib
import math
from fractions import Fraction
from typing import Any, Callable

import mpmath
import numpy as np

from transcendgram._precision import (
    ComputableReal,
    PrecisionBudget,
    PrecisionExhaustedError,
    certified_floor,
    certified_fraction_interval,
    dps_to_prec_bits,
    iv_union,
    iv_width_le_pow2,
    refine_until,
    work_iv_prec,
)
from transcendgram.adapters import (
    ArtifactBundle,
    ParameterSweepSpec,
    SimpleBitStream,
    SimpleOperator,
    SimpleRealSequence,
    SimpleTrajectory,
)

# High-precision Feigenbaum accumulation point for logistic map x_{n+1} = mu x_n (1 - x_n)
FEIGENBAUM_MU_INF = 3.5699456718709449018420051513864989314


def _certify_fractional_digits(
    creal: ComputableReal,
    *,
    base: int,
    n_digits: int,
    budget: PrecisionBudget,
) -> tuple[tuple[int, ...], int]:
    """Extract n_digits base-b digits of the fractional part strictly in mpmath.iv.

    Uses ``refine_until`` and exact dyadic ``certified_floor`` with zero midpoint or
    endpoint-unpacking leakage. Raises ``PrecisionExhaustedError`` if fuel runs out.
    """
    needed_bits = max(
        budget.initial_prec_bits,
        int(math.ceil(n_digits * math.log2(base))) + 64,
    )
    local_budget = PrecisionBudget(
        initial_prec_bits=needed_bits,
        max_prec_bits=max(budget.max_prec_bits, needed_bits * 8),
        max_refinements=max(budget.max_refinements, 6),
    )

    def _resolve(iv_val: Any, _cur_bits: int) -> tuple[int, ...] | None:
        int_part = certified_floor(iv_val)
        if int_part is None:
            return None
        frac_iv = iv_val - int_part
        scaled = frac_iv * (mpmath.iv.mpf(base) ** n_digits)
        m = certified_floor(scaled)
        if m is None:
            return None
        digits = [0] * n_digits
        tmp = m
        for idx in range(n_digits - 1, -1, -1):
            digits[idx] = tmp % base
            tmp //= base
        return tuple(digits)

    digits_out, used_bits, exhausted = refine_until(creal, _resolve, local_budget)
    if exhausted or digits_out is None:
        raise PrecisionExhaustedError(
            f"Precision budget exhausted certifying {n_digits} base-{base} digits for "
            f"{creal.label or 'ComputableReal'} at {used_bits} bits."
        )
    return digits_out, used_bits


def _computable_real_from_digit_oracle(
    digit_oracle: Callable[[int], tuple[int, ...]],
    *,
    base: int,
    integer_part: int = 0,
    label: str = "",
) -> ComputableReal:
    """Build a lazy ComputableReal from an on-demand exact base-b digit generator."""

    def _enclosure(prec_bits: int) -> Any:
        use_len = max(64, int(math.ceil((prec_bits + 16) / math.log2(base))))
        digits = digit_oracle(use_len)
        n_int = 0
        for d in digits[:use_len]:
            n_int = n_int * base + d
        with work_iv_prec(prec_bits + 32):
            denom_iv = mpmath.iv.mpf(base) ** use_len
            lo_iv = mpmath.iv.mpf(integer_part) + mpmath.iv.mpf(n_int) / denom_iv
            hi_iv = mpmath.iv.mpf(integer_part) + mpmath.iv.mpf(n_int + 1) / denom_iv
            return mpmath.iv.make_mpf((lo_iv._mpi_[0], hi_iv._mpi_[1]))

    return ComputableReal(enclosure_fn=_enclosure, is_certified=True, label=label)


@functools.lru_cache(maxsize=None)
def _bernfrac_cached(two_j: int) -> tuple[int, int]:
    """Exact rational Bernoulli number B_{2j} = (numerator, denominator), cached."""
    num, den = mpmath.bernfrac(two_j)
    return int(num), int(den)


@functools.lru_cache(maxsize=64)
def _certified_gamma_enclosure_cached(prec_bits: int) -> Any:
    """Certified alternating Euler-Maclaurin mpmath.iv enclosure for Euler-Mascheroni gamma.

    Uses:
        S_m(N) = sum_{k=1}^N 1/k - ln(N) - 1/(2N) + sum_{j=1}^m B_{2j} / (2j * N^{2j})
    Because the remainder strictly alternates in sign with the first omitted term for
    all N >= 1, m >= 1, gamma lies strictly between S_m(N) and S_{m+1}(N).
    """
    n_val = max(10, int(math.ceil(0.12 * prec_bits)) + 8)
    for _attempt in range(2):
        m_val = max(4, int(math.floor(math.pi * n_val)))
        work_bits = prec_bits + 64
        with work_iv_prec(work_bits):
            one = mpmath.iv.mpf(1)
            h_n = mpmath.iv.mpf(0)
            for k in range(1, n_val + 1):
                h_n += one / mpmath.iv.mpf(k)
            base_iv = h_n - mpmath.iv.log(mpmath.iv.mpf(n_val)) - one / mpmath.iv.mpf(2 * n_val)
            n_iv = mpmath.iv.mpf(n_val)
            n2_iv = n_iv * n_iv
            n_pow = n2_iv
            s_m = base_iv
            for j in range(1, m_val + 1):
                num, den = _bernfrac_cached(2 * j)
                b_iv = certified_fraction_interval(Fraction(num, den), work_bits)
                s_m += b_iv / (mpmath.iv.mpf(2 * j) * n_pow)
                n_pow = n_pow * n2_iv
            num_next, den_next = _bernfrac_cached(2 * (m_val + 1))
            b_next = certified_fraction_interval(Fraction(num_next, den_next), work_bits)
            s_next = s_m + b_next / (mpmath.iv.mpf(2 * (m_val + 1)) * n_pow)
            res = iv_union(s_m, s_next)
        if iv_width_le_pow2(res, prec_bits):
            return res
        n_val = int(math.ceil(n_val * 1.35)) + 8
    return res


def generate_rational(
    p: int = 1,
    q: int = 7,
    *,
    base: int = 2,
    n_digits: int = 4096,
    dps: int = 120,
    max_dps: int = 4096,
) -> ArtifactBundle:
    """Exact periodic rational expansion via integer long division and outward-rounded interval."""
    if q == 0:
        raise ValueError("Denominator q must be nonzero")
    frac = Fraction(p, q)
    rem = abs(frac.numerator) % frac.denominator
    den = frac.denominator
    digits: list[int] = []
    for _ in range(n_digits):
        rem *= base
        d, rem = divmod(rem, den)
        digits.append(int(d))

    creal = ComputableReal(
        enclosure_fn=lambda prec_bits: certified_fraction_interval(frac, prec_bits),
        exact_fraction=frac,
        is_certified=True,
        label=f"{frac.numerator}/{frac.denominator}",
    )
    stream = SimpleBitStream(
        _name=f"rational_{frac.numerator}_{frac.denominator}",
        _digits=tuple(digits),
        _base=base,
        _exact_real=frac,
        _computable_real=creal,
        _metadata={"exact_fraction": f"{frac.numerator}/{frac.denominator}", "base": base},
    )
    return ArtifactBundle(
        name=f"rational({frac.numerator}/{frac.denominator})",
        kind="rational_constant",
        bit_stream=stream,
        dps=dps,
        max_dps=max(max_dps, dps),
        metadata={"numerator": frac.numerator, "denominator": frac.denominator, "base": base},
    )


def _generate_analytic_constant(
    name: str,
    creal: ComputableReal,
    *,
    base: int = 2,
    n_digits: int = 4096,
    dps: int = 160,
    max_dps: int = 4096,
    status_note: str = "",
) -> ArtifactBundle:
    budget = PrecisionBudget.from_dps(dps, max(max_dps, dps))
    digits, used_bits = _certify_fractional_digits(
        creal, base=base, n_digits=n_digits, budget=budget
    )
    stream = SimpleBitStream(
        _name=name,
        _digits=digits,
        _base=base,
        _computable_real=creal,
        _metadata={"certified_digit_prec_bits": used_bits, "status": status_note},
    )
    return ArtifactBundle(
        name=name,
        kind="analytic_constant",
        bit_stream=stream,
        dps=dps,
        max_dps=max(max_dps, dps),
        metadata={"certified_digit_prec_bits": used_bits, "status": status_note},
    )


def generate_e(
    *,
    base: int = 2,
    n_digits: int = 4096,
    dps: int = 160,
    max_dps: int = 4096,
) -> ArtifactBundle:
    def _enc(prec_bits: int) -> Any:
        with work_iv_prec(prec_bits + 32):
            return mpmath.iv.exp(1)

    return _generate_analytic_constant(
        "e",
        ComputableReal(enclosure_fn=_enc, is_certified=True, label="e"),
        base=base,
        n_digits=n_digits,
        dps=dps,
        max_dps=max_dps,
        status_note="Proven transcendental (Hermite 1873).",
    )


def generate_pi(
    *,
    base: int = 2,
    n_digits: int = 4096,
    dps: int = 160,
    max_dps: int = 4096,
) -> ArtifactBundle:
    def _enc(prec_bits: int) -> Any:
        with work_iv_prec(prec_bits + 32):
            return mpmath.iv.pi

    return _generate_analytic_constant(
        "pi",
        ComputableReal(enclosure_fn=_enc, is_certified=True, label="pi"),
        base=base,
        n_digits=n_digits,
        dps=dps,
        max_dps=max_dps,
        status_note="Proven transcendental (Lindemann 1882).",
    )


def generate_ln2(
    *,
    base: int = 2,
    n_digits: int = 4096,
    dps: int = 160,
    max_dps: int = 4096,
) -> ArtifactBundle:
    def _enc(prec_bits: int) -> Any:
        with work_iv_prec(prec_bits + 32):
            return mpmath.iv.log(2)

    return _generate_analytic_constant(
        "ln2",
        ComputableReal(enclosure_fn=_enc, is_certified=True, label="ln2"),
        base=base,
        n_digits=n_digits,
        dps=dps,
        max_dps=max_dps,
        status_note="Proven transcendental (Lindemann-Weierstrass 1882); Landauer bit-to-nat factor.",
    )


def generate_sqrt2(
    *,
    base: int = 2,
    n_digits: int = 4096,
    dps: int = 160,
    max_dps: int = 4096,
) -> ArtifactBundle:
    def _enc(prec_bits: int) -> Any:
        with work_iv_prec(prec_bits + 32):
            return mpmath.iv.sqrt(2)

    return _generate_analytic_constant(
        "sqrt2",
        ComputableReal(enclosure_fn=_enc, is_certified=True, label="sqrt2"),
        base=base,
        n_digits=n_digits,
        dps=dps,
        max_dps=max_dps,
        status_note="Quadratic algebraic irrational (CF = [1; 2, 2, ...]); superlinear p(n)/n (Adamczewski-Bugeaud 2007).",
    )


def generate_phi(
    *,
    base: int = 2,
    n_digits: int = 4096,
    dps: int = 160,
    max_dps: int = 4096,
) -> ArtifactBundle:
    def _enc(prec_bits: int) -> Any:
        with work_iv_prec(prec_bits + 32):
            return (1 + mpmath.iv.sqrt(5)) / 2

    return _generate_analytic_constant(
        "phi",
        ComputableReal(enclosure_fn=_enc, is_certified=True, label="phi"),
        base=base,
        n_digits=n_digits,
        dps=dps,
        max_dps=max_dps,
        status_note="Golden ratio (CF = [1; 1, 1, ...]); maximally badly approximable Hurwitz/Lagrange baseline.",
    )


def _thue_morse_digits(n_digits: int) -> tuple[int, ...]:
    return tuple(i.bit_count() & 1 for i in range(n_digits))


def generate_thue_morse(
    *,
    n_digits: int = 4096,
    dps: int = 160,
    max_dps: int = 4096,
) -> ArtifactBundle:
    """Exact Prouhet-Thue-Morse binary sequence t_n = popcount(n) mod 2 with lazy digit oracle."""
    digits = _thue_morse_digits(n_digits)

    def _oracle(needed_len: int) -> tuple[int, ...]:
        if needed_len <= len(digits):
            return digits[:needed_len]
        return _thue_morse_digits(needed_len)

    creal = _computable_real_from_digit_oracle(_oracle, base=2, integer_part=0, label="tau")
    stream = SimpleBitStream(
        _name="tau",
        _digits=digits,
        _base=2,
        _computable_real=creal,
        _metadata={
            "definition": "t_n = popcount(n) mod 2; Prouhet-Thue-Morse constant sum t_n 2^{-(n+1)}",
            "status": "2-automatic, 2-state minimal DFAO, proven transcendental (Mahler 1929; Adamczewski-Bugeaud 2007).",
        },
    )
    return ArtifactBundle(
        name="tau",
        kind="automatic_constant",
        bit_stream=stream,
        dps=dps,
        max_dps=max(max_dps, dps),
        metadata={"automatic_base": 2, "expected_dfao_states": 2},
    )


def _champernowne_digits(base: int, n_digits: int) -> tuple[int, ...]:
    digits: list[int] = []
    k = 1
    while len(digits) < n_digits:
        tmp = k
        rep: list[int] = []
        while tmp > 0:
            rep.append(tmp % base)
            tmp //= base
        rep.reverse()
        digits.extend(rep)
        k += 1
    return tuple(digits[:n_digits])


def generate_champernowne(
    *,
    base: int = 2,
    n_digits: int = 8192,
    dps: int = 160,
    max_dps: int = 4096,
) -> ArtifactBundle:
    """Exact base-b Champernowne constant C_b = 0.(1)(2)(3)..._b with lazy digit oracle."""
    if base < 2:
        raise ValueError(f"base must be >= 2, got {base}")
    exact_digits = _champernowne_digits(base, n_digits)

    def _oracle(needed_len: int) -> tuple[int, ...]:
        if needed_len <= len(exact_digits):
            return exact_digits[:needed_len]
        return _champernowne_digits(base, needed_len)

    creal = _computable_real_from_digit_oracle(_oracle, base=base, integer_part=0, label=f"C_{base}")
    stream = SimpleBitStream(
        _name=f"C_{base}",
        _digits=exact_digits,
        _base=base,
        _computable_real=creal,
        _metadata={
            "definition": f"Concatenation of positive integers in base {base}",
            "status": f"Proven Borel normal in base {base} (Champernowne 1933) and transcendental (Mahler 1937); trivial counter generator.",
        },
    )
    return ArtifactBundle(
        name=f"C_{base}",
        kind="normal_decoy",
        bit_stream=stream,
        dps=dps,
        max_dps=max(max_dps, dps),
        metadata={"base": base},
    )


def generate_euler_mascheroni(
    *,
    base: int = 2,
    n_digits: int = 4096,
    dps: int = 160,
    max_dps: int = 4096,
    harmonic_n: int = 2048,
) -> ArtifactBundle:
    """Euler-Mascheroni constant gamma via certified alternating Euler-Maclaurin bracket.

    Explicitly records that irrationality/transcendence of gamma is OPEN.
    """
    creal = ComputableReal(
        enclosure_fn=_certified_gamma_enclosure_cached,
        is_certified=True,
        label="gamma",
    )
    budget = PrecisionBudget.from_dps(dps, max(max_dps, dps))
    digits, used_bits = _certify_fractional_digits(
        creal, base=base, n_digits=n_digits, budget=budget
    )
    stream = SimpleBitStream(
        _name="gamma",
        _digits=digits,
        _base=base,
        _computable_real=creal,
        _metadata={
            "certified_digit_prec_bits": used_bits,
            "enclosure_method": "alternating_euler_maclaurin_bracket",
            "open_conjecture_guardrail": "Irrationality and transcendence of gamma are OPEN problems.",
        },
    )
    k_vals = np.arange(1, harmonic_n + 1, dtype=np.float64)
    f_vals = 1.0 / k_vals
    exact_integral = float(math.log(harmonic_n))
    q_step = 2.0**-8
    quantized = np.round(f_vals / q_step) * q_step
    seq = SimpleRealSequence(
        _name="gamma_harmonic_series",
        _values=f_vals,
        _continuous_integral=exact_integral,
        _quantized_values=quantized,
        _quantization_step=q_step,
        _thresholds=(0.5, 0.25, 0.125, 0.0625, 0.03125),
        _computable_real=creal,
        _metadata={
            "harmonic_n": harmonic_n,
            "exact_integral": "ln(N)",
            "asymptotic_limit": "H_N - ln(N) -> gamma",
            "open_conjecture_guardrail": "Irrationality and transcendence of gamma are OPEN problems.",
        },
    )
    return ArtifactBundle(
        name="gamma",
        kind="discretization_constant",
        bit_stream=stream,
        real_sequence=seq,
        dps=dps,
        max_dps=max(max_dps, dps),
        metadata={
            "harmonic_n": harmonic_n,
            "certified_digit_prec_bits": used_bits,
            "enclosure_method": "alternating_euler_maclaurin_bracket",
            "open_conjecture_guardrail": "Irrationality and transcendence of gamma are OPEN problems.",
        },
    )


def _omega_proxy_digits(base: int, n_digits: int, seed: int | str) -> tuple[int, ...]:
    seed_bytes = f"transcendgram-omega-proxy-v1|{seed}|base={base}".encode("utf-8")
    digits: list[int] = []
    counter = 0

    if base == 2:
        while len(digits) < n_digits:
            digest = hashlib.sha256(seed_bytes + counter.to_bytes(8, "big")).digest()
            for byte in digest:
                for shift in range(7, -1, -1):
                    digits.append((byte >> shift) & 1)
                    if len(digits) == n_digits:
                        break
                if len(digits) == n_digits:
                    break
            counter += 1
    else:
        limit = (256 // base) * base
        while len(digits) < n_digits:
            digest = hashlib.sha256(seed_bytes + counter.to_bytes(8, "big")).digest()
            for byte in digest:
                if byte < limit:
                    digits.append(byte % base)
                    if len(digits) == n_digits:
                        break
            counter += 1
    return tuple(digits[:n_digits])


def generate_omega_proxy(
    *,
    base: int = 2,
    n_digits: int = 8192,
    seed: int | str = 0,
    dps: int = 160,
    max_dps: int = 4096,
) -> ArtifactBundle:
    """Deterministic SHA-256 CTR CSPRNG stream explicitly labeled as an EMPIRICAL_PROXY."""
    if base < 2 or base > 256:
        raise ValueError(f"base must be in [2, 256], got {base}")
    exact_digits = _omega_proxy_digits(base, n_digits, seed)

    def _oracle(needed_len: int) -> tuple[int, ...]:
        if needed_len <= len(exact_digits):
            return exact_digits[:needed_len]
        return _omega_proxy_digits(base, needed_len, seed)

    creal = _computable_real_from_digit_oracle(_oracle, base=base, integer_part=0, label="omega_proxy")
    stream = SimpleBitStream(
        _name="omega_proxy",
        _digits=exact_digits,
        _base=base,
        _computable_real=creal,
        _metadata={
            "rigor_warning": "EMPIRICAL_PROXY ONLY: SHA-256 CTR DRBG; Chaitin's Omega is uncomputable.",
            "seed": seed,
            "base": base,
        },
    )
    return ArtifactBundle(
        name="omega_proxy",
        kind="incompressibility_proxy",
        bit_stream=stream,
        seed=seed,
        dps=dps,
        max_dps=max(max_dps, dps),
        metadata={
            "rigor_warning": "EMPIRICAL_PROXY ONLY: Chaitin's Omega is uncomputable.",
            "seed": seed,
            "base": base,
        },
    )


def generate_unitary_rotation(
    *,
    theta: float | None = None,
    steps: int = 1024,
    dim: int = 2,
    dps: int = 120,
    max_dps: int = 4096,
) -> ArtifactBundle:
    """Pure lossless phase rotation e^{i theta t} with exact unitary/orthogonal operator."""
    if theta is None:
        phi = (1.0 + math.sqrt(5.0)) / 2.0
        theta = 2.0 * math.pi / (phi * phi)
    if dim == 1:
        u_mat = np.array([[np.exp(1j * theta)]], dtype=np.complex128)
        v0 = np.array([1.0 + 0.0j], dtype=np.complex128)
        states = np.exp(1j * theta * np.arange(steps, dtype=np.float64))[:, None]
        complex_seq = states[:, 0]
    elif dim == 2:
        c, s = math.cos(theta), math.sin(theta)
        u_mat = np.array([[c, -s], [s, c]], dtype=np.float64)
        v0 = np.array([1.0, 0.0], dtype=np.float64)
        angles = theta * np.arange(steps, dtype=np.float64)
        states = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        complex_seq = np.exp(1j * angles)
    else:
        raise ValueError(f"dim must be 1 or 2 for canonical unitary rotation, got {dim}")

    jacobians = np.repeat(u_mat[None, :, :], max(1, steps - 1), axis=0)
    operator = SimpleOperator(
        _name="unitary_rotation_op",
        _matrices=(u_mat,),
        _initial_state=v0,
        _metadata={"theta": theta, "dim": dim},
    )
    trajectory = SimpleTrajectory(
        _name="unitary_rotation_traj",
        _states=states,
        _jacobians=jacobians,
        _metadata={"theta": theta, "dim": dim},
    )
    real_seq = SimpleRealSequence(
        _name="unitary_rotation_phase",
        _values=complex_seq,
        _metadata={"theta": theta, "representation": "exp(i * theta * t)"},
    )
    return ArtifactBundle(
        name="unitary_rotation",
        kind="unitary_system",
        real_sequence=real_seq,
        trajectory=trajectory,
        operator=operator,
        dps=dps,
        max_dps=max(max_dps, dps),
        metadata={"theta": theta, "steps": steps, "dim": dim},
    )


def generate_dissipative_contraction(
    *,
    scale: float = 0.75,
    theta: float | None = None,
    steps: int = 512,
    dim: int = 2,
    dps: int = 120,
    max_dps: int = 4096,
) -> ArtifactBundle:
    """Dissipative contracting linear system v_{t+1} = scale * R(theta) v_t (0 < scale < 1)."""
    if not (0.0 < scale < 1.0):
        raise ValueError(f"Contraction scale must lie in (0, 1), got {scale}")
    if theta is None:
        phi = (1.0 + math.sqrt(5.0)) / 2.0
        theta = 2.0 * math.pi / (phi * phi)
    if dim == 1:
        a_mat = np.array([[scale * np.exp(1j * theta)]], dtype=np.complex128)
        v0 = np.array([1.0 + 0.0j], dtype=np.complex128)
        t_idx = np.arange(steps, dtype=np.float64)
        states = ((scale**t_idx) * np.exp(1j * theta * t_idx))[:, None]
        seq_vals = states[:, 0]
    elif dim == 2:
        c, s = math.cos(theta), math.sin(theta)
        a_mat = scale * np.array([[c, -s], [s, c]], dtype=np.float64)
        v0 = np.array([1.0, 0.0], dtype=np.float64)
        t_idx = np.arange(steps, dtype=np.float64)
        radii = scale**t_idx
        angles = theta * t_idx
        states = np.stack([radii * np.cos(angles), radii * np.sin(angles)], axis=1)
        seq_vals = radii * np.exp(1j * angles)
    else:
        raise ValueError(f"dim must be 1 or 2, got {dim}")

    jacobians = np.repeat(a_mat[None, :, :], max(1, steps - 1), axis=0)
    operator = SimpleOperator(
        _name="dissipative_contraction_op",
        _matrices=(a_mat,),
        _initial_state=v0,
        _metadata={"scale": scale, "theta": theta, "dim": dim},
    )
    trajectory = SimpleTrajectory(
        _name="dissipative_contraction_traj",
        _states=states,
        _jacobians=jacobians,
        _metadata={"scale": scale, "theta": theta, "dim": dim},
    )
    real_seq = SimpleRealSequence(
        _name="dissipative_contraction_seq",
        _values=seq_vals,
        _metadata={"scale": scale, "theta": theta},
    )
    return ArtifactBundle(
        name="dissipative_contraction",
        kind="dissipative_system",
        real_sequence=real_seq,
        trajectory=trajectory,
        operator=operator,
        dps=dps,
        max_dps=max(max_dps, dps),
        metadata={"scale": scale, "theta": theta, "steps": steps, "dim": dim},
    )


def _logistic_map(x: np.ndarray, mu: float) -> np.ndarray:
    return mu * x * (1.0 - x)


def _logistic_jac(x: np.ndarray, mu: float) -> np.ndarray:
    return np.array([[mu * (1.0 - 2.0 * float(x[0]))]], dtype=np.float64)


def generate_logistic(
    *,
    mu: float = 3.9,
    steps: int = 2048,
    burn_in: int = 1000,
    x0: float = 0.3141592653589793,
    include_sweep: bool = False,
    sweep_range: tuple[float, float] = (2.6, 3.95),
    sweep_points: int = 140,
    name: str | None = None,
    dps: int = 120,
    max_dps: int = 4096,
) -> ArtifactBundle:
    """Logistic map x_{t+1} = mu x_t (1 - x_t) with exact analytic Jacobian and symbolic stream."""
    x = float(x0)
    for _ in range(burn_in):
        x = mu * x * (1.0 - x)
    xs = np.empty(steps, dtype=np.float64)
    jacs = np.empty((steps - 1, 1, 1), dtype=np.float64)
    for t in range(steps):
        xs[t] = x
        if t < steps - 1:
            jacs[t, 0, 0] = mu * (1.0 - 2.0 * x)
            x = mu * x * (1.0 - x)

    sym_bits = tuple(1 if float(v) >= 0.5 else 0 for v in xs)
    q_step = 2.0**-8
    q_xs = np.round(xs / q_step) * q_step

    sweep_spec: ParameterSweepSpec | None = None
    if include_sweep:
        mu_vals = tuple(float(m) for m in np.linspace(sweep_range[0], sweep_range[1], sweep_points))
        sweep_spec = ParameterSweepSpec(
            map_fn=_logistic_map,
            jacobian_fn=_logistic_jac,
            x0=np.array([x0], dtype=np.float64),
            mu_values=mu_vals,
            parameter_name="mu",
            burn_in=1000,
            measure_steps=256,
            max_period=64,
        )

    label = name or f"logistic(mu={mu:.6g})"
    stream = SimpleBitStream(
        _name=f"{label}_itinerary",
        _digits=sym_bits,
        _base=2,
        _metadata={"partition": "x >= 0.5", "mu": mu},
    )
    real_seq = SimpleRealSequence(
        _name=f"{label}_values",
        _values=xs,
        _quantized_values=q_xs,
        _quantization_step=q_step,
        _thresholds=(0.5,),
        _metadata={"mu": mu},
    )
    trajectory = SimpleTrajectory(
        _name=label,
        _states=xs[:, None],
        _jacobians=jacs,
        _quantized_states=q_xs[:, None],
        _thresholds=(0.5,),
        _parameter_sweep=sweep_spec,
        _metadata={
            "mu": mu,
            "x0": x0,
            "burn_in": burn_in,
            "open_conjecture_guardrail": "Irrationality and transcendence of Feigenbaum's delta are OPEN problems.",
        },
    )
    return ArtifactBundle(
        name=label,
        kind="dynamical_system",
        bit_stream=stream,
        real_sequence=real_seq,
        trajectory=trajectory,
        dps=dps,
        max_dps=max(max_dps, dps),
        metadata={"mu": mu, "x0": x0, "burn_in": burn_in, "include_sweep": include_sweep},
    )


BUILTIN_GENERATORS: dict[str, Callable[..., ArtifactBundle]] = {
    "rational": generate_rational,
    "e": generate_e,
    "pi": generate_pi,
    "ln2": generate_ln2,
    "sqrt2": generate_sqrt2,
    "phi": generate_phi,
    "tau": generate_thue_morse,
    "C_2": generate_champernowne,
    "gamma": generate_euler_mascheroni,
    "omega_proxy": generate_omega_proxy,
    "unitary_rotation": generate_unitary_rotation,
    "dissipative_contraction": generate_dissipative_contraction,
    "logistic_periodic": lambda **kw: generate_logistic(
        mu=kw.pop("mu", 3.2), name="logistic_periodic", **kw
    ),
    "logistic_feigenbaum": lambda **kw: generate_logistic(
        mu=kw.pop("mu", FEIGENBAUM_MU_INF), name="logistic_feigenbaum", **kw
    ),
    "logistic_chaotic": lambda **kw: generate_logistic(
        mu=kw.pop("mu", 4.0), name="logistic_chaotic", **kw
    ),
    "logistic_sweep": lambda **kw: generate_logistic(
        mu=kw.pop("mu", FEIGENBAUM_MU_INF),
        include_sweep=True,
        name="logistic_sweep",
        **kw,
    ),
}


def list_builtins() -> tuple[str, ...]:
    """Return canonical names of all built-in calibration generators."""
    return tuple(BUILTIN_GENERATORS.keys())


def get_builtin(name: str, **kwargs: Any) -> ArtifactBundle:
    """Instantiate a built-in calibration artifact by canonical name."""
    aliases = {
        "c2": "C_2",
        "c_2": "C_2",
        "champernowne": "C_2",
        "thue_morse": "tau",
        "thue-morse": "tau",
        "ln(2)": "ln2",
        "sqrt(2)": "sqrt2",
        "omega": "omega_proxy",
    }
    key = aliases.get(name.lower(), name)
    if key not in BUILTIN_GENERATORS:
        available = ", ".join(BUILTIN_GENERATORS.keys())
        raise KeyError(f"Unknown built-in artifact {name!r}. Available: {available}")
    return BUILTIN_GENERATORS[key](**kwargs)
