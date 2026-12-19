"""Exact canonical generators for calibration across all eight Transcendgram regimes.

All digit extractions for irrational constants use arbitrary-precision interval
enclosures (mpmath.iv) so that every emitted base-b digit is certified against
floating-point rounding contamination. Rational expansions use exact Fraction
long division.
"""

from __future__ import annotations

import hashlib
import math
from fractions import Fraction
from typing import Any, Callable

import mpmath
import numpy as np

from transcendgram._precision import work_mp_and_iv_dps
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
    interval_factory: Callable[[int], Any],
    *,
    base: int,
    n_digits: int,
    min_dps: int,
) -> tuple[tuple[int, ...], mpmath.mpf, int]:
    """Extract n_digits base-b digits of the fractional part, interval-certified.

    Guarantees that lower and upper interval endpoints map to the exact same
    scaled integer floor(frac * base**n_digits), retrying with doubled precision
    if an enclosure ever straddles a b-adic boundary.
    """
    needed_dps = max(min_dps, int(math.ceil(n_digits * math.log10(base))) + 64)
    for _ in range(4):
        with work_mp_and_iv_dps(needed_dps):
            iv_val = interval_factory(needed_dps)
            lo = mpmath.mpf(iv_val.a)
            hi = mpmath.mpf(iv_val.b)
            int_lo = int(mpmath.floor(lo))
            int_hi = int(mpmath.floor(hi))
            if int_lo != int_hi:
                needed_dps *= 2
                continue
            frac_lo = lo - int_lo
            frac_hi = hi - int_hi
            scale = mpmath.mpf(base) ** n_digits
            m_lo = int(mpmath.floor(frac_lo * scale))
            m_hi = int(mpmath.floor(frac_hi * scale))
            if m_lo == m_hi:
                # Convert exact integer m_lo into base-b digits (MSB first)
                digits = [0] * n_digits
                tmp = m_lo
                for idx in range(n_digits - 1, -1, -1):
                    digits[idx] = tmp % base
                    tmp //= base
                mid_val = (lo + hi) / 2
                return tuple(digits), mid_val, needed_dps
        needed_dps *= 2
    raise RuntimeError(
        f"Failed to interval-certify {n_digits} base-{base} digits (value may be a b-adic rational)."
    )


def _real_from_digits(
    digits: tuple[int, ...],
    base: int,
    dps: int,
    integer_part: int = 0,
) -> tuple[mpmath.mpf, Callable[[int], Any]]:
    """Construct exact high-precision real value and rigorous interval enclosure from digits."""
    # Exact rational value of truncated prefix: sum d_k b^{-(k+1)}
    prefix_len = min(len(digits), max(64, int(math.ceil((dps + 40) / math.log10(base)))))
    num = 0
    for d in digits[:prefix_len]:
        num = num * base + d
    denom = base**prefix_len

    with mpmath.workdps(dps + 40):
        val = mpmath.mpf(integer_part) + mpmath.mpf(num) / mpmath.mpf(denom)

    def _iv_factory(req_dps: int) -> Any:
        use_len = min(len(digits), max(64, int(math.ceil((req_dps + 40) / math.log10(base)))))
        n_int = 0
        for d in digits[:use_len]:
            n_int = n_int * base + d
        with work_mp_and_iv_dps(req_dps + 48):
            d_mp = mpmath.mpf(base) ** use_len
            lo = mpmath.mpf(integer_part) + mpmath.mpf(n_int) / d_mp
            hi = mpmath.mpf(integer_part) + mpmath.mpf(n_int + 1) / d_mp
            return mpmath.iv.mpf([lo, hi])

    return val, _iv_factory


def generate_rational(
    p: int = 1,
    q: int = 7,
    *,
    base: int = 2,
    n_digits: int = 4096,
    dps: int = 120,
) -> ArtifactBundle:
    """Exact periodic rational expansion via integer long division (zero floats)."""
    if q == 0:
        raise ValueError("Denominator q must be nonzero")
    frac = Fraction(p, q)
    # Fractional part in [0, 1)
    rem = abs(frac.numerator) % frac.denominator
    den = frac.denominator
    digits: list[int] = []
    for _ in range(n_digits):
        rem *= base
        d, rem = divmod(rem, den)
        digits.append(int(d))

    def _iv_factory(req_dps: int) -> Any:
        with work_mp_and_iv_dps(req_dps + 32):
            v = mpmath.mpf(frac.numerator) / mpmath.mpf(frac.denominator)
            return mpmath.iv.mpf([v, v])

    stream = SimpleBitStream(
        _name=f"rational_{frac.numerator}_{frac.denominator}",
        _digits=tuple(digits),
        _base=base,
        _exact_real=frac,
        _interval_factory=_iv_factory,
        _metadata={"exact_fraction": f"{frac.numerator}/{frac.denominator}", "base": base},
    )
    return ArtifactBundle(
        name=f"rational({frac.numerator}/{frac.denominator})",
        kind="rational_constant",
        bit_stream=stream,
        dps=dps,
        metadata={"numerator": frac.numerator, "denominator": frac.denominator, "base": base},
    )


def _generate_analytic_constant(
    name: str,
    interval_factory: Callable[[int], Any],
    *,
    base: int = 2,
    n_digits: int = 4096,
    dps: int = 160,
    status_note: str = "",
) -> ArtifactBundle:
    digits, mid_val, used_dps = _certify_fractional_digits(
        interval_factory, base=base, n_digits=n_digits, min_dps=dps
    )
    stream = SimpleBitStream(
        _name=name,
        _digits=digits,
        _base=base,
        _exact_real=mid_val,
        _interval_factory=interval_factory,
        _metadata={"certified_dps": used_dps, "status": status_note},
    )
    return ArtifactBundle(
        name=name,
        kind="analytic_constant",
        bit_stream=stream,
        dps=used_dps,
        metadata={"certified_dps": used_dps, "status": status_note},
    )


def generate_e(*, base: int = 2, n_digits: int = 4096, dps: int = 160) -> ArtifactBundle:
    def _iv(req_dps: int) -> Any:
        with work_mp_and_iv_dps(req_dps + 32):
            return mpmath.iv.exp(1)

    return _generate_analytic_constant(
        "e",
        _iv,
        base=base,
        n_digits=n_digits,
        dps=dps,
        status_note="Proven transcendental (Hermite 1873).",
    )


def generate_pi(*, base: int = 2, n_digits: int = 4096, dps: int = 160) -> ArtifactBundle:
    def _iv(req_dps: int) -> Any:
        with work_mp_and_iv_dps(req_dps + 32):
            return mpmath.iv.pi

    return _generate_analytic_constant(
        "pi",
        _iv,
        base=base,
        n_digits=n_digits,
        dps=dps,
        status_note="Proven transcendental (Lindemann 1882).",
    )


def generate_ln2(*, base: int = 2, n_digits: int = 4096, dps: int = 160) -> ArtifactBundle:
    def _iv(req_dps: int) -> Any:
        with work_mp_and_iv_dps(req_dps + 32):
            return mpmath.iv.log(2)

    return _generate_analytic_constant(
        "ln2",
        _iv,
        base=base,
        n_digits=n_digits,
        dps=dps,
        status_note="Proven transcendental (Lindemann-Weierstrass 1882); Landauer bit-to-nat factor.",
    )


def generate_sqrt2(*, base: int = 2, n_digits: int = 4096, dps: int = 160) -> ArtifactBundle:
    def _iv(req_dps: int) -> Any:
        with work_mp_and_iv_dps(req_dps + 32):
            return mpmath.iv.sqrt(2)

    return _generate_analytic_constant(
        "sqrt2",
        _iv,
        base=base,
        n_digits=n_digits,
        dps=dps,
        status_note="Quadratic algebraic irrational (CF = [1; 2, 2, ...]); superlinear p(n)/n (Adamczewski-Bugeaud 2007).",
    )


def generate_phi(*, base: int = 2, n_digits: int = 4096, dps: int = 160) -> ArtifactBundle:
    def _iv(req_dps: int) -> Any:
        with work_mp_and_iv_dps(req_dps + 32):
            return (1 + mpmath.iv.sqrt(5)) / 2

    return _generate_analytic_constant(
        "phi",
        _iv,
        base=base,
        n_digits=n_digits,
        dps=dps,
        status_note="Golden ratio (CF = [1; 1, 1, ...]); maximally badly approximable Hurwitz/Lagrange baseline.",
    )


def generate_thue_morse(*, n_digits: int = 4096, dps: int = 160) -> ArtifactBundle:
    """Exact Prouhet-Thue-Morse binary sequence t_n = popcount(n) mod 2."""
    digits = tuple(i.bit_count() & 1 for i in range(n_digits))
    val, iv_factory = _real_from_digits(digits, base=2, dps=dps)
    stream = SimpleBitStream(
        _name="tau",
        _digits=digits,
        _base=2,
        _exact_real=val,
        _interval_factory=iv_factory,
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
        metadata={"automatic_base": 2, "expected_dfao_states": 2},
    )


def generate_champernowne(
    *,
    base: int = 2,
    n_digits: int = 8192,
    dps: int = 160,
) -> ArtifactBundle:
    """Exact base-b Champernowne constant C_b = 0.(1)(2)(3)..._b."""
    if base < 2:
        raise ValueError(f"base must be >= 2, got {base}")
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
    exact_digits = tuple(digits[:n_digits])
    val, iv_factory = _real_from_digits(exact_digits, base=base, dps=dps)
    stream = SimpleBitStream(
        _name=f"C_{base}",
        _digits=exact_digits,
        _base=base,
        _exact_real=val,
        _interval_factory=iv_factory,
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
        metadata={"base": base},
    )


def generate_euler_mascheroni(
    *,
    base: int = 2,
    n_digits: int = 4096,
    dps: int = 160,
    harmonic_n: int = 2048,
) -> ArtifactBundle:
    """Euler-Mascheroni constant gamma paired with harmonic-minus-log discretization witness.

    Explicitly records that irrationality/transcendence of gamma is OPEN.
    """

    def _iv(req_dps: int) -> Any:
        # Compute gamma at req_dps + 48 and form a certified enclosure +/- 10^{-(req_dps+30)}
        with work_mp_and_iv_dps(req_dps + 48):
            g = mpmath.euler
            eps = mpmath.mpf(10) ** (-(req_dps + 30))
            return mpmath.iv.mpf([g - eps, g + eps])

    digits, mid_val, used_dps = _certify_fractional_digits(
        _iv, base=base, n_digits=n_digits, min_dps=dps
    )
    stream = SimpleBitStream(
        _name="gamma",
        _digits=digits,
        _base=base,
        _exact_real=mid_val,
        _interval_factory=_iv,
        _metadata={
            "certified_dps": used_dps,
            "open_conjecture_guardrail": "Irrationality and transcendence of gamma are OPEN problems.",
        },
    )
    # Harmonic series f(k) = 1/k vs exact integral int_1^N (1/t) dt = ln(N)
    k_vals = np.arange(1, harmonic_n + 1, dtype=np.float64)
    f_vals = 1.0 / k_vals
    exact_integral = float(math.log(harmonic_n))
    # Quantized twin on uniform step q = 2^-8 to exhibit discrete overhang
    q_step = 2.0 ** -8
    quantized = np.round(f_vals / q_step) * q_step
    seq = SimpleRealSequence(
        _name="gamma_harmonic_series",
        _values=f_vals,
        _continuous_integral=exact_integral,
        _quantized_values=quantized,
        _quantization_step=q_step,
        _thresholds=(0.5, 0.25, 0.125, 0.0625, 0.03125),
        _exact_real=mid_val,
        _interval_factory=_iv,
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
        dps=used_dps,
        metadata={
            "harmonic_n": harmonic_n,
            "open_conjecture_guardrail": "Irrationality and transcendence of gamma are OPEN problems.",
        },
    )


def generate_omega_proxy(
    *,
    base: int = 2,
    n_digits: int = 8192,
    seed: int | str = 0,
    dps: int = 160,
) -> ArtifactBundle:
    """Deterministic SHA-256 CTR CSPRNG stream explicitly labeled as an EMPIRICAL_PROXY.

    Chaitin's Omega is uncomputable; this generator provides a reproducible
    cryptographically pseudorandom calibration stream for Regime 8.
    """
    if base < 2 or base > 256:
        raise ValueError(f"base must be in [2, 256], got {base}")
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
        # Unbiased rejection sampling over 0..255
        limit = (256 // base) * base
        while len(digits) < n_digits:
            digest = hashlib.sha256(seed_bytes + counter.to_bytes(8, "big")).digest()
            for byte in digest:
                if byte < limit:
                    digits.append(byte % base)
                    if len(digits) == n_digits:
                        break
            counter += 1

    exact_digits = tuple(digits[:n_digits])
    val, iv_factory = _real_from_digits(exact_digits, base=base, dps=dps)
    stream = SimpleBitStream(
        _name="omega_proxy",
        _digits=exact_digits,
        _base=base,
        _exact_real=val,
        _interval_factory=iv_factory,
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
) -> ArtifactBundle:
    """Pure lossless phase rotation e^{i theta t} with exact unitary/orthogonal operator."""
    if theta is None:
        # Golden angle 2*pi / phi^2 (irrational rotation, non-resonant)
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
        metadata={"theta": theta, "steps": steps, "dim": dim},
    )


def generate_dissipative_contraction(
    *,
    scale: float = 0.75,
    theta: float | None = None,
    steps: int = 512,
    dim: int = 2,
    dps: int = 120,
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

    # Symbolic kneading/itinerary bit stream (partition at critical point x = 0.5)
    sym_bits = tuple(1 if float(v) >= 0.5 else 0 for v in xs)
    q_step = 2.0 ** -8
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
