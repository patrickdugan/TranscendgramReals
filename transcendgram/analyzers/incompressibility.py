"""Regime 8: Incompressibility / Oracle Horizon (Omega — Chaitin).

Guardrail: Chaitin's halting probability Omega and exact Kolmogorov complexity
K(x) are mathematically UNCOMPUTABLE. Every metric emitted by this module is
strictly tagged RigorTier.EMPIRICAL_PROXY: round-trip-verified prefix-free
multi-compressor upper bounds on K(x) combined with NIST SP 800-22 statistical
randomness tests (including both Forward and Backward Cumulative Sums).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.special import erfc, gammaincc

from transcendgram._compression import multi_compressor_bounds
from transcendgram.adapters import ArtifactBundle
from transcendgram.schema import MetricValue, RegimeResult, RigorTier


def _digits_to_bits(digits: tuple[int, ...], base: int) -> np.ndarray:
    """Convert base-b digits to a deterministic binary array for NIST SP 800-22 tests."""
    if base == 2:
        return np.asarray(digits, dtype=np.int8)
    width = max(1, math.ceil(math.log2(base)))
    bits = np.empty(len(digits) * width, dtype=np.int8)
    pos = 0
    for d in digits:
        for shift in range(width - 1, -1, -1):
            bits[pos] = (d >> shift) & 1
            pos += 1
    return bits


def _nist_monobit(bits: np.ndarray) -> float:
    """NIST SP 800-22 Section 2.1 Frequency (Monobit) Test."""
    n = len(bits)
    if n < 10:
        return 1.0
    s_obs = abs(float(np.sum(2 * bits - 1))) / math.sqrt(n)
    return float(erfc(s_obs / math.sqrt(2.0)))


def _nist_block_frequency(bits: np.ndarray, block_size: int = 128) -> float:
    """NIST SP 800-22 Section 2.2 Frequency Test within a Block."""
    n = len(bits)
    m = min(block_size, max(8, n // 16))
    num_blocks = n // m
    if num_blocks < 2:
        return 1.0
    reshaped = bits[: num_blocks * m].reshape(num_blocks, m)
    props = np.mean(reshaped, axis=1)
    chi2_stat = 4.0 * m * float(np.sum((props - 0.5) ** 2))
    return float(gammaincc(num_blocks / 2.0, chi2_stat / 2.0))


def _nist_runs(bits: np.ndarray) -> float:
    """NIST SP 800-22 Section 2.3 Runs Test."""
    n = len(bits)
    if n < 10:
        return 1.0
    pi = float(np.mean(bits))
    tau = 2.0 / math.sqrt(n)
    if abs(pi - 0.5) >= tau:
        return 0.0
    v_obs = 1.0 + float(np.sum(bits[1:] != bits[:-1]))
    denom = 2.0 * math.sqrt(2.0 * n) * pi * (1.0 - pi)
    if denom <= 1e-15:
        return 0.0
    return float(erfc(abs(v_obs - 2.0 * n * pi * (1.0 - pi)) / denom))


def _nist_dft_spectral(bits: np.ndarray) -> float:
    """NIST SP 800-22 Section 2.6 Discrete Fourier Transform (Spectral) Test."""
    n = len(bits)
    if n < 16:
        return 1.0
    x = 2.0 * bits.astype(np.float64) - 1.0
    spec = np.abs(np.fft.fft(x))[: n // 2]
    threshold = math.sqrt(math.log(1.0 / 0.05) * n)
    n0 = 0.95 * (n / 2.0)
    n1 = float(np.sum(spec < threshold))
    denom = math.sqrt(n * 0.95 * 0.05 / 4.0)
    d_stat = (n1 - n0) / max(denom, 1e-15)
    return float(erfc(abs(d_stat) / math.sqrt(2.0)))


def _nist_approximate_entropy(bits: np.ndarray, m: int = 2) -> float:
    """NIST SP 800-22 Section 2.12 Approximate Entropy Test (order m=2)."""
    n = len(bits)
    if n < 32:
        return 1.0

    def _phi(block_len: int) -> float:
        padded = np.concatenate([bits, bits[: block_len - 1]])
        codes = np.zeros(n, dtype=np.int64)
        for j in range(block_len):
            codes = (codes << 1) | padded[j : j + n]
        counts = np.bincount(codes, minlength=1 << block_len)
        probs = counts[counts > 0] / float(n)
        return float(np.sum(probs * np.log(probs)))

    ap_en = _phi(m) - _phi(m + 1)
    chi2_stat = 2.0 * n * (math.log(2.0) - ap_en)
    return float(gammaincc(float(1 << (m - 1)), max(0.0, chi2_stat) / 2.0))


def _cusum_pvalue(signed_seq: np.ndarray) -> float:
    """Compute NIST SP 800-22 Section 2.13.4 Cumulative Sums p-value for a +-1 sequence."""
    n = len(signed_seq)
    if n < 16:
        return 1.0
    z = float(np.max(np.abs(np.cumsum(signed_seq))))
    if z <= 0.0:
        return 1.0
    sqrt_n = math.sqrt(n)

    def _phi_std(u: float) -> float:
        return 0.5 * float(erfc(-u / math.sqrt(2.0)))

    k_lo1 = int(math.floor((-n / z + 1.0) / 4.0))
    k_hi1 = int(math.floor((n / z - 1.0) / 4.0))
    sum1 = 0.0
    for k in range(k_lo1, k_hi1 + 1):
        sum1 += _phi_std((4 * k + 1) * z / sqrt_n) - _phi_std((4 * k - 1) * z / sqrt_n)

    k_lo2 = int(math.floor((-n / z - 3.0) / 4.0))
    k_hi2 = int(math.floor((n / z - 1.0) / 4.0))
    sum2 = 0.0
    for k in range(k_lo2, k_hi2 + 1):
        sum2 += _phi_std((4 * k + 3) * z / sqrt_n) - _phi_std((4 * k + 1) * z / sqrt_n)

    p_val = 1.0 - sum1 + sum2
    return float(max(0.0, min(1.0, p_val)))


def _nist_cumulative_sums(bits: np.ndarray) -> tuple[float, float, float]:
    """NIST SP 800-22 Section 2.13 Cumulative Sums (Forward & Backward).

    Returns ``(min(p_forward, p_backward), p_forward, p_backward)``.
    """
    n = len(bits)
    if n < 16:
        return 1.0, 1.0, 1.0
    x = 2.0 * bits.astype(np.float64) - 1.0
    p_fwd = _cusum_pvalue(x)
    p_bwd = _cusum_pvalue(x[::-1])
    return min(p_fwd, p_bwd), p_fwd, p_bwd


def run_nist_battery(digits: tuple[int, ...], base: int = 2, alpha: float = 0.01) -> dict[str, Any]:
    """Run deterministic 6-test NIST SP 800-22 statistical randomness battery."""
    bits = _digits_to_bits(digits, base)
    cusum_min, cusum_fwd, cusum_bwd = _nist_cumulative_sums(bits)
    pvals = {
        "monobit": _nist_monobit(bits),
        "block_frequency": _nist_block_frequency(bits),
        "runs": _nist_runs(bits),
        "dft_spectral": _nist_dft_spectral(bits),
        "approximate_entropy": _nist_approximate_entropy(bits),
        "cumulative_sums": cusum_min,
    }
    passed = {k: (v >= alpha) for k, v in pvals.items()}
    pass_fraction = sum(1 for ok in passed.values() if ok) / float(len(passed))
    return {
        "alpha": alpha,
        "p_values": pvals,
        "cumulative_sums_forward": cusum_fwd,
        "cumulative_sums_backward": cusum_bwd,
        "passed": passed,
        "pass_fraction": float(pass_fraction),
        "min_p_value": float(min(pvals.values())),
        "bit_length_tested": int(len(bits)),
    }


def analyze_incompressibility(bundle: ArtifactBundle) -> RegimeResult:
    """Evaluate Regime 8 (Incompressibility / Oracle Horizon) on an ArtifactBundle.

    All emitted metrics are strictly tagged RigorTier.EMPIRICAL_PROXY.
    """
    if bundle.bit_stream is None or len(bundle.bit_stream.digits()) < 16:
        return RegimeResult(
            regime="incompressibility",
            canonical_symbol="Omega",
            score=None,
            applicable=False,
            rigor_tier=RigorTier.EMPIRICAL_PROXY,
            notes=[
                "Requires a BitStreamAdapter with at least 16 base-b digits.",
                "Guardrail: Chaitin's Omega and Kolmogorov complexity K(x) are uncomputable; metrics are EMPIRICAL_PROXY only.",
            ],
        )

    digits = bundle.bit_stream.digits()
    base = bundle.bit_stream.base

    comp = multi_compressor_bounds(digits, base)
    nist = run_nist_battery(digits, base=base)

    clamped_min = float(comp["clamped_min_ratio"])
    nist_pass = float(nist["pass_fraction"])
    score = clamped_min * (0.70 + 0.30 * nist_pass)

    notes: list[str] = [
        "UNCOMPUTABILITY GUARDRAIL: Chaitin's Omega and exact Kolmogorov complexity K(x) are uncomputable. "
        "All metrics on this axis are strictly EMPIRICAL_PROXY (verified prefix-free upper bounds on K(x) + statistical randomness tests).",
        "Computable mathematical constants (e.g., sqrt(2), pi, e) have O(log N) Kolmogorov complexity yet yield high empirical proxy ratios against general-purpose non-algebraic compressors.",
    ]

    metrics: dict[str, MetricValue] = {
        "min_description_ratio": MetricValue(
            name="min_description_ratio",
            value=comp["min_ratio"],
            rigor_tier=RigorTier.EMPIRICAL_PROXY,
            description="Minimum lossless round-trip-verified description ratio across {zlib, bz2, lzma, repair, delta_mdl} (upper bound on K(x)/(N log2 b)).",
        ),
        "clamped_min_description_ratio": MetricValue(
            name="clamped_min_description_ratio",
            value=clamped_min,
            rigor_tier=RigorTier.EMPIRICAL_PROXY,
            description="min(1.0, min_description_ratio); empirical incompressibility floor proxy.",
        ),
        "zlib_ratio": MetricValue(
            name="zlib_ratio",
            value=comp["zlib_ratio"],
            rigor_tier=RigorTier.EMPIRICAL_PROXY,
            description="Lossless DEFLATE (zlib level 9) description ratio.",
        ),
        "bz2_ratio": MetricValue(
            name="bz2_ratio",
            value=comp["bz2_ratio"],
            rigor_tier=RigorTier.EMPIRICAL_PROXY,
            description="Lossless Burrows-Wheeler (bz2 level 9) description ratio.",
        ),
        "lzma_ratio": MetricValue(
            name="lzma_ratio",
            value=comp["lzma_ratio"],
            rigor_tier=RigorTier.EMPIRICAL_PROXY,
            description="Lossless LZMA range-coded description ratio.",
        ),
        "repair_grammar_ratio": MetricValue(
            name="repair_grammar_ratio",
            value=comp["repair_ratio"],
            rigor_tier=RigorTier.EMPIRICAL_PROXY,
            description="Lossless Re-Pair straight-line grammar MDL ratio.",
        ),
        "delta_mdl_ratio": MetricValue(
            name="delta_mdl_ratio",
            value=comp["delta_mdl_ratio"],
            rigor_tier=RigorTier.EMPIRICAL_PROXY,
            description="Lossless piecewise fixed-width modular delta MDL ratio.",
        ),
        "nist_pass_fraction": MetricValue(
            name="nist_pass_fraction",
            value=nist_pass,
            rigor_tier=RigorTier.EMPIRICAL_PROXY,
            description="Fraction of 6 NIST SP 800-22 statistical tests passing at alpha=0.01 (including Forward & Backward Cumulative Sums).",
        ),
        "nist_min_p_value": MetricValue(
            name="nist_min_p_value",
            value=nist["min_p_value"],
            rigor_tier=RigorTier.EMPIRICAL_PROXY,
            description="Minimum p-value across the 6-test NIST SP 800-22 statistical battery.",
        ),
    }

    witnesses: dict[str, Any] = {
        "best_compressor": comp["best_compressor"],
        "compressor_ratios": {
            "zlib": comp["zlib_ratio"],
            "bz2": comp["bz2_ratio"],
            "lzma": comp["lzma_ratio"],
            "repair_grammar": comp["repair_ratio"],
            "delta_mdl": comp["delta_mdl_ratio"],
        },
        "nist_battery": nist,
    }

    return RegimeResult(
        regime="incompressibility",
        canonical_symbol="Omega",
        score=score,
        applicable=True,
        rigor_tier=RigorTier.EMPIRICAL_PROXY,
        metrics=metrics,
        witnesses=witnesses,
        notes=notes,
    )
