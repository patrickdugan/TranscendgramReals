"""Regime 2: Irreversible Information / Landauer Erasure (ln(2)).

Evaluates base-2 Shannon and Renyi-2 block entropy rates, conditional entropy
drops across transitions, preimage bit erasure H(S_t | S_{t+1}), and Jacobian
phase-space volume contraction -sum_{sigma_i < 1} log2(sigma_i).
All float64 SVD metrics carry ``RigorTier.NUMERICAL_FLOAT64`` or ``ASYMPTOTIC``,
with explicit rank-deficiency tracking and no silent zero-snapping.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

import numpy as np

from transcendgram.adapters import ArtifactBundle, upcast_numeric_array
from transcendgram.schema import MetricValue, RegimeResult, RigorTier

ZERO_SV_THRESHOLD = 1e-15


def _block_entropies(digits: tuple[int, ...], base: int) -> dict[str, Any]:
    """Compute finite-sample Shannon, Miller-Madow, and Renyi-2 block entropy rates."""
    n = len(digits)
    if n < 2:
        return {}

    max_k = min(8, max(2, int(math.floor(math.log(max(n / 20.0, 2.0), base)))))
    max_k = min(max_k, n - 1)

    shannon_total: dict[int, float] = {}
    shannon_mm: dict[int, float] = {}
    renyi2_total: dict[int, float] = {}

    for k in range(1, max_k + 1):
        num_windows = n - k + 1
        counts = Counter(digits[i : i + k] for i in range(num_windows))
        probs = np.fromiter(counts.values(), dtype=np.float64) / float(num_windows)
        h_k = float(-np.sum(probs * np.log2(probs)))
        h_mm = h_k + (len(counts) - 1) / (2.0 * num_windows * math.log(2.0))
        r2_k = float(-math.log2(float(np.sum(probs * probs))))
        shannon_total[k] = h_k
        shannon_mm[k] = min(k * math.log2(base), h_mm)
        renyi2_total[k] = r2_k

    h1 = shannon_total[1]
    h_cond_step = shannon_total[2] - h1 if 2 in shannon_total else h1
    h_cond_max = shannon_total[max_k] - shannon_total[max_k - 1]
    h_cond_drop_1 = max(0.0, h1 - h_cond_step)
    h_cond_drop_multi = max(0.0, h1 - h_cond_max)

    return {
        "max_order_k": max_k,
        "shannon_H1_bits": h1,
        "shannon_rate_bits_per_symbol": shannon_total[max_k] / max_k,
        "shannon_mm_rate_bits_per_symbol": shannon_mm[max_k] / max_k,
        "renyi2_rate_bits_per_symbol": renyi2_total[max_k] / max_k,
        "conditional_entropy_step_bits": max(0.0, h_cond_step),
        "conditional_entropy_order_k_bits": max(0.0, h_cond_max),
        "conditional_entropy_drop_step_bits": h_cond_drop_1,
        "conditional_entropy_drop_multi_bits": h_cond_drop_multi,
        "block_entropy_profile": {str(k): v / k for k, v in shannon_total.items()},
    }


def _trajectory_preimage_erasure(states: np.ndarray, n_bins: int = 16) -> float:
    """Estimate discrete transition preimage erasure H(S_t | S_{t+1}) in bits/step."""
    arr = upcast_numeric_array(states)
    if np.iscomplexobj(arr):
        arr = np.concatenate([arr.real, arr.imag], axis=1)
    if arr.ndim == 1:
        arr = arr[:, None]
    t_len, dim = arr.shape
    if t_len < 4:
        return 0.0

    use_dim = min(dim, 4)
    sub = arr[:, :use_dim]
    lo = np.min(sub, axis=0)
    hi = np.max(sub, axis=0)
    span = np.where((hi - lo) > 1e-12, hi - lo, 1.0)
    binned = np.floor((sub - lo) / span * (n_bins - 1)).astype(np.int64)
    binned = np.clip(binned, 0, n_bins - 1)

    syms = [tuple(int(v) for v in row) for row in binned]
    next_counts = Counter(syms[1:])
    pair_counts = Counter(zip(syms[:-1], syms[1:]))
    n_trans = float(len(syms) - 1)

    p_next = np.fromiter(next_counts.values(), dtype=np.float64) / n_trans
    p_pair = np.fromiter(pair_counts.values(), dtype=np.float64) / n_trans
    h_next = float(-np.sum(p_next * np.log2(p_next)))
    h_pair = float(-np.sum(p_pair * np.log2(p_pair)))
    return max(0.0, h_pair - h_next)


def analyze_landauer(bundle: ArtifactBundle) -> RegimeResult:
    """Evaluate Regime 2 (Irreversible Information / Landauer Erasure) on an ArtifactBundle."""
    metrics: dict[str, MetricValue] = {}
    witnesses: dict[str, Any] = {}
    notes: list[str] = []

    contraction_bits: float | None = None
    preimage_bits: float | None = None
    stream_drop_norm: float | None = None

    # 1. Float64 Jacobian / operator singular-value phase-space volume contraction
    jac_list: list[np.ndarray] | None = None
    jac_tier = RigorTier.NUMERICAL_FLOAT64
    if bundle.trajectory is not None and bundle.trajectory.jacobians() is not None:
        raw_jacs = bundle.trajectory.jacobians()
        if raw_jacs is not None and len(raw_jacs) > 0:
            jacs = upcast_numeric_array(raw_jacs)
            jac_list = [jacs[i] for i in range(len(jacs))]
            jac_tier = RigorTier.ASYMPTOTIC if len(jacs) > 1 else RigorTier.NUMERICAL_FLOAT64
    elif bundle.operator is not None:
        jac_list = [upcast_numeric_array(m) for m in bundle.operator.matrices()]
        jac_tier = RigorTier.NUMERICAL_FLOAT64

    if jac_list is not None:
        eps = 1e-300
        step_log_vols: list[float] = []
        step_neg_contractions: list[float] = []
        zero_sv_count = 0

        for mat in jac_list:
            svs = np.linalg.svd(mat, compute_uv=False)
            zero_sv_count += int(np.sum(svs <= ZERO_SV_THRESHOLD))
            log2_sv = np.log2(np.maximum(svs, eps))
            # Preserve raw float64 values without hidden zero-snapping
            step_log_vols.append(float(np.sum(log2_sv)))
            neg = -log2_sv[log2_sv < 0.0]
            step_neg_contractions.append(float(np.sum(neg)) if len(neg) > 0 else 0.0)

        rank_deficient = zero_sv_count > 0
        if rank_deficient:
            notes.append(
                f"Detected {zero_sv_count} singular value(s) <= {ZERO_SV_THRESHOLD:.0e} "
                "(rank-deficient operator/Jacobian; log2 clamped at 1e-300 floor)."
            )

        mean_log_vol = float(np.mean(step_log_vols))
        mean_neg_contraction = float(np.mean(step_neg_contractions))
        net_contraction = max(0.0, -mean_log_vol)
        landauer_nats = mean_neg_contraction * math.log(2.0)

        metrics["phase_space_log2_volume_change"] = MetricValue(
            name="phase_space_log2_volume_change",
            value=mean_log_vol,
            rigor_tier=jac_tier,
            unit="bits/step",
            description="Mean sum_i log2(sigma_i(J_t)) in float64 SVD; negative values indicate phase-space volume contraction.",
        )
        metrics["negative_singular_contraction_bits"] = MetricValue(
            name="negative_singular_contraction_bits",
            value=mean_neg_contraction,
            rigor_tier=jac_tier,
            unit="bits/step",
            description="Mean bit contraction along contractive singular directions -sum_{sigma_i < 1} log2(sigma_i) (raw float64).",
        )
        metrics["net_volume_contraction_bits"] = MetricValue(
            name="net_volume_contraction_bits",
            value=net_contraction,
            rigor_tier=jac_tier,
            unit="bits/step",
            description="Net phase-space volume bit erasure max(0, -mean log2 |det(J_t)|) (raw float64).",
        )
        metrics["landauer_erasure_nats_per_step"] = MetricValue(
            name="landauer_erasure_nats_per_step",
            value=landauer_nats,
            rigor_tier=jac_tier,
            unit="nats/step (k_B T units)",
            description="Lower bound factor ln(2) * contraction_bits per step (Landauer 1961).",
        )
        witnesses["rank_deficient"] = rank_deficient
        witnesses["zero_singular_value_count"] = zero_sv_count
        witnesses["max_step_contraction_bits"] = float(max(step_neg_contractions))
        witnesses["min_step_log2_volume"] = float(min(step_log_vols))
        contraction_bits = mean_neg_contraction

    # 2. Trajectory preimage erasure & empirical norm contraction
    if bundle.trajectory is not None and len(bundle.trajectory.states()) >= 4:
        states = upcast_numeric_array(bundle.trajectory.states())
        if states.ndim == 1:
            states = states[:, None]
        preimage_bits = _trajectory_preimage_erasure(states)
        metrics["trajectory_preimage_erasure_bits"] = MetricValue(
            name="trajectory_preimage_erasure_bits",
            value=preimage_bits,
            rigor_tier=RigorTier.ASYMPTOTIC,
            unit="bits/step",
            description="Empirical preimage conditional entropy H(S_t | S_{t+1}) on binned trajectory states.",
        )
        if contraction_bits is None:
            norms = np.linalg.norm(states, axis=1)
            valid = (norms[:-1] > 1e-15) & (norms[1:] > 1e-15)
            if np.any(valid):
                log_ratio = np.log2(norms[1:][valid] / norms[:-1][valid])
                emp_c = max(0.0, float(-np.mean(log_ratio)))
                metrics["empirical_norm_contraction_bits"] = MetricValue(
                    name="empirical_norm_contraction_bits",
                    value=emp_c,
                    rigor_tier=RigorTier.ASYMPTOTIC,
                    unit="bits/step",
                    description="Empirical state norm contraction rate max(0, -mean log2(||x_{t+1}|| / ||x_t||)).",
                )
                contraction_bits = emp_c

    # 3. Discrete stream Shannon & Renyi-2 entropy rates and conditional entropy drop
    if bundle.bit_stream is not None and len(bundle.bit_stream.digits()) >= 4:
        digits = bundle.bit_stream.digits()
        base = bundle.bit_stream.base
        ent = _block_entropies(digits, base)
        if ent:
            log2_b = math.log2(base)
            metrics["shannon_entropy_rate_h2"] = MetricValue(
                name="shannon_entropy_rate_h2",
                value=ent["shannon_rate_bits_per_symbol"],
                rigor_tier=RigorTier.ASYMPTOTIC,
                unit="bits/symbol",
                description=f"Order-{ent['max_order_k']} plug-in Shannon block entropy rate H_k / k.",
            )
            metrics["shannon_entropy_rate_mm"] = MetricValue(
                name="shannon_entropy_rate_mm",
                value=ent["shannon_mm_rate_bits_per_symbol"],
                rigor_tier=RigorTier.ASYMPTOTIC,
                unit="bits/symbol",
                description="Miller-Madow finite-sample bias-corrected Shannon entropy rate.",
            )
            metrics["renyi2_entropy_rate"] = MetricValue(
                name="renyi2_entropy_rate",
                value=ent["renyi2_rate_bits_per_symbol"],
                rigor_tier=RigorTier.ASYMPTOTIC,
                unit="bits/symbol",
                description=f"Order-{ent['max_order_k']} Renyi collision entropy rate H_{{2,k}} / k.",
            )
            metrics["conditional_entropy_drop_step"] = MetricValue(
                name="conditional_entropy_drop_step",
                value=ent["conditional_entropy_drop_step_bits"],
                rigor_tier=RigorTier.ASYMPTOTIC,
                unit="bits/symbol",
                description="Single-step mutual information / conditional entropy drop H_1 - H(X_t | X_{t-1}).",
            )
            metrics["conditional_entropy_drop_multi"] = MetricValue(
                name="conditional_entropy_drop_multi",
                value=ent["conditional_entropy_drop_multi_bits"],
                rigor_tier=RigorTier.ASYMPTOTIC,
                unit="bits/symbol",
                description=f"Multi-step conditional entropy drop H_1 - (H_{ent['max_order_k']} - H_{ent['max_order_k']-1}).",
            )
            witnesses["block_entropy_rate_by_order"] = ent["block_entropy_profile"]
            stream_drop_norm = min(1.0, ent["conditional_entropy_drop_multi_bits"] / max(log2_b, 1e-12))

    # Axis score selection
    if contraction_bits is not None:
        score = 1.0 - math.exp(-contraction_bits)
        summary_tier = jac_tier
    elif preimage_bits is not None:
        score = 1.0 - math.exp(-preimage_bits)
        summary_tier = RigorTier.ASYMPTOTIC
    elif stream_drop_norm is not None:
        notes.append(
            "Static symbol stream with no Jacobian/operator supplied; axis score reflects normalized conditional-entropy drop."
        )
        score = stream_drop_norm
        summary_tier = RigorTier.ASYMPTOTIC
    else:
        return RegimeResult(
            regime="landauer",
            canonical_symbol="ln(2)",
            score=None,
            applicable=False,
            rigor_tier=RigorTier.ASYMPTOTIC,
            notes=["No operator, Jacobian, trajectory, or symbol stream supplied for Landauer analysis."],
        )

    return RegimeResult(
        regime="landauer",
        canonical_symbol="ln(2)",
        score=score,
        applicable=True,
        rigor_tier=summary_tier,
        metrics=metrics,
        witnesses=witnesses,
        notes=notes,
    )
