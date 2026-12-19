"""Regime 1: Unitary / Harmonic Transport ({e, i, pi}).

Evaluates Parseval energy conservation, Fourier spectral energy concentration,
unitary/orthogonal operator defect ||U*U - I||_F, and trajectory norm drift.
All float64 linear algebra metrics are strictly tagged ``RigorTier.NUMERICAL_FLOAT64``
(or ``ASYMPTOTIC`` when subsampled) with zero hidden zero-snapping.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from transcendgram.adapters import ArtifactBundle, upcast_numeric_array
from transcendgram.schema import MetricValue, RegimeResult, RigorTier


def _rollout_operator_orbit(
    matrices: tuple[np.ndarray, ...],
    v0: np.ndarray,
    steps: int = 256,
) -> np.ndarray:
    """Apply a constant or sequential operator to v0 to construct a state trajectory."""
    v = upcast_numeric_array(v0).reshape(-1)
    mats = tuple(upcast_numeric_array(m) for m in matrices)
    is_complex = np.iscomplexobj(v) or any(np.iscomplexobj(m) for m in mats)
    dtype = np.complex128 if is_complex else np.float64
    v = v.astype(dtype, copy=False)
    n_steps = steps if len(mats) == 1 else len(mats) + 1
    out = np.empty((n_steps, v.shape[0]), dtype=dtype)
    out[0] = v
    for t in range(n_steps - 1):
        mat = mats[0] if len(mats) == 1 else mats[t]
        v = mat @ v
        out[t + 1] = v
    return out


def _spectral_diagnostics(signal: np.ndarray) -> dict[str, Any]:
    """Compute float64 Parseval residual and Fourier spectral energy concentration."""
    arr = upcast_numeric_array(signal)
    if arr.ndim == 1:
        arr = arr[:, None]
    n_samples, _ = arr.shape
    if n_samples < 2:
        return {
            "parseval_residual": 0.0,
            "spectral_entropy": 0.0,
            "spectral_concentration": 1.0,
            "peak_energy_fraction": 1.0,
            "top_k_energy_fraction": 1.0,
            "top_frequencies": [],
        }

    # Float64 Parseval check on raw upcast array
    time_energy = float(np.sum(np.abs(arr) ** 2))
    raw_fft = np.fft.fft(arr, axis=0)
    freq_energy = float(np.sum(np.abs(raw_fft) ** 2) / n_samples)
    parseval_residual = abs(time_energy - freq_energy) / max(time_energy, 1e-30)

    # For real non-complex signals, remove DC offset before measuring harmonic concentration
    if np.iscomplexobj(arr):
        centered = arr
    else:
        mean_val = np.mean(arr, axis=0, keepdims=True)
        diff = arr - mean_val
        if float(np.sum(np.abs(diff) ** 2)) > 1e-24:
            centered = diff
        else:
            centered = arr

    spec = np.fft.fft(centered, axis=0)
    power = np.sum(np.abs(spec) ** 2, axis=1)
    total_power = float(np.sum(power))
    if total_power <= 1e-30:
        return {
            "parseval_residual": parseval_residual,
            "spectral_entropy": 0.0,
            "spectral_concentration": 1.0,
            "peak_energy_fraction": 1.0,
            "top_k_energy_fraction": 1.0,
            "top_frequencies": [],
        }

    probs = power / total_power
    nonzero = probs[probs > 0.0]
    h_spec = float(-np.sum(nonzero * np.log2(nonzero)) / math.log2(n_samples))
    h_spec = max(0.0, min(1.0, h_spec))
    c_spec = 1.0 - h_spec

    sorted_idx = np.argsort(probs)[::-1]
    peak_fraction = float(probs[sorted_idx[0]])
    top_k = max(1, min(n_samples, math.ceil(0.02 * n_samples)))
    top_k_fraction = float(np.sum(probs[sorted_idx[:top_k]]))

    hann = np.hanning(n_samples)[:, None]
    w_spec = np.fft.fft(centered * hann, axis=0)
    w_power = np.sum(np.abs(w_spec) ** 2, axis=1)
    w_total = float(np.sum(w_power))
    if w_total > 1e-30:
        w_probs = w_power / w_total
        w_top_k = float(np.sum(np.sort(w_probs)[::-1][:top_k]))
    else:
        w_top_k = top_k_fraction

    freqs = np.fft.fftfreq(n_samples)
    top_freqs = [
        {"bin": int(idx), "freq_cycles_per_step": float(freqs[idx]), "power_share": float(probs[idx])}
        for idx in sorted_idx[:5]
    ]

    return {
        "parseval_residual": float(parseval_residual),
        "spectral_entropy": float(h_spec),
        "spectral_concentration": float(c_spec),
        "peak_energy_fraction": float(peak_fraction),
        "top_k_energy_fraction": float(max(top_k_fraction, w_top_k)),
        "top_frequencies": top_freqs,
    }


def analyze_unitary(
    bundle: ArtifactBundle,
    *,
    max_exact_steps: int = 2048,
) -> RegimeResult:
    """Evaluate Regime 1 (Unitary / Harmonic Transport) on an ArtifactBundle."""
    metrics: dict[str, MetricValue] = {}
    witnesses: dict[str, Any] = {}
    notes: list[str] = []

    op_score: float | None = None
    norm_score: float | None = None
    spec_score: float | None = None
    subsampled = False

    # 1. Unitary / orthogonal operator defect ||U*U - I||_F
    matrices: tuple[np.ndarray, ...] | None = None
    if bundle.operator is not None:
        matrices = tuple(upcast_numeric_array(m) for m in bundle.operator.matrices())
    elif bundle.trajectory is not None and bundle.trajectory.jacobians() is not None:
        raw_jacs = bundle.trajectory.jacobians()
        if raw_jacs is not None and len(raw_jacs) > 0:
            jacs = upcast_numeric_array(raw_jacs)
            if len(jacs) > max_exact_steps:
                stride = math.ceil(len(jacs) / max_exact_steps)
                matrices = tuple(jacs[::stride])
                subsampled = True
                witnesses["subsampled"] = True
                witnesses["sample_stride"] = int(stride)
                witnesses["evaluated_step_count"] = len(matrices)
                witnesses["total_step_count"] = int(len(jacs))
                notes.append(
                    f"Jacobian sequence length {len(jacs)} exceeded max_exact_steps={max_exact_steps}; "
                    f"subsampled with stride {stride} (operator metrics downgraded to ASYMPTOTIC)."
                )
            else:
                matrices = tuple(jacs)
                witnesses["subsampled"] = False

    if matrices is not None:
        defects: list[float] = []
        norm_defects: list[float] = []
        sv_devs: list[float] = []
        last_svs: list[float] = []
        for mat in matrices:
            d = mat.shape[0]
            gram = mat.conj().T @ mat
            diff = gram - np.eye(d, dtype=gram.dtype)
            frob = float(np.linalg.norm(diff, ord="fro"))
            defects.append(frob)
            norm_defects.append(frob / math.sqrt(d))
            svs = np.linalg.svd(mat, compute_uv=False)
            sv_devs.append(float(np.max(np.abs(svs - 1.0))))
            last_svs = [float(s) for s in svs]

        # Preserve raw float64 values without hidden zero-snapping
        max_defect = float(max(defects))
        mean_norm_defect = float(np.mean(norm_defects))
        max_sv_dev = float(max(sv_devs))
        op_tier = RigorTier.ASYMPTOTIC if subsampled else RigorTier.NUMERICAL_FLOAT64

        metrics["unitary_defect_frobenius_max"] = MetricValue(
            name="unitary_defect_frobenius_max",
            value=max_defect,
            rigor_tier=op_tier,
            unit="Frobenius",
            description="Maximum ||U_t* U_t - I||_F across supplied operators/Jacobians (raw float64).",
        )
        metrics["unitary_defect_normalized_mean"] = MetricValue(
            name="unitary_defect_normalized_mean",
            value=mean_norm_defect,
            rigor_tier=op_tier,
            unit="Frobenius/sqrt(d)",
            description="Mean normalized unitary defect ||U_t* U_t - I||_F / sqrt(d) (raw float64).",
        )
        metrics["singular_value_unit_deviation_max"] = MetricValue(
            name="singular_value_unit_deviation_max",
            value=max_sv_dev,
            rigor_tier=op_tier,
            description="Maximum deviation max_i |sigma_i(U_t) - 1| from the unit circle (raw float64).",
        )
        witnesses["operator_singular_values_sample"] = last_svs
        op_score = math.exp(-4.0 * mean_norm_defect)

    # 2. Trajectory norm-preservation drift
    traj_states: np.ndarray | None = None
    if bundle.trajectory is not None:
        traj_states = upcast_numeric_array(bundle.trajectory.states())
        if traj_states.ndim == 1:
            traj_states = traj_states[:, None]
    elif bundle.operator is not None and bundle.operator.initial_state() is not None:
        traj_states = _rollout_operator_orbit(
            bundle.operator.matrices(), bundle.operator.initial_state()  # type: ignore[arg-type]
        )

    if traj_states is not None and len(traj_states) >= 2:
        norms = np.linalg.norm(traj_states, axis=1)
        n0 = float(norms[0])
        if n0 > 1e-30:
            rel_drifts = np.abs(norms / n0 - 1.0)
            max_rel_drift = float(np.max(rel_drifts))
            max_drift_step = int(np.argmax(rel_drifts))
        else:
            max_rel_drift = float(np.max(np.abs(norms - n0)))
            max_drift_step = int(np.argmax(np.abs(norms - n0)))

        denom = np.maximum(norms[:-1], 1e-30)
        step_rel = np.abs(norms[1:] - norms[:-1]) / denom
        valid_mask = norms[:-1] > 1e-15
        rms_step_drift = (
            float(np.sqrt(np.mean(step_rel[valid_mask] ** 2))) if np.any(valid_mask) else 0.0
        )

        metrics["max_relative_norm_drift"] = MetricValue(
            name="max_relative_norm_drift",
            value=max_rel_drift,
            rigor_tier=RigorTier.NUMERICAL_FLOAT64,
            description="Maximum relative Euclidean norm deviation max_t | ||x_t|| / ||x_0|| - 1 | (raw float64).",
        )
        metrics["rms_step_norm_drift"] = MetricValue(
            name="rms_step_norm_drift",
            value=rms_step_drift,
            rigor_tier=RigorTier.NUMERICAL_FLOAT64,
            description="RMS per-step relative norm change (raw float64).",
        )
        witnesses["max_norm_drift_step"] = max_drift_step
        norm_score = math.exp(-4.0 * rms_step_drift) * math.exp(-2.0 * min(max_rel_drift, 10.0))

    # 3. Parseval identity & Fourier spectral concentration
    signal: np.ndarray | None = None
    signal_source = "none"
    if bundle.real_sequence is not None and len(bundle.real_sequence.values()) >= 2:
        signal = upcast_numeric_array(bundle.real_sequence.values())
        signal_source = "real_sequence"
    elif traj_states is not None and len(traj_states) >= 2:
        signal = traj_states
        signal_source = "trajectory"
    elif bundle.bit_stream is not None and len(bundle.bit_stream.digits()) >= 2:
        digits = np.asarray(bundle.bit_stream.digits(), dtype=np.float64)
        base = bundle.bit_stream.base
        if base == 2:
            signal = 1.0 - 2.0 * digits
        else:
            signal = np.exp(2j * math.pi * digits / float(base))
        signal_source = "bit_stream_phase_embedding"
        notes.append(
            "No matrix operator supplied; spectral concentration computed on bipolar/unit-circle digit embedding."
        )

    if signal is not None:
        spec = _spectral_diagnostics(signal)
        metrics["parseval_residual"] = MetricValue(
            name="parseval_residual",
            value=spec["parseval_residual"],
            rigor_tier=RigorTier.NUMERICAL_FLOAT64,
            description="Relative Parseval identity residual |E_time - E_freq| / E_time (float64 FFT).",
        )
        metrics["spectral_entropy"] = MetricValue(
            name="spectral_entropy",
            value=spec["spectral_entropy"],
            rigor_tier=RigorTier.ASYMPTOTIC,
            description="Normalized Shannon entropy of the DFT power spectrum in [0, 1].",
        )
        metrics["spectral_concentration"] = MetricValue(
            name="spectral_concentration",
            value=spec["spectral_concentration"],
            rigor_tier=RigorTier.ASYMPTOTIC,
            description="1 - H_spec; 1.0 indicates concentrated harmonic energy, 0.0 flat white spectrum.",
        )
        metrics["peak_energy_fraction"] = MetricValue(
            name="peak_energy_fraction",
            value=spec["peak_energy_fraction"],
            rigor_tier=RigorTier.ASYMPTOTIC,
            description="Fraction of total spectral power in the single dominant DFT frequency bin.",
        )
        metrics["top_k_energy_fraction"] = MetricValue(
            name="top_k_energy_fraction",
            value=spec["top_k_energy_fraction"],
            rigor_tier=RigorTier.ASYMPTOTIC,
            description="Fraction of spectral power in the top 2% frequency bins (robust to off-grid leakage).",
        )
        witnesses["signal_source"] = signal_source
        witnesses["dominant_frequencies"] = spec["top_frequencies"]
        if signal_source == "bit_stream_phase_embedding" or (
            signal_source == "real_sequence" and not np.iscomplexobj(signal) and op_score is None
        ):
            spec_score = spec["spectral_concentration"]
        else:
            spec_score = max(spec["spectral_concentration"], spec["top_k_energy_fraction"])

    components: list[tuple[float, float]] = []
    if op_score is not None:
        components.append((0.45, op_score))
    if norm_score is not None:
        components.append((0.35, norm_score))
    if spec_score is not None:
        components.append((0.20 if (op_score is not None or norm_score is not None) else 1.0, spec_score))

    if not components:
        return RegimeResult(
            regime="unitary",
            canonical_symbol="{e, i, pi}",
            score=None,
            applicable=False,
            rigor_tier=RigorTier.NUMERICAL_FLOAT64,
            notes=["No operator, trajectory, sequence, or stream available for unitary analysis."],
        )

    total_w = sum(w for w, _ in components)
    score = sum(w * v for w, v in components) / total_w
    summary_tier = (
        RigorTier.NUMERICAL_FLOAT64
        if (op_score is not None and norm_score is not None and not subsampled)
        else RigorTier.ASYMPTOTIC
    )

    return RegimeResult(
        regime="unitary",
        canonical_symbol="{e, i, pi}",
        score=score,
        applicable=True,
        rigor_tier=summary_tier,
        metrics=metrics,
        witnesses=witnesses,
        notes=notes,
    )
