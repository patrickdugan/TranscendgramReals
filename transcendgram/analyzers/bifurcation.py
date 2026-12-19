"""Regime 7: Bifurcation & Chaos (delta — Feigenbaum).

Evaluates finite-time Lyapunov exponents (FTLE) via Benettin QR orthonormalization,
per-step and cycle Jacobian spectral radii, negative real eigenvalue proximity to
-1 (period-doubling onset), and parameterized period-doubling cascade detection
with Feigenbaum scaling ratio estimation.

All float64 linear algebra metrics are tagged ``NUMERICAL_FLOAT64`` (or ``ASYMPTOTIC``
when subsampled/asymptotic) with zero silent Jacobian skipping or hidden zero-snapping.

Guardrail: Feigenbaum's constant (delta ~ 4.6692016) is NOT proven irrational
or transcendental; it is used strictly as a universal dynamical scaling constant.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from transcendgram.adapters import (
    ArtifactBundle,
    ParameterSweepSpec,
    upcast_numeric_array,
)
from transcendgram.schema import MetricValue, RegimeResult, RigorTier

FEIGENBAUM_DELTA_REF = 4.669201609102990671853203820466


def compute_ftle_spectrum(jacobians: np.ndarray) -> dict[str, Any]:
    """Compute full finite-time Lyapunov exponent spectrum via Benettin QR (raw float64)."""
    jacs = upcast_numeric_array(jacobians)
    t_len, d, _ = jacs.shape
    eps = 1e-300

    if d == 1:
        mags = np.abs(jacs[:, 0, 0])
        logs = np.log(np.maximum(mags, eps))
        ftle = np.array([float(np.mean(logs))], dtype=np.float64)
        local_std = float(np.std(logs))
    else:
        q_mat = np.eye(d, dtype=jacs.dtype)
        log_sums = np.zeros(d, dtype=np.float64)
        local_top: list[float] = []
        for t in range(t_len):
            q_new, r_mat = np.linalg.qr(jacs[t] @ q_mat)
            diag_r = np.abs(np.diag(r_mat))
            signs = np.where(np.diag(r_mat) == 0, 1.0, np.diag(r_mat) / np.maximum(diag_r, eps))
            q_mat = q_new * signs[None, :]
            step_logs = np.log(np.maximum(diag_r, eps))
            log_sums += step_logs
            local_top.append(float(np.max(step_logs)))
        ftle = np.sort(log_sums / float(t_len))[::-1]
        local_std = float(np.std(local_top))

    ftle_list = [float(v) for v in ftle]
    return {
        "ftle_spectrum_nats": ftle_list,
        "ftle_max_nats": ftle_list[0],
        "ftle_max_bits": ftle_list[0] / math.log(2.0),
        "local_log_expansion_std": local_std,
    }


def _detect_orbit_period(states: np.ndarray, max_period: int = 64, tol: float = 1e-6) -> int | None:
    """Detect smallest float64 periodic closure period p <= max_period on tail of trajectory."""
    arr = upcast_numeric_array(states)
    if arr.ndim == 1:
        arr = arr[:, None]
    n = len(arr)
    if n < 4:
        return None
    tail = arr[-min(n, max(2 * max_period + 8, 64)) :]
    t_len = len(tail)
    for p in range(1, min(max_period, t_len // 2) + 1):
        diffs = np.linalg.norm(tail[p:] - tail[:-p], axis=1)
        if float(np.max(diffs)) < tol:
            return p
    return None


def _cycle_monodromy_diagnostics(
    jacobians: np.ndarray,
    period: int | None,
    *,
    max_exact_steps: int = 2048,
) -> dict[str, Any]:
    """Inspect per-step spectral radii and (when periodic) cycle monodromy proximity to -1."""
    jacs = upcast_numeric_array(jacobians)
    t_len, d, _ = jacs.shape
    step_radii: list[float] = []
    step_dist_m1: list[float] = []

    subsampled = t_len > max_exact_steps
    sample_stride = math.ceil(t_len / max_exact_steps) if subsampled else 1
    for idx in range(0, t_len, sample_stride):
        eigs = np.linalg.eigvals(jacs[idx])
        step_radii.append(float(np.max(np.abs(eigs))))
        step_dist_m1.append(float(np.min(np.abs(eigs + 1.0))))

    cycle_eigs: list[complex] | None = None
    cycle_dist_m1: float | None = None
    cycle_radius: float | None = None
    if period is not None and period <= t_len:
        m_mat = np.eye(d, dtype=jacs.dtype)
        start = t_len - period
        for k in range(period):
            m_mat = jacs[start + k] @ m_mat
        eigs = np.linalg.eigvals(m_mat)
        cycle_eigs = [complex(e) for e in eigs]
        cycle_dist_m1 = float(np.min(np.abs(eigs + 1.0)))
        cycle_radius = float(np.max(np.abs(eigs)))

    return {
        "mean_step_spectral_radius": float(np.mean(step_radii)),
        "max_step_spectral_radius": float(np.max(step_radii)),
        "min_step_dist_to_minus_one": float(np.min(step_dist_m1)),
        "detected_period": period,
        "cycle_spectral_radius": cycle_radius,
        "cycle_dist_to_minus_one": cycle_dist_m1,
        "cycle_eigenvalues": cycle_eigs,
        "subsampled": subsampled,
        "sample_stride": int(sample_stride),
        "evaluated_step_count": len(step_radii),
        "total_step_count": int(t_len),
    }


def _eval_sweep_point(
    spec: ParameterSweepSpec,
    mu: float,
    burn_in: int | None = None,
    measure_steps: int | None = None,
) -> tuple[int | None, float, float | None, np.ndarray]:
    """Simulate a single parameter value mu, returning (period, ftle, cycle_mult_1d, orbit_tail)."""
    x = np.asarray(spec.x0, dtype=np.float64).copy()
    n_burn = spec.burn_in if burn_in is None else burn_in
    n_meas = spec.measure_steps if measure_steps is None else measure_steps
    for _ in range(n_burn):
        x = np.asarray(spec.map_fn(x, mu), dtype=np.float64)
        if not np.all(np.isfinite(x)):
            return None, float("nan"), None, x[None, :]
    d = x.shape[0]
    states = np.empty((n_meas, d), dtype=np.float64)
    jacs = np.empty((n_meas, d, d), dtype=np.float64)
    for t in range(n_meas):
        states[t] = x
        jacs[t] = np.asarray(spec.jacobian_fn(x, mu), dtype=np.float64)
        x = np.asarray(spec.map_fn(x, mu), dtype=np.float64)

    ftle_info = compute_ftle_spectrum(jacs)
    period = _detect_orbit_period(states, max_period=spec.max_period, tol=1e-6)
    cycle_mult: float | None = None
    if period is not None and period <= n_meas:
        m_mat = np.eye(d, dtype=np.float64)
        start = n_meas - period
        for k in range(period):
            m_mat = jacs[start + k] @ m_mat
        eigs = np.linalg.eigvals(m_mat)
        idx = int(np.argmin(np.abs(eigs + 1.0)))
        cycle_mult = float(eigs[idx].real)
    return period, ftle_info["ftle_max_nats"], cycle_mult, states


def _compose_1d_and_deriv(
    spec: ParameterSweepSpec,
    x0_scalar: float,
    mu: float,
    period: int,
) -> tuple[float, float]:
    """Evaluate f_mu^p(x) and exact chain-rule derivative (f_mu^p)'(x) for a 1D map."""
    x = np.array([x0_scalar], dtype=np.float64)
    deriv = 1.0
    for _ in range(period):
        j = float(np.asarray(spec.jacobian_fn(x, mu), dtype=np.float64).reshape(-1)[0])
        deriv *= j
        x = np.asarray(spec.map_fn(x, mu), dtype=np.float64)
    return float(x[0]), deriv


def _find_1d_period_p_point(
    spec: ParameterSweepSpec,
    mu: float,
    period: int,
    x_guess: float,
) -> tuple[float, float] | None:
    """Newton solver for f_mu^p(x) = x near a flip bifurcation (derivative ~ -2 != 0)."""
    x = x_guess
    for _ in range(30):
        fx, dfx = _compose_1d_and_deriv(spec, x, mu, period)
        res = fx - x
        if abs(res) < 1e-13:
            return x, dfx
        denom = dfx - 1.0
        if abs(denom) < 1e-14:
            return None
        step = res / denom
        x -= step
        if not math.isfinite(x):
            return None
    fx, dfx = _compose_1d_and_deriv(spec, x, mu, period)
    if abs(fx - x) < 1e-9:
        return x, dfx
    return None


def _refine_period_doubling_1d(
    spec: ParameterSweepSpec,
    mu_lo: float,
    mu_hi: float,
    period: int,
    x_seed: float,
) -> dict[str, Any] | None:
    """Bisect exact period-doubling condition (f_mu^p)'(x*(mu)) = -1 in [mu_lo, mu_hi]."""
    sol_lo = _find_1d_period_p_point(spec, mu_lo, period, x_seed)
    if sol_lo is None:
        return None
    x_lo, m_lo = sol_lo
    x_cur = x_lo
    for alpha in np.linspace(0.2, 1.0, 5):
        mu_step = mu_lo + float(alpha) * (mu_hi - mu_lo)
        sol_s = _find_1d_period_p_point(spec, mu_step, period, x_cur)
        if sol_s is None:
            return None
        x_cur, _ = sol_s
    sol_hi = _find_1d_period_p_point(spec, mu_hi, period, x_cur)
    if sol_hi is None:
        return None
    x_hi, m_hi = sol_hi

    g_lo = m_lo + 1.0
    g_hi = m_hi + 1.0
    if g_lo * g_hi > 0.0:
        return None

    a, b = mu_lo, mu_hi
    xa, xb = x_lo, x_hi
    ga = g_lo
    for _ in range(52):
        mid = 0.5 * (a + b)
        sol_m = _find_1d_period_p_point(spec, mid, period, 0.5 * (xa + xb))
        if sol_m is None:
            sol_m = _find_1d_period_p_point(spec, mid, period, xa)
            if sol_m is None:
                break
        xm, mm = sol_m
        gm = mm + 1.0
        if abs(gm) < 1e-12 or abs(b - a) < 1e-12:
            return {
                "mu": float(mid),
                "from_period": period,
                "to_period": 2 * period,
                "cycle_multiplier_at_crossing": float(mm),
                "multiplier_before": float(m_lo),
                "multiplier_after": float(m_hi),
                "orbit_point": float(xm),
            }
        if ga * gm <= 0.0:
            b, xb = mid, xm
        else:
            a, xa, ga = mid, xm, gm

    mid = 0.5 * (a + b)
    sol_final = _find_1d_period_p_point(spec, mid, period, 0.5 * (xa + xb))
    mm_final = sol_final[1] if sol_final is not None else -1.0
    xm_final = sol_final[0] if sol_final is not None else 0.5 * (xa + xb)
    return {
        "mu": float(mid),
        "from_period": period,
        "to_period": 2 * period,
        "cycle_multiplier_at_crossing": float(mm_final),
        "multiplier_before": float(m_lo),
        "multiplier_after": float(m_hi),
        "orbit_point": float(xm_final),
    }


def analyze_parameter_sweep(spec: ParameterSweepSpec) -> dict[str, Any]:
    """Detect period-doubling cascade crossings of eigenvalue -1 and estimate Feigenbaum delta."""
    mu_grid = sorted(float(m) for m in spec.mu_values)
    d = int(np.asarray(spec.x0).shape[0])

    records: list[dict[str, Any]] = []
    for mu in mu_grid:
        period, ftle, cmult, states = _eval_sweep_point(spec, mu)
        records.append(
            {
                "mu": mu,
                "period": period,
                "ftle": ftle,
                "cycle_mult": cmult,
                "x_last": float(states[-1, 0]),
            }
        )

    crossings_by_from_p: dict[int, dict[str, Any]] = {}
    last_periodic: dict[str, Any] | None = None
    for cur in records:
        p1 = cur["period"]
        if p1 is None:
            continue
        if last_periodic is not None:
            p0 = last_periodic["period"]
            if p1 == 2 * p0 and p0 not in crossings_by_from_p and (cur["mu"] - last_periodic["mu"]) <= 0.25:
                if d == 1:
                    refined = _refine_period_doubling_1d(
                        spec, last_periodic["mu"], cur["mu"], p0, last_periodic["x_last"]
                    )
                else:
                    refined = None
                if refined is not None:
                    crossings_by_from_p[p0] = refined
                else:
                    crossings_by_from_p[p0] = {
                        "mu": 0.5 * (last_periodic["mu"] + cur["mu"]),
                        "from_period": p0,
                        "to_period": p1,
                        "cycle_multiplier_at_crossing": -1.0,
                        "multiplier_before": last_periodic["cycle_mult"],
                        "multiplier_after": cur["cycle_mult"],
                        "orbit_point": last_periodic["x_last"],
                    }
        last_periodic = cur

    def _extract_primary_chain(cmap: dict[int, dict[str, Any]]) -> list[int]:
        if not cmap:
            return []
        p2_keys = sorted(p for p in cmap if (p & (p - 1)) == 0)
        if not p2_keys:
            return sorted(cmap.keys())
        chain = [p2_keys[0]]
        while chain[-1] * 2 in cmap:
            chain.append(chain[-1] * 2)
        return chain

    if d == 1 and crossings_by_from_p:
        chain = _extract_primary_chain(crossings_by_from_p)
        mu_max_bound = max(mu_grid)
        while len(chain) >= 2 and chain[-1] * 2 <= spec.max_period // 2:
            last_p = chain[-1]
            prev_p = chain[-2]
            next_p = 2 * last_p
            if next_p in crossings_by_from_p:
                chain.append(next_p)
                continue
            mu_last = crossings_by_from_p[last_p]["mu"]
            mu_prev = crossings_by_from_p[prev_p]["mu"]
            delta_mu = mu_last - mu_prev
            if delta_mu <= 1e-11:
                break
            win_lo = mu_last + 0.02 * delta_mu
            win_hi = min(mu_max_bound, mu_last + 0.55 * delta_mu)
            if win_hi <= win_lo:
                break
            local_mus = np.linspace(win_lo, win_hi, 48)
            last_loc_per = None
            found_next = None
            for m_val in local_mus:
                p_loc, _, cm_loc, st_loc = _eval_sweep_point(
                    spec,
                    float(m_val),
                    burn_in=max(spec.burn_in, 3000),
                    measure_steps=max(spec.measure_steps, 4 * next_p + 64),
                )
                if p_loc is None:
                    continue
                rec = {
                    "mu": float(m_val),
                    "period": p_loc,
                    "cycle_mult": cm_loc,
                    "x_last": float(st_loc[-1, 0]),
                }
                if last_loc_per is not None and last_loc_per["period"] == next_p and p_loc == 2 * next_p:
                    found_next = _refine_period_doubling_1d(
                        spec, last_loc_per["mu"], rec["mu"], next_p, last_loc_per["x_last"]
                    )
                    break
                last_loc_per = rec
            if found_next is None:
                break
            crossings_by_from_p[next_p] = found_next
            chain.append(next_p)

    primary_chain_keys = _extract_primary_chain(crossings_by_from_p)
    primary_crossings = [crossings_by_from_p[p] for p in primary_chain_keys]
    ordered_crossings = sorted(crossings_by_from_p.values(), key=lambda c: c["mu"])

    delta_estimates: list[dict[str, Any]] = []
    for i in range(1, len(primary_crossings) - 1):
        c_prev = primary_crossings[i - 1]
        c_cur = primary_crossings[i]
        c_next = primary_crossings[i + 1]
        if c_cur["from_period"] == 2 * c_prev["from_period"] and c_next["from_period"] == 2 * c_cur["from_period"]:
            num = c_cur["mu"] - c_prev["mu"]
            den = c_next["mu"] - c_cur["mu"]
            if den > 1e-13:
                est = num / den
                delta_estimates.append(
                    {
                        "stage": f"{c_prev['from_period']}->{c_cur['from_period']}->{c_next['from_period']}->{c_next['to_period']}",
                        "delta_hat": float(est),
                        "rel_error_vs_feigenbaum": float(abs(est - FEIGENBAUM_DELTA_REF) / FEIGENBAUM_DELTA_REF),
                    }
                )

    max_sweep_ftle = max(
        (r["ftle"] for r in records if math.isfinite(r["ftle"])),
        default=0.0,
    )
    return {
        "crossings": ordered_crossings,
        "delta_estimates": delta_estimates,
        "best_delta_estimate": delta_estimates[-1]["delta_hat"] if delta_estimates else None,
        "max_sweep_ftle_nats": float(max_sweep_ftle),
        "sweep_points": len(records),
    }


def _rosenstein_proxy_ftle(states: np.ndarray) -> float:
    """Fallback trajectory-only nearest-neighbor divergence proxy when Jacobians are absent."""
    arr = upcast_numeric_array(states)
    if np.iscomplexobj(arr):
        arr = np.concatenate([arr.real, arr.imag], axis=-1)
    if arr.ndim == 1:
        arr = arr[:, None]
    n = min(len(arr), 512)
    if n < 24:
        return 0.0
    pts = arr[:n]
    diffs = pts[:, None, :] - pts[None, :, :]
    dists = np.linalg.norm(diffs, axis=2)
    idx = np.arange(n)
    mask = np.abs(idx[:, None] - idx[None, :]) <= 4
    dists[mask] = np.inf
    valid_n = n - 6
    dists = dists[:valid_n, :valid_n]
    nn_idx = np.argmin(dists, axis=1)
    d0 = dists[np.arange(valid_n), nn_idx]
    d_step = np.linalg.norm(pts[np.arange(valid_n) + 1] - pts[nn_idx + 1], axis=1)
    good = (d0 > 1e-12) & (d_step > 1e-12) & np.isfinite(d0)
    if not np.any(good):
        return 0.0
    return float(np.mean(np.log(d_step[good] / d0[good])))


def analyze_bifurcation(
    bundle: ArtifactBundle,
    *,
    max_exact_steps: int = 2048,
) -> RegimeResult:
    """Evaluate Regime 7 (Bifurcation & Chaos) on an ArtifactBundle."""
    metrics: dict[str, MetricValue] = {}
    witnesses: dict[str, Any] = {}
    notes: list[str] = [
        "Guardrail: Feigenbaum's constant (delta ~ 4.6692016) is NOT proven irrational or transcendental; used strictly as a universal dynamical scaling constant."
    ]

    jacs: np.ndarray | None = None
    states: np.ndarray | None = None
    sweep_spec: ParameterSweepSpec | None = None

    if bundle.trajectory is not None:
        states = upcast_numeric_array(bundle.trajectory.states())
        if states.ndim == 1:
            states = states[:, None]
        raw_jacs = bundle.trajectory.jacobians()
        if raw_jacs is not None:
            jacs = upcast_numeric_array(raw_jacs)
        sweep_spec = bundle.trajectory.parameter_sweep()
    elif bundle.operator is not None:
        mats = tuple(upcast_numeric_array(m) for m in bundle.operator.matrices())
        jacs = np.stack(mats, axis=0)

    if jacs is None and states is None and sweep_spec is None:
        return RegimeResult(
            regime="bifurcation",
            canonical_symbol="delta",
            score=None,
            applicable=False,
            rigor_tier=RigorTier.ASYMPTOTIC,
            notes=["Requires a TrajectoryAdapter (with Jacobians or parameter sweep) or OperatorAdapter."],
        )

    ftle_max: float | None = None
    local_std = 0.0
    dist_m1: float | None = None
    tier = RigorTier.ASYMPTOTIC

    if jacs is not None and len(jacs) >= 1:
        ftle = compute_ftle_spectrum(jacs)
        ftle_max = ftle["ftle_max_nats"]
        local_std = ftle["local_log_expansion_std"]
        period = _detect_orbit_period(states) if (states is not None and len(states) >= 8) else None
        mono = _cycle_monodromy_diagnostics(jacs, period, max_exact_steps=max_exact_steps)
        dist_m1 = (
            mono["cycle_dist_to_minus_one"]
            if mono["cycle_dist_to_minus_one"] is not None
            else mono["min_step_dist_to_minus_one"]
        )
        mono_tier = RigorTier.ASYMPTOTIC if mono["subsampled"] else RigorTier.NUMERICAL_FLOAT64
        if mono["subsampled"]:
            notes.append(
                f"Jacobian spectral scan subsampled with stride {mono['sample_stride']} "
                f"(total_steps={mono['total_step_count']} > max_exact_steps={max_exact_steps}); "
                "spectral radius metrics downgraded to ASYMPTOTIC."
            )

        metrics["ftle_max_nats"] = MetricValue(
            name="ftle_max_nats",
            value=ftle["ftle_max_nats"],
            rigor_tier=RigorTier.ASYMPTOTIC,
            unit="nats/step",
            description="Largest finite-time Lyapunov exponent via Benettin QR orthonormalization (raw float64).",
        )
        metrics["ftle_max_bits"] = MetricValue(
            name="ftle_max_bits",
            value=ftle["ftle_max_bits"],
            rigor_tier=RigorTier.ASYMPTOTIC,
            unit="bits/step",
            description="Largest FTLE in base-2 bits/step (ln(2) nats = 1.0 bit for logistic mu=4).",
        )
        metrics["ftle_local_expansion_std"] = MetricValue(
            name="ftle_local_expansion_std",
            value=local_std,
            rigor_tier=RigorTier.NUMERICAL_FLOAT64,
            unit="nats/step",
            description="Float64 standard deviation of per-step log Jacobian expansion (0 for constant unitary rotation; >0 at Feigenbaum edge of chaos).",
        )
        metrics["jacobian_spectral_radius_mean"] = MetricValue(
            name="jacobian_spectral_radius_mean",
            value=mono["mean_step_spectral_radius"],
            rigor_tier=mono_tier,
            description="Mean per-step Jacobian spectral radius rho(J_t) (float64).",
        )
        metrics["jacobian_spectral_radius_max"] = MetricValue(
            name="jacobian_spectral_radius_max",
            value=mono["max_step_spectral_radius"],
            rigor_tier=mono_tier,
            description="Maximum per-step Jacobian spectral radius max_t rho(J_t) (float64).",
        )
        metrics["eigenvalue_dist_to_minus_one"] = MetricValue(
            name="eigenvalue_dist_to_minus_one",
            value=dist_m1,
            rigor_tier=mono_tier,
            description="Minimum distance of Jacobian/cycle eigenvalue to -1 (period-doubling onset criterion, float64).",
        )
        if period is not None:
            metrics["detected_attractor_period"] = MetricValue(
                name="detected_attractor_period",
                value=int(period),
                rigor_tier=RigorTier.NUMERICAL_FLOAT64,
                description="Float64 tolerance-detected periodic orbit length on trajectory tail.",
            )
        witnesses["ftle_spectrum"] = ftle["ftle_spectrum_nats"]
        witnesses["monodromy"] = mono
        witnesses["subsampled"] = bool(mono["subsampled"])
        witnesses["sample_stride"] = int(mono["sample_stride"])
    elif states is not None:
        ftle_max = _rosenstein_proxy_ftle(states)
        tier = RigorTier.EMPIRICAL_PROXY
        metrics["ftle_rosenstein_proxy_nats"] = MetricValue(
            name="ftle_rosenstein_proxy_nats",
            value=ftle_max,
            rigor_tier=RigorTier.EMPIRICAL_PROXY,
            unit="nats/step",
            description="Trajectory-only nearest-neighbor divergence proxy (no Jacobians supplied).",
        )
        notes.append("No Jacobians supplied; FTLE estimated via Rosenstein nearest-neighbor EMPIRICAL_PROXY.")

    sweep_info: dict[str, Any] | None = None
    if sweep_spec is not None:
        sweep_info = analyze_parameter_sweep(sweep_spec)
        metrics["period_doubling_crossings_detected"] = MetricValue(
            name="period_doubling_crossings_detected",
            value=len(sweep_info["crossings"]),
            rigor_tier=RigorTier.ASYMPTOTIC,
            description="Number of period-doubling bifurcations (eigenvalue crossing -1) detected across parameter sweep.",
        )
        if sweep_info["best_delta_estimate"] is not None:
            metrics["feigenbaum_delta_estimate"] = MetricValue(
                name="feigenbaum_delta_estimate",
                value=sweep_info["best_delta_estimate"],
                rigor_tier=RigorTier.ASYMPTOTIC,
                description="Highest-order period-doubling scaling ratio (mu_k - mu_{k-1}) / (mu_{k+1} - mu_k) approaching delta ~ 4.6692.",
            )
        witnesses["period_doubling_crossings"] = sweep_info["crossings"]
        witnesses["feigenbaum_delta_estimates"] = sweep_info["delta_estimates"]

    chaos_term = 0.0
    if ftle_max is not None and ftle_max > 0.0:
        chaos_term = 1.0 - math.exp(-3.0 * ftle_max)

    flip_proximity = 0.0
    if dist_m1 is not None:
        flip_proximity = math.exp(-4.0 * dist_m1)

    edge_of_chaos_term = 0.0
    if ftle_max is not None and abs(ftle_max) < 0.08 and local_std > 0.1:
        edge_of_chaos_term = min(1.0, local_std / 0.8) * math.exp(-15.0 * abs(ftle_max))

    sweep_term = 0.0
    if sweep_info is not None and len(sweep_info["crossings"]) > 0:
        sweep_term = min(1.0, 0.35 + 0.15 * len(sweep_info["crossings"]))

    score = max(chaos_term, 0.70 * flip_proximity, 0.75 * edge_of_chaos_term, sweep_term)

    return RegimeResult(
        regime="bifurcation",
        canonical_symbol="delta",
        score=score,
        applicable=True,
        rigor_tier=tier,
        metrics=metrics,
        witnesses=witnesses,
        notes=notes,
    )
