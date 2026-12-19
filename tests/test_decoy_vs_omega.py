"""Calibration separation tests: Statistical Decoy (C_2) vs. Empirical Omega-proxy."""

from __future__ import annotations

from transcendgram import RigorTier, profile_builtin


def test_champernowne_vs_omega_proxy_decoy_separation() -> None:
    rep_c2 = profile_builtin("C_2", n_digits=8192, dps=160)
    rep_omega = profile_builtin("omega_proxy", n_digits=8192, seed=0, dps=160)

    dec_c2 = rep_c2.regimes["decoy"]
    dec_om = rep_omega.regimes["decoy"]
    inc_c2 = rep_c2.regimes["incompressibility"]
    inc_om = rep_omega.regimes["incompressibility"]

    # Both pass low-order Borel frequency normality checks (while non-normal tau fails)
    assert dec_c2.metrics["borel_low_order_pass"].value is True
    assert dec_om.metrics["borel_low_order_pass"].value is True
    assert dec_c2.metrics["borel_normality_score"].value > 0.85
    assert dec_om.metrics["borel_normality_score"].value > 0.90
    # Omega-proxy also passes stricter O(N^{-1/2}) i.i.d. chi-square test
    assert dec_om.metrics["iid_chi2_low_order_pass"].value is True

    # C_2 collapses to a tiny verified MDL ratio while Omega-proxy remains near 1.0
    assert dec_c2.metrics["best_mdl_ratio"].value < 0.08
    assert dec_c2.witnesses["best_compressor"] == "delta_mdl"
    assert dec_om.metrics["best_mdl_ratio"].value >= 0.98

    # Normality-vs-MDL divergence cleanly separates C_2 from Omega-proxy
    assert dec_c2.metrics["normality_vs_mdl_divergence"].value > 0.80
    assert dec_om.metrics["normality_vs_mdl_divergence"].value < 0.05

    # Regime scores reflect sharp separation on both decoy and incompressibility axes
    assert dec_c2.score is not None and dec_c2.score > 0.70
    assert dec_om.score is not None and dec_om.score < 0.05
    assert inc_c2.score is not None and inc_c2.score < 0.10
    assert inc_om.score is not None and inc_om.score > 0.90

    # Confirm Schnorr-Stimm / Ziv finite-state LZ78 cannot compress Borel-normal C_2
    assert dec_c2.metrics["lz78_normalized_rate"].value > 1.0


def test_incompressibility_strict_empirical_proxy_guardrail() -> None:
    rep_omega = profile_builtin("omega_proxy", n_digits=4096, seed=42, dps=120)
    inc = rep_omega.regimes["incompressibility"]

    assert inc.rigor_tier == RigorTier.EMPIRICAL_PROXY
    for metric_name, mv in inc.metrics.items():
        assert mv.rigor_tier == RigorTier.EMPIRICAL_PROXY, (
            f"Omega-axis metric {metric_name!r} must be EMPIRICAL_PROXY, got {mv.rigor_tier}"
        )

    guardrail_text = " ".join(rep_omega.guardrails).lower()
    assert "uncomputable" in guardrail_text
    assert "omega" in guardrail_text
    assert "kolmogorov" in guardrail_text
