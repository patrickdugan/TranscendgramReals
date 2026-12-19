"""Regime 5: Normality vs. Algorithmic Compressibility (C_2 — Champernowne Decoy).

Contrasts multi-order Borel normality discrepancy (exact Fraction sliding total
variation distance and non-overlapping chi-square goodness-of-fit) directly
against lossless compression upper bounds (LZ76, LZ78, Re-Pair grammar,
piecewise delta-MDL, and standard byte codecs).
"""

from __future__ import annotations

from collections import Counter
from fractions import Fraction
from typing import Any

from scipy.stats import chi2

from transcendgram._compression import (
    lz76_complexity,
    lz78_complexity,
    multi_compressor_bounds,
)
from transcendgram.adapters import ArtifactBundle
from transcendgram.schema import MetricValue, RegimeResult, RigorTier


def compute_borel_normality_discrepancy(
    digits: tuple[int, ...],
    base: int,
) -> dict[str, Any]:
    """Compute exact Fraction multi-order total variation distance and non-overlapping chi-square tests."""
    n = len(digits)
    if n < 8:
        return {
            "max_order_k": 0,
            "tv_by_order_exact": {},
            "tv_by_order": {},
            "chi2_stat_by_order": {},
            "chi2_p_by_order": {},
            "mean_tv_exact": Fraction(1, 1),
            "max_tv_exact": Fraction(1, 1),
            "mean_tv": 1.0,
            "max_tv": 1.0,
            "normality_score": 0.0,
            "low_order_passes": False,
            "iid_chi2_low_order_passes": False,
        }

    # Exact integer expected-count check: floor(N / k) >= 10 * b^k
    orders: list[int] = []
    for k in range(1, 7):
        n_blocks = n // k
        if n_blocks >= 10 * (base**k):
            orders.append(k)
        else:
            break
    if not orders:
        orders = [1]

    tv_by_order_exact: dict[int, Fraction] = {}
    tv_by_order: dict[int, float] = {}
    chi2_stats: dict[int, float] = {}
    chi2_pvals: dict[int, float] = {}

    for k in orders:
        num_states = base**k
        n_win = n - k + 1
        win_counts = Counter(digits[i : i + k] for i in range(n_win))

        # Exact Fraction Total Variation distance:
        # TV_k = (1/2) * sum_w |cnt_w / n_win - 1 / num_states|
        #      = (sum_{seen} |cnt_w * num_states - n_win| + unseen * n_win) / (2 * n_win * num_states)
        seen_l1_num = sum(abs(cnt * num_states - n_win) for cnt in win_counts.values())
        unseen = num_states - len(win_counts)
        tv_k_exact = Fraction(seen_l1_num + unseen * n_win, 2 * n_win * num_states)
        tv_by_order_exact[k] = tv_k_exact
        tv_by_order[k] = float(tv_k_exact)

        # Non-overlapping k-blocks for exact independent-block chi-square test
        n_blocks = n // k
        uniform_p = 1.0 / float(num_states)
        expected = n_blocks * uniform_p
        blk_counts = Counter(digits[i * k : (i + 1) * k] for i in range(n_blocks))
        stat = 0.0
        for cnt in blk_counts.values():
            diff = cnt - expected
            stat += (diff * diff) / expected
        unseen_blk = num_states - len(blk_counts)
        stat += unseen_blk * expected
        df = num_states - 1
        pval = float(chi2.sf(stat, df=df)) if df > 0 else 1.0
        chi2_stats[k] = float(stat)
        chi2_pvals[k] = pval

    exact_vals = list(tv_by_order_exact.values())
    mean_tv_exact = sum(exact_vals, Fraction(0, 1)) / len(exact_vals)
    max_tv_exact = max(exact_vals)
    mean_tv = float(mean_tv_exact)
    max_tv = float(max_tv_exact)

    # Borel normality requires uniformity across ALL orders k; weight max_tv heavily
    normality_score = max(0.0, min(1.0, 1.0 - (0.70 * max_tv + 0.30 * mean_tv)))

    low_orders = [k for k in orders if k <= 3]
    low_order_passes = all(tv_by_order_exact[k] < Fraction(2, 25) for k in low_orders)
    iid_chi2_low_order_passes = all(chi2_pvals[k] >= 0.001 for k in low_orders)

    return {
        "max_order_k": max(orders),
        "tv_by_order_exact": tv_by_order_exact,
        "tv_by_order": tv_by_order,
        "chi2_stat_by_order": chi2_stats,
        "chi2_p_by_order": chi2_pvals,
        "mean_tv_exact": mean_tv_exact,
        "max_tv_exact": max_tv_exact,
        "mean_tv": mean_tv,
        "max_tv": max_tv,
        "normality_score": normality_score,
        "low_order_passes": low_order_passes,
        "iid_chi2_low_order_passes": iid_chi2_low_order_passes,
    }


def analyze_decoy(bundle: ArtifactBundle) -> RegimeResult:
    """Evaluate Regime 5 (Normality vs. Algorithmic Compressibility) on an ArtifactBundle."""
    if bundle.bit_stream is None or len(bundle.bit_stream.digits()) < 16:
        return RegimeResult(
            regime="decoy",
            canonical_symbol="C_2",
            score=None,
            applicable=False,
            rigor_tier=RigorTier.ASYMPTOTIC,
            notes=["Requires a BitStreamAdapter with at least 16 base-b digits."],
        )

    digits = bundle.bit_stream.digits()
    base = bundle.bit_stream.base

    norm = compute_borel_normality_discrepancy(digits, base)
    c76, r76 = lz76_complexity(digits, base)
    c78, r78 = lz78_complexity(digits, base)
    comp = multi_compressor_bounds(digits, base)

    normality_score = float(norm["normality_score"])
    mdl_ratio = float(comp["clamped_min_ratio"])
    divergence = max(0.0, normality_score - mdl_ratio)
    score = (normality_score**2) * max(0.0, 1.0 - mdl_ratio)

    notes: list[str] = [
        "By Schnorr-Stimm (1972) / Dai-Lathrop-Lutz-Mayordomo (2004), finite-state LZ78 rate is 1 for any Borel-normal sequence; beyond-finite-state verified MDL codecs (delta-MDL / Re-Pair / LZMA) unmask normal decoys like C_2."
    ]

    metrics: dict[str, MetricValue] = {
        "borel_normality_score": MetricValue(
            name="borel_normality_score",
            value=normality_score,
            rigor_tier=RigorTier.ASYMPTOTIC,
            description=(
                f"1.0 - (0.70 * max_tv + 0.30 * mean_tv) across orders k=1..{norm['max_order_k']}; "
                "near 1.0 indicates uniform k-grams across all orders."
            ),
        ),
        "borel_mean_tv_discrepancy": MetricValue(
            name="borel_mean_tv_discrepancy",
            value=norm["mean_tv_exact"],
            rigor_tier=RigorTier.EXACT,
            description=f"Exact Fraction mean sliding-window total variation distance from uniform b^{{-k}} over k=1..{norm['max_order_k']}.",
        ),
        "borel_low_order_pass": MetricValue(
            name="borel_low_order_pass",
            value=bool(norm["low_order_passes"]),
            rigor_tier=RigorTier.ASYMPTOTIC,
            description="True when low-order exact k-gram total variation satisfies TV_k < 0.08 for k=1..3 (Borel frequency uniformity).",
        ),
        "iid_chi2_low_order_pass": MetricValue(
            name="iid_chi2_low_order_pass",
            value=bool(norm["iid_chi2_low_order_passes"]),
            rigor_tier=RigorTier.ASYMPTOTIC,
            description="True when non-overlapping chi-square goodness-of-fit p >= 0.001 for k=1..3 (stricter O(N^{-1/2}) i.i.d. test).",
        ),
        "lz76_phrase_count": MetricValue(
            name="lz76_phrase_count",
            value=int(c76),
            rigor_tier=RigorTier.EXACT,
            unit="phrases",
            description="Exact Lempel-Ziv 1976 exhaustive-history parsing count.",
        ),
        "lz76_normalized_rate": MetricValue(
            name="lz76_normalized_rate",
            value=r76,
            rigor_tier=RigorTier.ASYMPTOTIC,
            description="Kaspar-Schuster normalized LZ76 complexity c_LZ76 * log_b(N) / N.",
        ),
        "lz78_phrase_count": MetricValue(
            name="lz78_phrase_count",
            value=int(c78),
            rigor_tier=RigorTier.EXACT,
            unit="phrases",
            description="Exact Lempel-Ziv 1978 dictionary parsing count.",
        ),
        "lz78_normalized_rate": MetricValue(
            name="lz78_normalized_rate",
            value=r78,
            rigor_tier=RigorTier.ASYMPTOTIC,
            description="Normalized LZ78 finite-state complexity c_LZ78 * log_b(N) / N.",
        ),
        "repair_grammar_ratio": MetricValue(
            name="repair_grammar_ratio",
            value=comp["repair_ratio"],
            rigor_tier=RigorTier.EMPIRICAL_PROXY,
            description="Round-trip-verified Re-Pair straight-line grammar MDL ratio.",
        ),
        "delta_mdl_ratio": MetricValue(
            name="delta_mdl_ratio",
            value=comp["delta_mdl_ratio"],
            rigor_tier=RigorTier.EMPIRICAL_PROXY,
            description="Round-trip-verified piecewise fixed-width modular delta MDL ratio.",
        ),
        "best_mdl_ratio": MetricValue(
            name="best_mdl_ratio",
            value=mdl_ratio,
            rigor_tier=RigorTier.EMPIRICAL_PROXY,
            description="Minimum verified lossless compression ratio across {zlib, bz2, lzma, repair, delta_mdl}, clamped to 1.0.",
        ),
        "normality_vs_mdl_divergence": MetricValue(
            name="normality_vs_mdl_divergence",
            value=divergence,
            rigor_tier=RigorTier.EMPIRICAL_PROXY,
            description="max(0, normality_score - best_mdl_ratio); large positive values witness a statistical decoy.",
        ),
    }

    witnesses: dict[str, Any] = {
        "tv_by_order": {str(k): round(v, 6) for k, v in norm["tv_by_order"].items()},
        "tv_by_order_exact": {str(k): v for k, v in norm["tv_by_order_exact"].items()},
        "chi2_p_by_order": {str(k): v for k, v in norm["chi2_p_by_order"].items()},
        "best_compressor": comp["best_compressor"],
        "raw_compressor_ratios": {
            "zlib": comp["zlib_ratio"],
            "bz2": comp["bz2_ratio"],
            "lzma": comp["lzma_ratio"],
            "repair_grammar": comp["repair_ratio"],
            "delta_mdl": comp["delta_mdl_ratio"],
        },
        "normality_vs_mdl_divergence": divergence,
    }

    return RegimeResult(
        regime="decoy",
        canonical_symbol="C_2",
        score=score,
        applicable=True,
        rigor_tier=RigorTier.EMPIRICAL_PROXY,
        metrics=metrics,
        witnesses=witnesses,
        notes=notes,
    )
