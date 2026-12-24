"""Benign synthetic educational benchmark for algebraic decomposition.

Features:
- Train/dev split (disjoint families and fields from holdout)
- Held-out polynomial families: char-p inseparable (zero derivative),
  cyclotomic/shift (X^n - c), high-multiplicity few-distinct (r << d),
  and equal-degree/irreducible traps
- Negative/tamper control mutations testing zero-trust verification
- Exact certified correctness (0/1) vs explicit partial-credit scoring [0, 1]
  with zero external dependencies beyond stdlib and local ff/poly/verify modules.
"""

from __future__ import annotations

import copy
import random
from typing import Any

from .ff import FiniteField, factor_int_small, prime_field
from .poly import (
    Poly,
    build_poly_factor_cert,
    factor_cz,
    poly_deg,
    poly_from_ints,
    poly_from_json,
    poly_monic,
    poly_mul,
    poly_one,
    poly_pow,
    poly_reconstruct,
    poly_sub,
    poly_to_json,
    poly_xgcd,
    rabin_is_irreducible,
)
from .verify import verify_poly_factor_cert


def _random_monic_irred(F: FiniteField, deg: int, rng: random.Random) -> Poly:
    """Sample a random monic irreducible polynomial of degree `deg` over F."""
    while True:
        coeffs = [tuple(rng.randrange(F.p) for _ in range(F.e)) for _ in range(deg)] + [F.one]
        cand = tuple(coeffs)
        if rabin_is_irreducible(F, cand):
            return cand


def _num_monic_irreds(q: int, d: int) -> int:
    """Necklace formula: (1/d) sum_{k | d} mu(d/k) q^k."""
    def _mu(n: int) -> int:
        res = 1
        rem = n
        p = 2
        while p * p <= rem:
            if rem % p == 0:
                rem //= p
                if rem % p == 0:
                    return 0
                res = -res
            p = 3 if p == 2 else p + 2
        if rem > 1:
            res = -res
        return res

    total = 0
    for k in range(1, d + 1):
        if d % k == 0:
            total += _mu(d // k) * (q**k)
    return total // d


def _distinct_irreds(F: FiniteField, deg: int, count: int, rng: random.Random) -> list[Poly]:
    avail = _num_monic_irreds(F.q, deg)
    if count > avail:
        raise ValueError(f"requested {count} irreducibles of deg {deg} over {F.label()}, only {avail} exist")
    seen: set[Poly] = set()
    out: list[Poly] = []
    while len(out) < count:
        ir = _random_monic_irred(F, deg, rng)
        if ir not in seen:
            seen.add(ir)
            out.append(ir)
    return out


def _nonzero_scalar(F: FiniteField, rng: random.Random):
    while True:
        el = tuple(rng.randrange(F.p) for _ in range(F.e))
        if not F.is_zero(el):
            return el


def _make_record(
    item_id: str,
    split: str,
    family: str,
    F: FiniteField,
    lc,
    factors: list[tuple[Poly, int]],
    note: str = "",
) -> dict[str, Any]:
    g = poly_reconstruct(F, lc, factors)
    cert = build_poly_factor_cert(F, g, lc, factors, algorithm="ground_truth_construction")
    ok, msg = verify_poly_factor_cert(cert)
    if not ok:
        raise RuntimeError(f"constructed fixture {item_id} failed self-check: {msg}")
    return {
        "id": item_id,
        "split": split,
        "family": family,
        "field_label": F.label(),
        "degree": poly_deg(g),
        "num_distinct_factors": len(cert["factors"]),
        "note": note,
        "certificate": cert,
    }


def generate_benchmark_splits(seed: int = 20261224) -> tuple[list[dict], list[dict], list[dict]]:
    """Generate deterministic train, holdout, and tampered control splits."""
    rng = random.Random(seed)

    # Disjoint fields for train vs holdout (with F_2 / F_3 used only on different families or extensions).
    f5 = prime_field(5)
    f7 = prime_field(7)
    f11 = prime_field(11)
    f2_2 = FiniteField(2, (1, 1, 1))       # GF(4) = F_2[Z]/(Z^2 + Z + 1)
    f3 = prime_field(3)

    f13 = prime_field(13)
    f17 = prime_field(17)
    f19 = prime_field(19)
    f2 = prime_field(2)
    f2_3 = FiniteField(2, (1, 1, 0, 1))    # GF(8) = F_2[Z]/(Z^3 + Z + 1)
    f3_2 = FiniteField(3, (1, 0, 1))       # GF(9) = F_3[Z]/(Z^2 + 1)

    train: list[dict] = []
    # Train family 1: split_linear (12 items)
    for i, F in enumerate([f5, f5, f5, f7, f7, f7, f11, f11, f11, f2_2, f2_2, f2_2]):
        n_lin = 2 + (i % 3)
        facs = [(ir, 1) for ir in _distinct_irreds(F, 1, n_lin, rng)]
        train.append(_make_record(f"tr-lin-{i:02d}", "train", "split_linear", F, _nonzero_scalar(F, rng), facs))

    # Train family 2: sqf_mixed_deg (12 items)
    for i, F in enumerate([f3, f3, f5, f5, f7, f7, f11, f11, f2_2, f2_2, f3, f5]):
        degs = [1, 2] if i % 3 == 0 else ([1, 3] if i % 3 == 1 else [2, 3])
        facs: list[tuple[Poly, int]] = []
        used: set[Poly] = set()
        for d in degs:
            while True:
                ir = _random_monic_irred(F, d, rng)
                if ir not in used:
                    used.add(ir)
                    facs.append((ir, 1))
                    break
        train.append(_make_record(f"tr-mix-{i:02d}", "train", "sqf_mixed_deg", F, _nonzero_scalar(F, rng), facs))

    # Train family 3: repeated_char_coprime (12 items, p \nmid mult)
    for i, F in enumerate([f3, f3, f5, f5, f5, f7, f7, f7, f11, f11, f5, f7]):
        a1 = 2
        a2 = 1 if F.p == 3 else (2 if i % 2 == 0 else 3)
        if a2 % F.p == 0:
            a2 = 1
        ir1 = _random_monic_irred(F, 1, rng)
        ir2 = _random_monic_irred(F, 2, rng)
        facs = [(ir1, a1), (ir2, a2)]
        train.append(_make_record(f"tr-rep-{i:02d}", "train", "repeated_char_coprime", F, _nonzero_scalar(F, rng), facs))

    holdout: list[dict] = []
    # Holdout family 1: char_p_inseparable (9 items, exact p-th powers -> derivative identically zero!)
    for i, F in enumerate([f2, f2, f2, f3, f3, f2_3, f2_3, f3_2, f3_2]):
        deg1 = 1 if i % 2 == 0 else 2
        ir1 = _random_monic_irred(F, deg1, rng)
        mult1 = F.p * (1 + (i % 2))
        facs = [(ir1, mult1)]
        if i % 3 != 0:
            ir2 = _random_monic_irred(F, 1, rng)
            while ir2 == ir1:
                ir2 = _random_monic_irred(F, 1, rng)
            facs.append((ir2, F.p))
        holdout.append(
            _make_record(
                f"ho-insep-{i:02d}",
                "holdout",
                "char_p_inseparable",
                F,
                _nonzero_scalar(F, rng),
                facs,
                note="pure p-th power (formal derivative == 0)",
            )
        )

    # Holdout family 2: cyclotomic_shift X^n - c (9 items, disjoint primes 13, 17, 19 and GF(9))
    cyc_specs = [
        (f13, 6, 1), (f13, 4, 1), (f13, 6, 5),
        (f17, 8, 1), (f17, 4, 1), (f17, 8, 3),
        (f19, 6, 1), (f19, 9, 1), (f3_2, 8, 1),
    ]
    for i, (F, n, c_int) in enumerate(cyc_specs):
        c = F.elem(c_int)
        # X^n - c
        raw = [F.neg(c)] + [F.zero] * (n - 1) + [F.one]
        g = tuple(raw)
        lc_g, facs = factor_cz(F, g, seed=seed + 500 + i)
        holdout.append(
            _make_record(
                f"ho-cyc-{i:02d}",
                "holdout",
                "cyclotomic_shift",
                F,
                lc_g,
                facs,
                note=f"X^{n} - {c_int}",
            )
        )

    # Holdout family 3: high_mult_few_distinct (9 items, r in {2,3}, degree up to 18)
    hm_specs = [
        (f2, [(1, 5), (2, 3)]),
        (f2, [(1, 4), (3, 3)]),
        (f2, [(2, 4), (3, 2)]),
        (f3, [(1, 6), (2, 2)]),
        (f3, [(1, 4), (1, 5), (2, 2)]),
        (f13, [(1, 5), (1, 4), (2, 2)]),
        (f17, [(1, 6), (2, 3)]),
        (f2_3, [(1, 4), (1, 4), (2, 2)]),
        (f3_2, [(1, 6), (1, 3)]),
    ]
    for i, (F, spec) in enumerate(hm_specs):
        used_ir: set[Poly] = set()
        facs = []
        for d, m in spec:
            while True:
                ir = _random_monic_irred(F, d, rng)
                if ir not in used_ir:
                    used_ir.add(ir)
                    facs.append((ir, m))
                    break
        holdout.append(
            _make_record(
                f"ho-hm-{i:02d}",
                "holdout",
                "high_mult_few_distinct",
                F,
                _nonzero_scalar(F, rng),
                facs,
                note="high multiplicity, r <= 3 distinct factors (Ye-Zhang r << d regime)",
            )
        )

    # Holdout family 4: irreducible_and_ed_trap (9 items, DDF-hard equal-degree products or irreducible)
    ed_specs = [
        (f2, 4, 3),   # 3 distinct quartics over GF(2) (all 3 exist; deg 12)
        (f2, 3, 2),   # 2 distinct cubics over GF(2) (deg 6)
        (f2, 5, 1),   # single irreducible quintic
        (f3_2, 2, 3), # 3 distinct quadratics over GF(9)
        (f13, 2, 3),  # 3 distinct quadratics over GF(13)
        (f17, 2, 3),  # 3 distinct quadratics over GF(17)
        (f19, 3, 2),  # 2 distinct cubics over GF(19)
        (f13, 4, 1),  # single irreducible quartic
        (f2_3, 2, 3), # 3 distinct quadratics over GF(8)
    ]
    for i, (F, d, cnt) in enumerate(ed_specs):
        facs = [(ir, 1) for ir in _distinct_irreds(F, d, cnt, rng)]
        holdout.append(
            _make_record(
                f"ho-ed-{i:02d}",
                "holdout",
                "irreducible_and_ed_trap",
                F,
                _nonzero_scalar(F, rng),
                facs,
                note=f"{cnt} distinct irreducibles of equal degree {d}",
            )
        )

    # Negative / tamper control suite (24 items, derived deterministically from train/holdout).
    controls: list[dict] = []

    def _add_ctrl(cid: str, mutation: str, base_cert: dict, mutated_cert: dict) -> None:
        ok, msg = verify_poly_factor_cert(mutated_cert)
        if ok:
            raise RuntimeError(f"tamper control {cid} ({mutation}) unexpectedly PASSED verifier!")
        controls.append(
            {
                "id": cid,
                "split": "controls",
                "mutation": mutation,
                "expected_valid": False,
                "verifier_rejection_reason": msg,
                "base_certificate": base_cert,
                "tampered_certificate": mutated_cert,
            }
        )

    # Pick 3 multi-factor base records with at least one multiplicity >= 2 and one deg >= 2.
    rep_bases = [r["certificate"] for r in train if r["family"] == "repeated_char_coprime"][:3]
    mix_bases = [r["certificate"] for r in train if r["family"] == "sqf_mixed_deg"][:3]
    ed_bases = [
        r["certificate"]
        for r in holdout
        if r["family"] == "irreducible_and_ed_trap"
        and r["num_distinct_factors"] >= 2
        and any(len(fe["poly"]) - 1 >= 2 for fe in r["certificate"]["factors"])
    ][:3]

    for i, base in enumerate(rep_bases):
        F = FiniteField.from_spec(base["field"])
        # 1. dropped_multiplicity
        m1 = copy.deepcopy(base)
        m1["factors"][0]["mult"] -= 1
        _add_ctrl(f"ctl-drop-{i}", "dropped_multiplicity", base, m1)

        # 2. duplicate_factor (split P^a into P^(a-1) and P^1)
        m2 = copy.deepcopy(base)
        orig_f = copy.deepcopy(m2["factors"][0])
        orig_f["mult"] -= 1
        dup_f = copy.deepcopy(m2["factors"][0])
        dup_f["mult"] = 1
        m2["factors"] = [orig_f, dup_f] + m2["factors"][1:]
        _add_ctrl(f"ctl-dup-{i}", "duplicate_factor", base, m2)

        # 3. wrong_lc
        m3 = copy.deepcopy(base)
        bad_lc = F.add(F.elem_from_json(m3["lc"]), F.one)
        if F.is_zero(bad_lc):
            bad_lc = F.add(bad_lc, F.one)
        m3["lc"] = F.elem_to_json(bad_lc)
        _add_ctrl(f"ctl-lc-{i}", "wrong_lc", base, m3)

    for i, base in enumerate(mix_bases):
        F = FiniteField.from_spec(base["field"])
        # 4. merged_reducible (passes product reconstruction, FAILS Rabin irreducibility!)
        m4 = copy.deepcopy(base)
        f0 = poly_from_json(F, m4["factors"][0]["poly"])
        f1 = poly_from_json(F, m4["factors"][1]["poly"])
        merged = poly_mul(F, f0, f1)
        m4["factors"] = [
            {
                "poly": poly_to_json(F, merged),
                "mult": 1,
                "deg_prime_factors": [[pr, ex] for pr, ex in factor_int_small(poly_deg(merged))],
            }
        ] + m4["factors"][2:]
        m4["pairwise_bezout"] = []
        _add_ctrl(f"ctl-merge-{i}", "merged_reducible", base, m4)

        # 5. bad_bezout
        m5 = copy.deepcopy(base)
        s0 = poly_from_json(F, m5["pairwise_bezout"][0]["s"])
        s0_bad = poly_sub(F, s0, poly_one(F))
        m5["pairwise_bezout"][0]["s"] = poly_to_json(F, s0_bad)
        _add_ctrl(f"ctl-bez-{i}", "bad_bezout", base, m5)

        # 6. missing_factor
        m6 = copy.deepcopy(base)
        m6["factors"] = m6["factors"][1:]
        m6["pairwise_bezout"] = []
        _add_ctrl(f"ctl-miss-{i}", "missing_factor", base, m6)

    for i, base in enumerate(ed_bases):
        # 7. wrong_deg_prime_factor (lie about prime factorization of deg >= 2 factor)
        m7 = copy.deepcopy(base)
        target_idx = next(idx for idx, fe in enumerate(m7["factors"]) if len(fe["poly"]) - 1 >= 2)
        d = len(m7["factors"][target_idx]["poly"]) - 1
        # Claim [d, 1] when composite, or [d-1, 1] when prime
        m7["factors"][target_idx]["deg_prime_factors"] = [[4, 1]] if d == 4 else [[d + 1, 1]]
        _add_ctrl(f"ctl-degp-{i}", "wrong_deg_prime_factor", base, m7)

        # 8. swap_prime_field (change p to next prime)
        m8 = copy.deepcopy(base)
        orig_p = m8["field"]["p"]
        new_p = {2: 5, 3: 7, 5: 11, 7: 13, 11: 17, 13: 19, 17: 23, 19: 29}.get(orig_p, 29)
        m8["field"] = {"p": new_p, "modulus": [0, 1]}
        _add_ctrl(f"ctl-field-{i}", "swap_prime_field", base, m8)

    return train, holdout, controls


def score_prediction(gold_cert: dict[str, Any], pred_cert: dict[str, Any]) -> dict[str, Any]:
    """Compare exact certified correctness (0/1) vs partial-credit scoring [0, 1].

    Partial credit intentionally mirrors naive grading rubrics:
      0.20 * lc_match
    + 0.30 * product_reconstruction_match
    + 0.25 * unique_irred_factor_f1 (ignores multiplicities)
    + 0.25 * mult_weighted_irred_f1
    Exact score is 1.0 iff `verify_poly_factor_cert(pred_cert)` passes on the
    exact same field & input polynomial.
    """
    F = FiniteField.from_spec(gold_cert["field"])
    gold_input = poly_from_json(F, gold_cert["input_poly"])
    gold_lc = F.elem_from_json(gold_cert["lc"])
    gold_map: dict[Poly, int] = {
        poly_from_json(F, fe["poly"]): int(fe["mult"]) for fe in gold_cert["factors"]
    }

    same_problem = (
        pred_cert.get("field") == gold_cert["field"]
        and pred_cert.get("input_poly") == gold_cert["input_poly"]
    )
    if not same_problem:
        return {
            "exact_certified": 0.0,
            "partial_credit": 0.0,
            "lc_match": 0.0,
            "product_match": 0.0,
            "unique_irred_f1": 0.0,
            "mult_weighted_f1": 0.0,
            "verifier_msg": "field or input_poly mismatch",
        }

    ok, msg = verify_poly_factor_cert(pred_cert)
    exact = 1.0 if ok else 0.0

    try:
        pred_lc = F.elem_from_json(pred_cert["lc"])
        lc_match = 1.0 if pred_lc == gold_lc else 0.0
        pred_pairs: list[tuple[Poly, int]] = []
        pred_map: dict[Poly, int] = {}
        for fe in pred_cert["factors"]:
            fp = poly_from_json(F, fe["poly"])
            mm = int(fe["mult"])
            if mm > 0:
                pred_pairs.append((fp, mm))
                pred_map[fp] = pred_map.get(fp, 0) + mm
        recon = poly_reconstruct(F, pred_lc, pred_pairs)
        product_match = 1.0 if recon == gold_input else 0.0

        # F1 over distinct irreducible factors (checking true irreducibility against ground truth).
        gold_keys = set(gold_map.keys())
        pred_keys = set(pred_map.keys())
        inter = len(gold_keys & pred_keys)
        unique_f1 = (2.0 * inter / (len(gold_keys) + len(pred_keys))) if (gold_keys or pred_keys) else 1.0

        # Multiplicity-weighted overlap: sum min(g[f], p[f]) / average total mult.
        g_tot = sum(gold_map.values())
        p_tot = sum(pred_map.values())
        m_inter = sum(min(gold_map[k], pred_map.get(k, 0)) for k in gold_keys)
        mult_f1 = (2.0 * m_inter / (g_tot + p_tot)) if (g_tot + p_tot) else 1.0
    except Exception:
        lc_match = product_match = unique_f1 = mult_f1 = 0.0

    partial = 0.20 * lc_match + 0.30 * product_match + 0.25 * unique_f1 + 0.25 * mult_f1
    return {
        "exact_certified": exact,
        "partial_credit": round(partial, 6),
        "lc_match": lc_match,
        "product_match": product_match,
        "unique_irred_f1": round(unique_f1, 6),
        "mult_weighted_f1": round(mult_f1, 6),
        "verifier_msg": msg,
    }
