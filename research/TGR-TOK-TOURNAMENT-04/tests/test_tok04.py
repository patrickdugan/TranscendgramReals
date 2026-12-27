"""Invariant checks for TGR-TOK-TOURNAMENT-04 receipt and en_code_bpe_49k artifact."""

from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
RECEIPT = ROOT / "fixtures" / "receipt.json"


def test_tok04_receipt_invariants() -> None:
    data = json.loads(RECEIPT.read_text(encoding="utf-8"))
    assert data["study"] == "TGR-TOK-TOURNAMENT-04"
    lm = data["lm_100m"]
    arms = lm["arms"]
    assert len(arms) == 5
    ref = next(a for a in arms if a["arm"] == "dg_incumbent_49k")
    for a in arms:
        assert a["total_params"] == ref["total_params"]
        assert a["train_tokens_seen"] == ref["train_tokens_seen"]
        assert a["train_tokens_seen"] >= 100_000_000
        assert a["steps"] == ref["steps"]
        assert len(a["trajectory"]) == 4
        for sn, sv in a["eval_splits"].items():
            assert sv["utf8_bytes"] == ref["eval_splits"][sn]["utf8_bytes"]
            assert sv["nats_per_byte"] > 0.0
    assert len(lm["floor_scorecard_vs_ref"]) == 4


def test_en_code_bpe_byte_exact() -> None:
    from tokenizers import Tokenizer

    p = ROOT / "fixtures" / "tokenizers" / "en_code_bpe_49k.json"
    tok = Tokenizer.from_file(str(p))
    assert tok.get_vocab_size() == 49152
    for s in [
        "def f(x):\n    return x * 2  # 1234567\n",
        r"\nabla f(x) = \sum_{i=1}^{100} x_i",
        "eot:\x04 ack:\x06 dc3:\x13 dc4:\x14 syn:\x16 gs:\x1d end",
        "বাংলাদেশের রাজধানী ঢাকা।",
        "Ang Maynila ay ang kabisera ng Pilipinas.",
    ]:
        assert tok.decode(tok.encode(s, add_special_tokens=False).ids, skip_special_tokens=False) == s


def test_seed2_receipt_invariants() -> None:
    s2 = json.loads((ROOT / "fixtures" / "seed2_receipt.json").read_text(encoding="utf-8"))
    assert s2["study"] == "TGR-TOK-TOURNAMENT-04-S2"
    arms = s2["seed2_run"]["arms"]
    assert {a["arm"] for a in arms} == {"ordinary_bpe_49k", "pafast_parity_75_49k"}
    for a in arms:
        assert a["seed"] == 20261227
        assert a["train_tokens_seen"] == 100_663_296
        assert a["aggregates"]["total_rev_fails_in_eval"] == 0
    assert s2["two_seed_summary_vs_dg_s1"]["tech:code"]["p75_wins_of_2_seeds"] == 2
    assert s2["two_seed_summary_vs_dg_s1"]["real_byte_wtd_npb"]["p75_wins_of_2_seeds"] == 0
