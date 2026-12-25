"""Invariant tests for TGR-TOK-TOURNAMENT-02 receipt & tokenizer artifacts."""

from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
RECEIPT = ROOT / "fixtures" / "receipt.json"


def test_receipt_invariants() -> None:
    data = json.loads(RECEIPT.read_text(encoding="utf-8"))
    assert data["study"] == "TGR-TOK-TOURNAMENT-02"
    tok_arms = data["tokenizer_eval"]["arms"]
    assert len(tok_arms) == 4
    for a in tok_arms:
        assert a["vocab_size"] == 49152
        assert a["emb_params_tied_d2048"] == 49152 * 2048
        if a["arm"] != "dg_incumbent_49k":
            assert a["normalizer"] is None
            assert a["vocab_newline_mixed_tokens"] == 0
            assert a["reversibility"]["docs_passed"] == a["reversibility"]["docs_total"]
            assert a["reversibility"]["stress_passed"] == a["reversibility"]["stress_total"]
            assert a["spoof_probe_added_hits"] == []

    # Corpus mix gate: >= 450 MB train and realistic code share (15-25%).
    totals = data["corpus_manifest"]["totals"]
    assert totals["train_bytes"] >= 450_000_000
    assert 0.15 <= totals["code_share"] <= 0.25

    # Equal-compute LM gate: identical params, vocab, training tokens, and eval UTF-8 bytes across arms.
    lm_arms = data["lm_pretrain"]["arms"]
    assert len(lm_arms) == 4
    ref = lm_arms[0]
    for a in lm_arms:
        assert a["total_params"] == ref["total_params"]
        assert a["train_tokens_seen"] == ref["train_tokens_seen"]
        assert a["steps"] == ref["steps"]
        assert a["aggregates"]["total_rev_fails_in_eval"] == 0
        for sname, svals in a["eval_splits"].items():
            assert svals["utf8_bytes"] == ref["eval_splits"][sname]["utf8_bytes"], (
                f"{a['arm']} {sname} bytes mismatch"
            )
            assert svals["nats_per_byte"] > 0.0


def test_committed_tokenizers_byte_exact() -> None:
    from tokenizers import Tokenizer

    tok_dir = ROOT / "fixtures" / "tokenizers"
    samples = [
        "বাংলাদেশের রাজধানী ঢাকা। ২০২৬।",
        "Ang Maynila ay ang kabisera ng Pilipinas. 2026.",
        "def f(x):\n    return x * 2  # 1234567\n",
        "eot:\x04 ack:\x06 dc3:\x13 dc4:\x14 syn:\x16 gs:\x1d end",
        "cafe\u0301 re\u0301sume\u0301",
    ]
    for fn in ("ordinary_bpe_49k.json", "pafast_parity_50_49k.json", "pafast_parity_75_49k.json"):
        p = tok_dir / fn
        assert p.exists(), f"missing {p}"
        tok = Tokenizer.from_file(str(p))
        assert tok.get_vocab_size() == 49152
        for s in samples:
            assert tok.decode(tok.encode(s, add_special_tokens=False).ids, skip_special_tokens=False) == s
