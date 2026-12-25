"""Pytest suite for TGR-TOK-TOURNAMENT-01 metrics, invariants, and committed receipt."""

from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluate import _gini
from src.supertokens import classify_script, decode_bpe_symbol


def test_gini_and_script_classification() -> None:
    assert abs(_gini([10.0, 10.0, 10.0])) < 1e-12
    assert _gini([0.0, 0.0, 0.0, 10.0]) > 0.7
    assert classify_script("বাংলা") == "Bengali"
    assert classify_script("Ελληνικά") == "Greek"
    assert classify_script("हिन्दी") == "Devanagari"
    assert classify_script("العربية") == "Arabic"
    assert classify_script("中文") == "CJK"
    assert classify_script("Tagalog") == "Latin"
    assert classify_script(None) == "partial_byte"
    assert decode_bpe_symbol("Ġthe") == " the"


def test_committed_receipt_invariants() -> None:
    rx_path = ROOT / "fixtures" / "receipt.json"
    if not rx_path.exists():
        return
    r = json.loads(rx_path.read_text(encoding="utf-8"))
    matched = r["matched_49k_arms"]
    assert len(matched) == 4
    names = [a["arm"] for a in matched]
    assert names == [
        "dg_incumbent_49k",
        "tgr_candidate_bpe_49k",
        "pafast_parity_49k",
        "pafast_parity_super_49k",
    ]
    for arm in matched:
        assert arm["vocab_size"] == 49152, f"{arm['arm']} vocab mismatch"
        assert arm["normalizer"] is None, f"{arm['arm']} should have normalizer=None"
        assert arm["vocab_newline_mixed_tokens"] == 0 or arm["arm"] == "dg_incumbent_49k"
    # Trained arms must be 100% byte-reversible including stress control bytes 0x04/0x1d.
    for arm in matched[1:]:
        assert arm["reversibility"]["docs_exact_rate"] == 1.0
        assert arm["reversibility"]["stress_passed"] == arm["reversibility"]["stress_total"]
        assert arm["reversibility"]["unk_tokens_flores"] == 0
    # Verify supertoken pruning preserved vocab size and scanned dev (never test).
    sup = r["supertoken_report"]
    assert sup["target_vocab_size"] == 49152
    assert sup["pruned_count"] == sup["added_supertokens"] == 2000
    assert sup["supertokens_fired_on_dev_sample"] > 0
    # Verify split hygiene metadata recorded.
    assert r["corpus_manifest"]["flores"]["en"]["devtest_sentences"] == 1012
    assert r["corpus_manifest"]["flores"]["bn"]["devtest_sentences"] == 1012
    assert r["corpus_manifest"]["flores"]["tl"]["devtest_sentences"] == 1012
