"""Invariant checks for TGR-TOK-TOURNAMENT-03 receipt."""

from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
RECEIPT = ROOT / "fixtures" / "receipt.json"


def test_tok03_receipt_invariants() -> None:
    data = json.loads(RECEIPT.read_text(encoding="utf-8"))
    assert data["study"] == "TGR-TOK-TOURNAMENT-03"
    assert "dg_roundtrip_audit" in data

    lm = data["lm_tournament"]
    seeds = lm["seeds"]
    assert len(seeds) >= 2
    arm_names = lm["arm_names"]
    assert len(arm_names) == 4

    # Equal-token: exact same tokens, steps, and eval raw UTF-8 bytes per seed.
    for seed in seeds:
        eqt = [r for r in lm["runs"] if r["seed"] == seed and r["mode"] == "equal_token"]
        assert len(eqt) == 4
        ref = next(r for r in eqt if r["arm"] == "dg_incumbent_49k")
        for r in eqt:
            assert r["total_params"] == ref["total_params"]
            assert r["train_tokens_seen"] == ref["train_tokens_seen"]
            assert r["steps"] == ref["steps"]
            for sn, sv in r["eval_splits"].items():
                assert sv["utf8_bytes"] == ref["eval_splits"][sn]["utf8_bytes"]

        # Equal-raw-byte: each non-ref arm within 2% of ref raw bytes seen, independent cosine decay.
        eqb = [r for r in lm["runs"] if r["seed"] == seed and r["mode"] == "equal_raw_byte"]
        assert len(eqb) == 4
        for r in eqb:
            ratio = r["train_raw_utf8_bytes_seen"] / ref["train_raw_utf8_bytes_seen"]
            assert 0.98 <= ratio <= 1.02, f"{r['arm']} byte ratio={ratio}"
            if r["arm"] != "dg_incumbent_49k":
                assert r["steps"] < ref["steps"], "higher B/tok arm should take fewer steps for equal raw bytes"
