"""Evaluate tokenizer tournament arms on strictly held-out test splits.

Metrics:
- bytes/token per language (FLORES-200 devtest + wiki_test) and per tech domain
  (code, json, tool_traces, math_latex, annotation_traces)
- Cross-lingual disparity on parallel FLORES-200 devtest (1,012 sentences x 11 langs):
  spread_all_11 (max/min including EN, BN, TL), spread_non_en_10, Gini coefficient,
  premium vs EN for every language (explicitly BN, TL, EL, HI, ZH, AR, ...)
- Annotation / tool-call overhead (tokens/doc on tool_traces & annotation_traces,
  plus marker token counts and literal-text hijacking check)
- Embedding utilization & Pleias junk-token rate (< 10 uses AND < 1% of substring occurrences)
  computed on held-out test text, plus per-script vocab share
- Exact reversibility: decode(encode(s)) == s across ALL held-out docs + stress suite
  (NFD, emoji ZWJ, control bytes 0x04/0x1d, CRLF, LaTeX, SYNTH markers)
- Right-grouped 3-digit F1 (Pleias metric) and newline-mixing token count.
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re
from typing import Any

from tokenizers import Tokenizer

from .supertokens import classify_script, decode_bpe_symbol

LANGS = ["en", "bn", "tl", "fr", "de", "es", "el", "ru", "hi", "ar", "zh"]
TECH_DOMAINS = ["code", "json", "tool_traces", "math_latex", "annotation_traces"]
MARKERS = [
    "<|im_start|>",
    "<|im_end|>",
    "<think>",
    "</think>",
    "├─",
    "└─",
    "source_1",
    "<ref",
    "</ref>",
    "→",
    "⟨H≈0.5⟩",
]


def _read_texts(path: pathlib.Path) -> list[str]:
    return [json.loads(l)["text"] for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _gini(vals: list[float]) -> float:
    if not vals:
        return 0.0
    xs = sorted(vals)
    n = len(xs)
    total = sum(xs)
    if total == 0:
        return 0.0
    num = sum((2 * (i + 1) - n - 1) * x for i, x in enumerate(xs))
    return num / (n * total)


def _digit_right3_f1(tok: Tokenizer, texts: list[str]) -> float:
    """F1 comparing tokenizer number-piece boundaries to 3-digit groups from right."""
    pat = re.compile(r"\d{4,}")
    tp = fp = fn = 0
    for txt in texts:
        for m in pat.finditer(txt):
            s = m.group(0)
            L = len(s)
            # Expected split offsets from right in groups of 3.
            gold = {i for i in range(L - 3, 0, -3)}
            # Actual token boundaries strictly inside s.
            enc = tok.encode(s, add_special_tokens=False)
            pred: set[int] = set()
            pos = 0
            for t_str in enc.tokens:
                dec = decode_bpe_symbol(t_str) or ""
                pos += len(dec)
                if 0 < pos < L:
                    pred.add(pos)
            tp += len(gold & pred)
            fp += len(pred - gold)
            fn += len(gold - pred)
    denom = 2 * tp + fp + fn
    return (2.0 * tp / denom) if denom else 1.0


def _build_exact_sub_index(big_text: str) -> tuple[collections.Counter[str], collections.Counter[str], dict[str, list[int]]]:
    """Build exact substring lookup index for fast Pleias junk-token checks.

    - c2: exact counts of length-2 substrings
    - c3: exact counts of length-3 substrings
    - p4: start positions of length-4 substrings (used for length >= 4 with early exit)
    """
    n = len(big_text)
    c2: collections.Counter[str] = collections.Counter()
    c3: collections.Counter[str] = collections.Counter()
    p4: dict[str, list[int]] = collections.defaultdict(list)
    for i in range(n - 1):
        c2[big_text[i : i + 2]] += 1
    for i in range(n - 2):
        c3[big_text[i : i + 3]] += 1
    for i in range(n - 3):
        p4[big_text[i : i + 4]].append(i)
    return c2, c3, p4


def _count_occurrences_exceeds(
    big_text: str,
    dec: str,
    threshold: int,
    c2: collections.Counter[str],
    c3: collections.Counter[str],
    p4: dict[str, list[int]],
) -> bool:
    """Return True iff non-overlapping occurrences of `dec` in `big_text` > `threshold`."""
    L = len(dec)
    if L == 2:
        return c2.get(dec, 0) > threshold
    if L == 3:
        return c3.get(dec, 0) > threshold
    if L >= 4:
        pos = p4.get(dec[:4])
        if not pos or len(pos) <= threshold:
            return False
        hits = 0
        last_end = -1
        for i in pos:
            if i < last_end:
                continue
            if big_text[i : i + L] == dec:
                hits += 1
                last_end = i + L
                if hits > threshold:
                    return True
        return False
    return False


def evaluate_arm(
    name: str,
    tok_path: pathlib.Path,
    corpus_root: pathlib.Path,
    sub_index: tuple[str, collections.Counter[str], collections.Counter[str], dict[str, list[int]]] | None = None,
) -> dict[str, Any]:
    tok = Tokenizer.from_file(str(tok_path))
    raw = json.loads(tok_path.read_text(encoding="utf-8"))
    vocab: dict[str, int] = raw["model"]["vocab"]
    added_contents = {t["content"] for t in raw.get("added_tokens", [])}
    id_to_sym = {idx: sym for sym, idx in vocab.items()}
    vsize = tok.get_vocab_size()
    normalizer = raw.get("normalizer")

    # 1. Script composition & newline-mixing audit on vocab.
    script_counts: collections.Counter[str] = collections.Counter()
    nl_mixed = 0
    multi_space_tokens = 0
    for sym in vocab:
        if sym in added_contents:
            continue
        dec = decode_bpe_symbol(sym)
        script_counts[classify_script(dec)] += 1
        if dec is not None and len(dec) > 1 and ("\n" in dec or "\r" in dec):
            # Only flag tokens that mix newline with non-newline chars.
            if any(ch not in ("\n", "\r") for ch in dec):
                nl_mixed += 1
        if dec is not None and " " in dec[1:] and dec.strip() != "":
            multi_space_tokens += 1

    # 2. FLORES-200 devtest (parallel 1,012 sentences x 11 languages).
    flores_tok_per_sent: dict[str, float] = {}
    flores_bpt: dict[str, float] = {}
    flores_total_toks: dict[str, int] = {}
    rev_pass = 0
    rev_total = 0
    rev_fail_samples: list[dict[str, str]] = []
    unk_id = vocab.get("<unk>", vocab.get("[UNK]"))
    unk_total = 0
    usage: collections.Counter[int] = collections.Counter()
    all_eval_concat_parts: list[str] = []

    for lg in LANGS:
        sents = _read_texts(corpus_root / "test_flores" / f"{lg}.jsonl")
        t_sum = 0
        b_sum = 0
        for s in sents:
            ids = tok.encode(s, add_special_tokens=False).ids
            t_sum += len(ids)
            b_sum += len(s.encode("utf-8"))
            usage.update(ids)
            if unk_id is not None:
                unk_total += sum(1 for tid in ids if tid == unk_id)
            dec = tok.decode(ids, skip_special_tokens=False)
            rev_total += 1
            if dec == s:
                rev_pass += 1
            elif len(rev_fail_samples) < 5:
                rev_fail_samples.append({"split": f"flores:{lg}", "orig": s[:80], "dec": dec[:80]})
        flores_total_toks[lg] = t_sum
        flores_tok_per_sent[lg] = round(t_sum / len(sents), 3)
        flores_bpt[lg] = round(b_sum / max(1, t_sum), 4)
        all_eval_concat_parts.append("\n".join(sents))

    en_tps = flores_tok_per_sent["en"]
    premium_vs_en = {lg: round(flores_tok_per_sent[lg] / en_tps, 4) for lg in LANGS}
    all_vals = [flores_tok_per_sent[lg] for lg in LANGS]
    non_en_vals = [flores_tok_per_sent[lg] for lg in LANGS if lg != "en"]
    spread_all_11 = round(max(all_vals) / min(all_vals), 4)
    spread_non_en_10 = round(max(non_en_vals) / min(non_en_vals), 4)
    gini_all_11 = round(_gini(all_vals), 4)
    gini_non_en_10 = round(_gini(non_en_vals), 4)

    # 3. Held-out Wikipedia test (for bytes/token + utilization).
    wiki_bpt: dict[str, float] = {}
    wiki_bytes_sum = 0
    wiki_toks_sum = 0
    for lg in LANGS:
        docs = _read_texts(corpus_root / "test_wiki" / f"{lg}.jsonl")
        t_sum = 0
        b_sum = 0
        for s in docs:
            ids = tok.encode(s, add_special_tokens=False).ids
            t_sum += len(ids)
            b_sum += len(s.encode("utf-8"))
            usage.update(ids)
            rev_total += 1
            if tok.decode(ids, skip_special_tokens=False) == s:
                rev_pass += 1
            elif len(rev_fail_samples) < 8:
                rev_fail_samples.append({"split": f"wiki:{lg}", "orig": s[:80], "dec": tok.decode(ids, skip_special_tokens=False)[:80]})
        wiki_bpt[lg] = round(b_sum / max(1, t_sum), 4)
        wiki_bytes_sum += b_sum
        wiki_toks_sum += t_sum
        all_eval_concat_parts.append("\n".join(docs))

    # 4. Technical domains (code, json, tool_traces, math_latex, annotation_traces).
    tech_bpt: dict[str, float] = {}
    tech_tok_per_doc: dict[str, float] = {}
    tech_bytes_sum = 0
    tech_toks_sum = 0
    for dom in TECH_DOMAINS:
        docs = _read_texts(corpus_root / "test_tech" / f"{dom}.jsonl")
        t_sum = 0
        b_sum = 0
        for s in docs:
            ids = tok.encode(s, add_special_tokens=False).ids
            t_sum += len(ids)
            b_sum += len(s.encode("utf-8"))
            usage.update(ids)
            rev_total += 1
            if tok.decode(ids, skip_special_tokens=False) == s:
                rev_pass += 1
            elif len(rev_fail_samples) < 12:
                rev_fail_samples.append({"split": f"tech:{dom}", "orig": s[:80], "dec": tok.decode(ids, skip_special_tokens=False)[:80]})
        tech_bpt[dom] = round(b_sum / max(1, t_sum), 4)
        tech_tok_per_doc[dom] = round(t_sum / max(1, len(docs)), 2)
        tech_bytes_sum += b_sum
        tech_toks_sum += t_sum
        all_eval_concat_parts.append("\n".join(docs))

    # 5. Reversibility stress suite + marker counts.
    stress_rows = [
        json.loads(l)
        for l in (corpus_root / "test_tech" / "reversibility_stress.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    stress_pass = 0
    stress_fails: list[dict[str, str]] = []
    for sr in stress_rows:
        s = sr["text"]
        ids = tok.encode(s, add_special_tokens=False).ids
        dec = tok.decode(ids, skip_special_tokens=False)
        if dec == s:
            stress_pass += 1
        else:
            stress_fails.append({"category": sr["category"], "orig": repr(s), "dec": repr(dec)})
    marker_costs = {m: len(tok.encode(m, add_special_tokens=False).ids) for m in MARKERS}

    # Literal marker hijacking check: does `source_1` inside plain JSON produce a non-BPE added token?
    spoof_probe = 'x = {"source_1": "a → b", "tag": "<ref id=1></ref>"}'
    spoof_enc = tok.encode(spoof_probe, add_special_tokens=False)
    spoof_added_hits = [t for t in spoof_enc.tokens if t in added_contents]

    # 6. Digit right-3 F1 (on English wiki + stress numbers).
    en_wiki_docs = _read_texts(corpus_root / "test_wiki" / "en.jsonl")
    digit_f1 = round(_digit_right3_f1(tok, en_wiki_docs + [sr["text"] for sr in stress_rows if sr["category"] == "numbers_thousands"]), 4)

    # 7. Embedding utilization & Pleias junk-token rate on held-out eval corpus.
    #    Junk: used < 10 times AND used in < 1% of places where its decoded string occurs (i.e. occ > 100 * u).
    if sub_index is not None:
        big_text, c2, c3, p4 = sub_index
    else:
        big_text = "\n".join(all_eval_concat_parts)
        c2, c3, p4 = _build_exact_sub_index(big_text)
    zero_use = 0
    lt10_use = 0
    junk_count = 0
    non_added_ids = [idx for sym, idx in vocab.items() if sym not in added_contents]
    for tid in non_added_ids:
        u = usage.get(tid, 0)
        if u == 0:
            zero_use += 1
        if u < 10:
            lt10_use += 1
            sym = id_to_sym[tid]
            dec = decode_bpe_symbol(sym)
            if dec and len(dec) >= 2:
                # Strict check: u / occ < 0.01  <=>  occ > 100 * u (and occ >= 1).
                if _count_occurrences_exceeds(big_text, dec, 100 * u, c2, c3, p4):
                    junk_count += 1

    # Also test Bengali/Tagalog FLORES+ devtest raw UTF-8 partial-byte rate.
    bn_toks_partial = 0
    bn_toks_total = 0
    for s in _read_texts(corpus_root / "test_flores" / "bn.jsonl"):
        enc = tok.encode(s, add_special_tokens=False)
        bn_toks_total += len(enc.ids)
        for ts in enc.tokens:
            if decode_bpe_symbol(ts) is None:
                bn_toks_partial += 1

    # Check overall weighted bytes/token across wiki_test + tech_test.
    overall_bpt = round((wiki_bytes_sum + tech_bytes_sum) / max(1, wiki_toks_sum + tech_toks_sum), 4)
    # Parameter cost at Aleph width 2,048 (tied embedding/readout).
    emb_params_d2048 = vsize * 2048

    return {
        "arm": name,
        "vocab_size": vsize,
        "added_tokens": len(added_contents),
        "normalizer": normalizer,
        "emb_params_tied_d2048": emb_params_d2048,
        "emb_share_of_1b_d2048": round(emb_params_d2048 / 1e9, 4),
        "overall_wiki_plus_tech_bpt": overall_bpt,
        "flores_devtest": {
            "tokens_per_sentence": flores_tok_per_sent,
            "bytes_per_token": flores_bpt,
            "mean_tps_all_11": round(sum(all_vals) / len(all_vals), 3),
            "premium_vs_en": premium_vs_en,
            "spread_all_11": spread_all_11,
            "spread_non_en_10": spread_non_en_10,
            "gini_all_11": gini_all_11,
            "gini_non_en_10": gini_non_en_10,
            "bn_partial_byte_tok_frac": round(bn_toks_partial / max(1, bn_toks_total), 4),
        },
        "wiki_test_bpt": wiki_bpt,
        "tech_test_bpt": tech_bpt,
        "tech_test_tokens_per_doc": tech_tok_per_doc,
        "marker_token_costs": marker_costs,
        "spoof_probe_added_hits": spoof_added_hits,
        "digit_right3_f1": digit_f1,
        "vocab_newline_mixed_tokens": nl_mixed,
        "vocab_internal_space_tokens": multi_space_tokens,
        "vocab_by_script": dict(script_counts.most_common()),
        "utilization_on_holdout": {
            "non_added_vocab": len(non_added_ids),
            "zero_use_count": zero_use,
            "zero_use_frac": round(zero_use / max(1, len(non_added_ids)), 4),
            "lt10_use_count": lt10_use,
            "lt10_use_frac": round(lt10_use / max(1, len(non_added_ids)), 4),
            "pleias_junk_count": junk_count,
            "pleias_junk_frac": round(junk_count / max(1, len(non_added_ids)), 4),
        },
        "reversibility": {
            "docs_passed": rev_pass,
            "docs_total": rev_total,
            "docs_exact_rate": round(rev_pass / max(1, rev_total), 6),
            "unk_tokens_flores": unk_total,
            "sample_doc_fails": rev_fail_samples,
            "stress_passed": stress_pass,
            "stress_total": len(stress_rows),
            "stress_fails": stress_fails,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus-root", required=True)
    ap.add_argument("--arm", action="append", required=True, help="name=path_to_tokenizer.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    corpus_root = pathlib.Path(args.corpus_root)
    # Build exact substring index once across the exact same held-out corpus used in evaluate_arm.
    all_parts: list[str] = []
    for lg in LANGS:
        all_parts.append("\n".join(_read_texts(corpus_root / "test_flores" / f"{lg}.jsonl")))
    for lg in LANGS:
        all_parts.append("\n".join(_read_texts(corpus_root / "test_wiki" / f"{lg}.jsonl")))
    for dom in TECH_DOMAINS:
        all_parts.append("\n".join(_read_texts(corpus_root / "test_tech" / f"{dom}.jsonl")))
    big_text = "\n".join(all_parts)
    print(f"Building exact 2/3/4-char substring index over {len(big_text):,} chars...", flush=True)
    c2, c3, p4 = _build_exact_sub_index(big_text)
    sub_idx = (big_text, c2, c3, p4)

    results = []
    for spec in args.arm:
        name, path_str = spec.split("=", 1)
        print(f"Evaluating {name} ...", flush=True)
        res = evaluate_arm(name, pathlib.Path(path_str), corpus_root, sub_index=sub_idx)
        results.append(res)
        print(
            f"  bpt={res['overall_wiki_plus_tech_bpt']} spread11={res['flores_devtest']['spread_all_11']} "
            f"spread10={res['flores_devtest']['spread_non_en_10']} bn={res['flores_devtest']['premium_vs_en']['bn']}x "
            f"tl={res['flores_devtest']['premium_vs_en']['tl']}x rev={res['reversibility']['docs_passed']}/{res['reversibility']['docs_total']} "
            f"stress={res['reversibility']['stress_passed']}/{res['reversibility']['stress_total']}",
            flush=True,
        )
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"arms": results}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
