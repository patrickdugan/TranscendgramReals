"""Leaf-pruning + space-crossing multiword supertoken pass (Arm 4).

Matches Pleias' Baguettotron 2.0 + super recipe (Liu et al. 2025; Purason et al.)
while preserving exact vocabulary size V (e.g. 49,152), zero normalizer change,
and strict dev-only pruning counts (NEVER peeking at test holdout).

Also records the exact script/language distribution of every pruned leaf so we can
test whether pruning disproportionately deletes rare-script parity merges (Pleias
reported 1,889/2,000 pruned leaves were Greek!).
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re
from typing import Any

from tokenizers import Tokenizer


def _bytes_to_unicode() -> dict[str, int]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_INV_B2U = _bytes_to_unicode()


def decode_bpe_symbol(sym: str) -> str | None:
    try:
        return bytes(_INV_B2U[ch] for ch in sym).decode("utf-8")
    except Exception:
        return None


def classify_script(text: str | None) -> str:
    if text is None:
        return "partial_byte"
    counts: collections.Counter[str] = collections.Counter()
    for ch in text:
        o = ord(ch)
        if 0x0980 <= o <= 0x09FF:
            counts["Bengali"] += 1
        elif 0x0370 <= o <= 0x03FF or 0x1F00 <= o <= 0x1FFF:
            counts["Greek"] += 1
        elif 0x0900 <= o <= 0x097F:
            counts["Devanagari"] += 1
        elif 0x0600 <= o <= 0x06FF or 0x0750 <= o <= 0x077F:
            counts["Arabic"] += 1
        elif 0x0400 <= o <= 0x04FF:
            counts["Cyrillic"] += 1
        elif 0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF:
            counts["CJK"] += 1
        elif 0xAC00 <= o <= 0xD7AF:
            counts["Hangul"] += 1
        elif ("A" <= ch <= "Z") or ("a" <= ch <= "z") or (0x00C0 <= o <= 0x024F):
            counts["Latin"] += 1
    if not counts:
        return "other_punct_ws_digit"
    return counts.most_common(1)[0][0]


def _normalize_merges(raw_merges: list[Any]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for m in raw_merges:
        if isinstance(m, str):
            a, b = m.split(" ", 1)
            out.append((a, b))
        else:
            out.append((m[0], m[1]))
    return out


def _build_pretok_regex_for_super(max_words: int = 4) -> re.Pattern[str]:
    # Group up to `max_words` space-separated non-newline chunks without crossing \n / \r.
    return re.compile(r" ?[^\s]+(?: [^\s]+){0," + str(max_words - 1) + r"}")


def build_supertoken_tokenizer(
    base_tok_path: pathlib.Path,
    dev_jsonl_files: list[pathlib.Path],
    train_jsonl_files: list[pathlib.Path],
    out_tok_path: pathlib.Path,
    report_path: pathlib.Path,
    num_supertokens: int = 2000,
    max_words: int = 4,
    max_dev_docs_per_file: int = 2000,
    max_train_bytes_per_file: int = 1_500_000,
    super_regex_path: pathlib.Path | None = None,
) -> dict[str, Any]:
    raw = json.loads(base_tok_path.read_text(encoding="utf-8"))
    vocab: dict[str, int] = dict(raw["model"]["vocab"])
    target_vocab_size = len(vocab)
    merges = _normalize_merges(raw["model"]["merges"])
    added_contents = {t["content"] for t in raw.get("added_tokens", [])}
    added_ids = {int(t["id"]) for t in raw.get("added_tokens", [])}

    # 1. Identify BPE leaves: tokens never used as a LEFT or RIGHT parent in `merges`,
    #    and not single-byte base symbols, and not added special tokens.
    parents: set[str] = set()
    for a, b in merges:
        parents.add(a)
        parents.add(b)
    id_to_sym = {idx: sym for sym, idx in vocab.items()}

    candidate_leaves: list[str] = []
    for sym, idx in vocab.items():
        if idx in added_ids or sym in added_contents:
            continue
        if len(sym) == 1:
            continue
        if sym not in parents:
            candidate_leaves.append(sym)

    # 2. Count leaf token usages strictly on `dev` files (never test!).
    base_tok = Tokenizer.from_file(str(base_tok_path))
    usage: collections.Counter[str] = collections.Counter()
    dev_docs_scanned = 0
    for fp in dev_jsonl_files:
        for i, line in enumerate(fp.read_text(encoding="utf-8").splitlines()):
            if not line.strip() or i >= max_dev_docs_per_file:
                continue
            txt = json.loads(line)["text"]
            for tid in base_tok.encode(txt).ids:
                sym = id_to_sym.get(tid)
                if sym is not None:
                    usage[sym] += 1
            dev_docs_scanned += 1

    # Prune `num_supertokens` lowest-usage leaves (tie-break deterministically by reverse id -> latest merges first).
    candidate_leaves.sort(key=lambda s: (usage.get(s, 0), -vocab[s]))
    pruned = candidate_leaves[:num_supertokens]
    if len(pruned) < num_supertokens:
        raise RuntimeError(f"only {len(pruned)} prunable leaves available (< {num_supertokens})")
    pruned_set = set(pruned)

    pruned_by_script: collections.Counter[str] = collections.Counter()
    pruned_zero_usage = 0
    pruned_le5_usage = 0
    for sym in pruned:
        u = usage.get(sym, 0)
        if u == 0:
            pruned_zero_usage += 1
        if u <= 5:
            pruned_le5_usage += 1
        pruned_by_script[classify_script(decode_bpe_symbol(sym))] += 1

    # Remove pruned leaves from vocab & merges (since they are leaves, no other merge references them!).
    surviving_merges = [(a, b) for (a, b) in merges if (a + b) not in pruned_set]
    freed_ids = sorted(vocab[s] for s in pruned)
    for s in pruned:
        del vocab[s]

    # 3. Build a temporary pruned tokenizer JSON to encode `train` into surviving token sequences,
    #    then learn `num_supertokens` cross-space BPE merges (up to `max_words` words, never crossing \n/\r or specials).
    pruned_raw = json.loads(json.dumps(raw))
    pruned_raw["model"]["vocab"] = vocab
    pruned_raw["model"]["merges"] = [[a, b] for a, b in surviving_merges]
    pruned_tok = Tokenizer.from_str(json.dumps(pruned_raw))

    # Extract multi-word spans from train files (up to max_train_bytes_per_file per file).
    span_pat = _build_pretok_regex_for_super(max_words=max_words)
    # Represent each span as a tuple of base symbols (only spans with >= 2 tokens containing a space boundary 'Ġ'!).
    span_counts: collections.Counter[tuple[str, ...]] = collections.Counter()
    # Map ids -> sym for pruned_tok
    pid_to_sym = {idx: sym for sym, idx in vocab.items()}

    for fp in train_jsonl_files:
        used_bytes = 0
        for line in fp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            txt = json.loads(line)["text"]
            blen = len(txt.encode("utf-8"))
            if used_bytes >= max_train_bytes_per_file:
                break
            used_bytes += blen
            for seg in txt.splitlines():
                if not seg or " " not in seg:
                    continue
                for m in span_pat.finditer(seg):
                    chunk = m.group(0)
                    if " " not in chunk.lstrip(" "):
                        continue
                    # Encode chunk without special tokens.
                    ids = pruned_tok.encode(chunk, add_special_tokens=False).ids
                    if len(ids) < 2 or any(tid in added_ids for tid in ids):
                        continue
                    syms = tuple(pid_to_sym[tid] for tid in ids)
                    span_counts[syms] += 1

    # Keep only frequent multi-word spans to make Python greedy BPE super fast and deterministic.
    # Use top 120k spans by count.
    seqs: list[list[str]] = []
    seq_weights: list[int] = []
    for syms, cnt in span_counts.most_common(120_000):
        if cnt >= 2:
            seqs.append(list(syms))
            seq_weights.append(cnt)

    # Incremental pair counting with lazy max-heap (only accept merges that contain 'Ġ' across a word boundary!).
    import heapq

    pair_counts: collections.Counter[tuple[str, str]] = collections.Counter()
    pair_seqs: dict[tuple[str, str], set[int]] = collections.defaultdict(set)
    for si, seq in enumerate(seqs):
        w = seq_weights[si]
        for j in range(len(seq) - 1):
            p = (seq[j], seq[j + 1])
            pair_counts[p] += w
            pair_seqs[p].add(si)

    def _is_valid_super(a: str, b: str) -> bool:
        ab = a + b
        if ab in vocab or ab in added_contents:
            return False
        # Must cross a space boundary (internal 'Ġ' after char 0) and not contain newlines.
        if "Ġ" not in ab[1:] or "Ċ" in ab or "č" in ab:
            return False
        # Never produce invalid UTF-8 in supertoken merges.
        dec = decode_bpe_symbol(ab)
        if dec is None:
            return False
        # Respect max_words (at most max_words - 1 internal spaces).
        if dec.strip(" ").count(" ") >= max_words:
            return False
        return True

    heap: list[tuple[int, str, str]] = []
    for (a, b), c in pair_counts.items():
        if c >= 2 and _is_valid_super(a, b):
            heapq.heappush(heap, (-c, a, b))

    super_merges: list[tuple[str, str]] = []
    added_by_script: collections.Counter[str] = collections.Counter()

    while len(super_merges) < num_supertokens and heap:
        neg_c, a, b = heapq.heappop(heap)
        c = -neg_c
        cur_c = pair_counts.get((a, b), 0)
        if cur_c != c or cur_c < 2:
            continue
        if not _is_valid_super(a, b):
            continue
        ab = a + b
        super_merges.append((a, b))
        fid = freed_ids[len(super_merges) - 1]
        vocab[ab] = fid
        added_by_script[classify_script(decode_bpe_symbol(ab))] += 1

        affected = list(pair_seqs.pop((a, b), set()))
        pair_counts.pop((a, b), None)
        changed: set[tuple[str, str]] = set()
        for si in affected:
            seq = seqs[si]
            w = seq_weights[si]
            # Remove old pair counts for this seq.
            if not any(seq[j] == a and seq[j + 1] == b for j in range(len(seq) - 1)):
                continue
            for j in range(len(seq) - 1):
                op = (seq[j], seq[j + 1])
                if op != (a, b):
                    pair_counts[op] -= w
                    if pair_counts[op] <= 0:
                        pair_counts.pop(op, None)
                    changed.add(op)
            # Merge greedily left-to-right.
            new_seq: list[str] = []
            j = 0
            L = len(seq)
            while j < L:
                if j + 1 < L and seq[j] == a and seq[j + 1] == b:
                    new_seq.append(ab)
                    j += 2
                else:
                    new_seq.append(seq[j])
                    j += 1
            seqs[si] = new_seq
            for j in range(len(new_seq) - 1):
                np = (new_seq[j], new_seq[j + 1])
                pair_counts[np] += w
                pair_seqs[np].add(si)
                changed.add(np)
        for pa, pb in changed:
            nc = pair_counts.get((pa, pb), 0)
            if nc >= 2 and _is_valid_super(pa, pb):
                heapq.heappush(heap, (-nc, pa, pb))

    if len(super_merges) < num_supertokens:
        raise RuntimeError(f"only learned {len(super_merges)} supertokens (< {num_supertokens})")

    final_raw = json.loads(json.dumps(raw))
    # NOTE: Install the space-allowing pre-tokenizer regex so HF `tokenizers` actually
    # feeds multi-word same-script spans to BPE so the 2,000 supertokens can fire!
    if super_regex_path is not None:
        super_rx = super_regex_path.read_text(encoding="utf-8")
        final_raw["pre_tokenizer"] = {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": super_rx},
                    "behavior": "Isolated",
                    "invert": False,
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": False,
                    "trim_offsets": True,
                    "use_regex": False,
                },
            ],
        }
    # Sort vocab by ID cleanly.
    final_raw["model"]["vocab"] = dict(sorted(vocab.items(), key=lambda kv: kv[1]))
    final_raw["model"]["merges"] = [[a, b] for a, b in (surviving_merges + super_merges)]
    assert len(final_raw["model"]["vocab"]) == target_vocab_size

    out_tok_path.parent.mkdir(parents=True, exist_ok=True)
    out_tok_path.write_text(json.dumps(final_raw, ensure_ascii=False), encoding="utf-8")
    # Verify HF tokenizers loads it cleanly!
    loaded = Tokenizer.from_file(str(out_tok_path))
    assert loaded.get_vocab_size() == target_vocab_size

    # Verify how many of the newly added supertokens actually fire on dev docs.
    super_set = {vocab[a + b] for a, b in super_merges}
    fired_ids: set[int] = set()
    for fp in dev_jsonl_files[:4]:
        for i, line in enumerate(fp.read_text(encoding="utf-8").splitlines()):
            if not line.strip() or i >= 200:
                continue
            for tid in loaded.encode(json.loads(line)["text"], add_special_tokens=False).ids:
                if tid in super_set:
                    fired_ids.add(tid)

    report = {
        "target_vocab_size": target_vocab_size,
        "candidate_leaves": len(candidate_leaves),
        "dev_docs_scanned": dev_docs_scanned,
        "pruned_count": len(pruned),
        "pruned_zero_usage_on_dev": pruned_zero_usage,
        "pruned_le5_usage_on_dev": pruned_le5_usage,
        "pruned_by_script": dict(pruned_by_script.most_common()),
        "added_supertokens": len(super_merges),
        "added_by_script": dict(added_by_script.most_common()),
        "supertokens_fired_on_dev_sample": len(fired_ids),
        "super_regex_installed": super_regex_path is not None,
        "sample_pruned_leaves": [decode_bpe_symbol(s) for s in pruned[:20]],
        "sample_added_supertokens": [decode_bpe_symbol(a + b) for a, b in super_merges[:25]],
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-tok", required=True)
    ap.add_argument("--corpus-root", required=True)
    ap.add_argument("--out-tok", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--num-supertokens", type=int, default=2000)
    ap.add_argument("--super-regex-file", default="")
    args = ap.parse_args()

    root = pathlib.Path(args.corpus_root)
    dev_files = sorted((root / "dev_flores").glob("*.jsonl")) + sorted((root / "dev_tech").glob("*.jsonl"))
    # Include all languages + tech domains for supertoken discovery!
    train_files = sorted(
        p for p in (root / "train").glob("*.jsonl") if p.name != "en_plus_tech.jsonl"
    )
    rep = build_supertoken_tokenizer(
        base_tok_path=pathlib.Path(args.base_tok),
        dev_jsonl_files=dev_files,
        train_jsonl_files=train_files,
        out_tok_path=pathlib.Path(args.out_tok),
        report_path=pathlib.Path(args.report),
        num_supertokens=args.num_supertokens,
        super_regex_path=pathlib.Path(args.super_regex_file) if args.super_regex_file else None,
    )
    print(f"Built supertoken tokenizer: pruned {rep['pruned_count']} leaves, added {rep['added_supertokens']} supertokens.")
    print("Pruned by script:", rep["pruned_by_script"])
    print("Added by script:", rep["added_by_script"])


if __name__ == "__main__":
    main()
