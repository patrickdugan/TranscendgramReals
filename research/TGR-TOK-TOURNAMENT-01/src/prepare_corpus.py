"""Prepare rights-clean, strictly split multilingual + code/JSON/trace/math corpus.

Splits (zero overlap by deterministic source/article/doc hash):
- train/      : 11 Wikipedia langs (en, bn, tl, fr, de, es, el, ru, hi, ar, zh)
                + code (the-stack-smol-xs), json & tool_traces (hermes-function-calling-v1),
                + math_latex (open-web-math). Every row has {"source": ..., "text": ...}.
- dev_flores/ : Official FLORES-200 `dev` (997 parallel sentences x 11 languages).
                Used ONLY by pafast's parity chooser and Arm 4 leaf pruning.
- dev_tech/   : Disjoint dev slices of code/json/tool_traces/math_latex for Arm 4 leaf pruning.
- test_flores/: Official FLORES-200 `devtest` (1,012 parallel sentences x 11 languages).
                STRICTLY HELD OUT (never seen by training or leaf pruning).
- test_tech/  : Disjoint test slices of code/json/tool_traces/math_latex + wiki_test + stress suite.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import random
import urllib.parse
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem, hf_hub_download, list_repo_files

LANG_SPECS = {
    "en": ("en", "eng_Latn"),
    "bn": ("bn", "ben_Beng"),
    "tl": ("tl", "tgl_Latn"),
    "fr": ("fr", "fra_Latn"),
    "de": ("de", "deu_Latn"),
    "es": ("es", "spa_Latn"),
    "el": ("el", "ell_Grek"),
    "ru": ("ru", "rus_Cyrl"),
    "hi": ("hi", "hin_Deva"),
    "ar": ("ar", "arb_Arab"),
    "zh": ("zh", "zho_Hans"),
}


def _bucket(key: str) -> str:
    h = int(hashlib.blake2b(key.encode("utf-8"), digest_size=4).hexdigest(), 16) % 100
    if h < 8:
        return "dev"
    if h < 18:
        return "test"
    return "train"


def _write_jsonl(path: pathlib.Path, rows: list[dict[str, str]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n_bytes = 0
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            n_bytes += len(r["text"].encode("utf-8"))
    return n_bytes


def _fetch_wiki_lang(
    fs: HfFileSystem,
    code: str,
    train_budget: int,
    dev_budget: int,
    test_budget: int,
) -> tuple[list[dict], list[dict], list[dict], str]:
    prefix = f"20231101.{code}/"
    files = sorted(
        f
        for f in list_repo_files("wikimedia/wikipedia", repo_type="dataset")
        if f.startswith(prefix) and f.endswith(".parquet")
    )
    if not files:
        raise RuntimeError(f"no wikipedia parquet files for {code}")
    tr: list[dict] = []
    dv: list[dict] = []
    te: list[dict] = []
    b_tr = b_dv = b_te = 0
    for fn in files:
        with fs.open(f"datasets/wikimedia/wikipedia/{fn}", "rb") as fh:
            pf = pq.ParquetFile(fh)
            for batch in pf.iter_batches(columns=["id", "title", "text"], batch_size=256):
                ids = batch.column("id").to_pylist()
                texts = batch.column("text").to_pylist()
                for rid, text in zip(ids, texts):
                    if not text or len(text) < 40:
                        continue
                    key = f"wiki:{code}:{rid}"
                    bkt = _bucket(key)
                    rec = {"source": key, "text": text}
                    blen = len(text.encode("utf-8"))
                    if bkt == "train" and b_tr < train_budget:
                        tr.append(rec)
                        b_tr += blen
                    elif bkt == "dev" and b_dv < dev_budget:
                        dv.append(rec)
                        b_dv += blen
                    elif bkt == "test" and b_te < test_budget:
                        te.append(rec)
                        b_te += blen
                    if b_tr >= train_budget and b_dv >= dev_budget and b_te >= test_budget:
                        return tr, dv, te, fn
    return tr, dv, te, files[-1]


def _fetch_code(train_budget: int, dev_budget: int, test_budget: int) -> tuple[list, list, list, list[str]]:
    langs = ["python", "rust", "javascript", "typescript"]
    per_tr = train_budget // len(langs)
    per_dv = dev_budget // len(langs)
    per_te = test_budget // len(langs)
    tr: list[dict] = []
    dv: list[dict] = []
    te: list[dict] = []
    used_files: list[str] = []
    for lg in langs:
        fn = f"data/{lg}/data.json"
        used_files.append(f"bigcode/the-stack-smol-xs/{fn}")
        local = pathlib.Path(hf_hub_download("bigcode/the-stack-smol-xs", fn, repo_type="dataset"))
        b_tr = b_dv = b_te = 0
        with local.open("r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                if not line.strip():
                    continue
                obj = json.loads(line)
                content = obj.get("content", "")
                if not content or len(content) < 40:
                    continue
                # Truncate very large single files so no single file hogs the slice.
                if len(content) > 12000:
                    content = content[:12000]
                repo = obj.get("max_stars_repo_name") or obj.get("repository_name") or f"{lg}_{idx}"
                src = f"code:{lg}:{repo}"
                bkt = _bucket(src)
                rec = {"source": src, "text": content}
                blen = len(content.encode("utf-8"))
                if bkt == "train" and b_tr < per_tr:
                    tr.append(rec)
                    b_tr += blen
                elif bkt == "dev" and b_dv < per_dv:
                    dv.append(rec)
                    b_dv += blen
                elif bkt == "test" and b_te < per_te:
                    te.append(rec)
                    b_te += blen
                if b_tr >= per_tr and b_dv >= per_dv and b_te >= per_te:
                    break
    return tr, dv, te, used_files


def _format_hermes_conv(convs: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for turn in convs:
        role = turn.get("from", "user")
        if role == "human":
            role = "user"
        elif role == "gpt":
            role = "assistant"
        val = str(turn.get("value", ""))
        parts.append(f"<|im_start|>{role}\n{val}<|im_end|>")
    return "\n".join(parts)


def _fetch_hermes(
    filename: str,
    tag: str,
    train_budget: int,
    dev_budget: int,
    test_budget: int,
) -> tuple[list, list, list]:
    local = pathlib.Path(
        hf_hub_download("NousResearch/hermes-function-calling-v1", filename, repo_type="dataset")
    )
    data = json.loads(local.read_text(encoding="utf-8"))
    tr: list[dict] = []
    dv: list[dict] = []
    te: list[dict] = []
    b_tr = b_dv = b_te = 0
    for idx, item in enumerate(data):
        convs = item.get("conversations", [])
        if not convs:
            continue
        text = _format_hermes_conv(convs)
        src = f"{tag}:{item.get('category', 'general')}:{idx // 5}"
        bkt = _bucket(f"{tag}:{idx}")
        rec = {"source": src, "text": text}
        blen = len(text.encode("utf-8"))
        if bkt == "train" and b_tr < train_budget:
            tr.append(rec)
            b_tr += blen
        elif bkt == "dev" and b_dv < dev_budget:
            dv.append(rec)
            b_dv += blen
        elif bkt == "test" and b_te < test_budget:
            te.append(rec)
            b_te += blen
        if b_tr >= train_budget and b_dv >= dev_budget and b_te >= test_budget:
            break
    return tr, dv, te


def _fetch_math(
    fs: HfFileSystem,
    train_budget: int,
    dev_budget: int,
    test_budget: int,
) -> tuple[list, list, list, str]:
    fn = "data/train-00000-of-00114-5a023365406cb9c4.parquet"
    tr: list[dict] = []
    dv: list[dict] = []
    te: list[dict] = []
    b_tr = b_dv = b_te = 0
    with fs.open(f"datasets/open-web-math/open-web-math/{fn}", "rb") as fh:
        pf = pq.ParquetFile(fh)
        for batch in pf.iter_batches(columns=["url", "text"], batch_size=256):
            urls = batch.column("url").to_pylist()
            texts = batch.column("text").to_pylist()
            for url, text in zip(urls, texts):
                if not text or len(text) < 80:
                    continue
                if len(text) > 12000:
                    text = text[:12000]
                dom = urllib.parse.urlparse(url or "").netloc or "unknown"
                src = f"math:{dom}"
                bkt = _bucket(f"math:{url}:{len(text)}")
                rec = {"source": src, "text": text}
                blen = len(text.encode("utf-8"))
                if bkt == "train" and b_tr < train_budget:
                    tr.append(rec)
                    b_tr += blen
                elif bkt == "dev" and b_dv < dev_budget:
                    dv.append(rec)
                    b_dv += blen
                elif bkt == "test" and b_te < test_budget:
                    te.append(rec)
                    b_te += blen
                if b_tr >= train_budget and b_dv >= dev_budget and b_te >= test_budget:
                    return tr, dv, te, fn
    return tr, dv, te, fn


def _build_stress_suite() -> list[dict[str, str]]:
    """Benign edge-case reversibility, digit-grouping, and annotation-spoofing tests."""
    return [
        {"category": "script_bn", "text": "বাংলাদেশের রাজধানী ঢাকা। ক্ষ, জ্ঞ, শ্র, এবং যুক্তাক্ষর পরীক্ষামূলক বাক্য ২০২৬।"},
        {"category": "script_tl", "text": "Ang Maynila ay ang kabisera ng Pilipinas. Nag-aral siya sa unibersidad noong 2026."},
        {"category": "script_el", "text": "Η Αθήνα είναι η πρωτεύουσα της Ελλάδας. Πληθυσμός: 1,234,567."},
        {"category": "script_hi", "text": "नई दिल्ली भारत की राजधानी है। यह 1,234,567 और 2026 का परीक्षण है।"},
        {"category": "script_ar", "text": "القاهرة عاصمة مصر. الْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ 2026."},
        {"category": "script_zh", "text": "北京是中华人民共和国的首都。2026年12月25日测试。"},
        {"category": "script_ru", "text": "Москва — столица России. 1234567 и 2026."},
        {"category": "script_ko", "text": "서울은 한국의 수도이다. 2026년 테스트입니다."},
        {"category": "nfd_vs_nfc", "text": "cafe\u0301 re\u0301sume\u0301 na\u00efve \u0915\u093c \u064a\u0654"},
        {"category": "emoji_zwj", "text": "Family: 👨\u200d👩\u200d👧\u200d👦 Tech: 👩🏽\u200d💻 Flags: 🇵🇭 🇧🇩 🇺🇸 🚀"},
        {"category": "ctrl_bytes_dg_missing", "text": "eot:\x04 ack:\x06 dc3:\x13 dc4:\x14 syn:\x16 gs:\x1d end"},
        {"category": "whitespace_crlf", "text": "line1\r\nline2  \n\n\n\tindented(x)\n    return 0\r\n"},
        {"category": "latex_math", "text": r"\nabla f(x) \neq \theta, \quad \tfrac{1}{2}\sum_{i=1}^{100} x_i \right\rangle"},
        {"category": "numbers_thousands", "text": "Values: 572, 1234567, 2026, 3.1415926535, 1000000, 99999999."},
        {"category": "synth_marker_literal", "text": "dict['source_1'] = '<ref id=1>a → b</ref> ?maybe? ⟨H≈0.5⟩ ✓ ☐ ☑'"},
        {"category": "reasoning_trace", "text": "<|im_start|>assistant\n<think>\n├─ Step 1: check 1,234 + 567\n└─ Result: 1,801\n</think>\n1,801<|im_end|>\n"},
        {"category": "tool_call_json", "text": '{"tool":"search","arguments":{"query":"Bengali & Tagalog BPE","top_k":5}}\n'},
        {"category": "turkish_apostrophe", "text": "Ankara'da ve İstanbul'un 2026'daki verileri."},
    ]


def _build_synthetic_annotations(count: int = 300, seed: int = 20261225) -> list[dict[str, str]]:
    """Disjoint benign reasoning/annotation traces (for measuring marker overhead)."""
    rng = random.Random(seed)
    verbs = ["verify", "compare", "normalize", "count", "parse", "compute", "check", "summarize"]
    nouns = ["field", "token", "byte", "count", "schema", "record", "matrix", "clause"]
    out: list[dict[str, str]] = []
    for i in range(count):
        v1, v2 = rng.sample(verbs, 2)
        n1, n2 = rng.sample(nouns, 2)
        a = rng.randint(100, 99999)
        b = rng.randint(10, 9999)
        txt = (
            f"<|im_start|>user\nPlease {v1} the {n1} ({a}) and {v2} {n2} ({b}).<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n"
            f"├─ Input {n1}: {a}\n"
            f"├─ Input {n2}: {b}\n"
            f"├─ Check: {a} + {b} = {a + b}\n"
            f"└─ Emit JSON payload\n"
            f"</think>\n"
            f'{{"status":"ok","{n1}":{a},"{n2}":{b},"sum":{a + b}}}<|im_end|>\n'
        )
        out.append({"source": f"ann:{i}", "text": txt})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--flores-dir", required=True, help="Path to extracted flores200_dataset")
    ap.add_argument("--out", required=True, help="Output corpus root directory")
    ap.add_argument("--mb-per-lang", type=float, default=2.5)
    ap.add_argument("--en-mb", type=float, default=4.0)
    args = ap.parse_args()

    out = pathlib.Path(args.out)
    flores_root = pathlib.Path(args.flores_dir)
    fs = HfFileSystem()
    manifest: dict[str, Any] = {"languages": {}, "domains": {}, "flores": {}}

    # 1. FLORES-200 parallel dev (chooser/pruning) and devtest (STRICT holdout).
    for lang, (_, fcode) in LANG_SPECS.items():
        dev_lines = [l.strip() for l in (flores_root / "dev" / f"{fcode}.dev").read_text(encoding="utf-8").splitlines() if l.strip()]
        test_lines = [l.strip() for l in (flores_root / "devtest" / f"{fcode}.devtest").read_text(encoding="utf-8").splitlines() if l.strip()]
        _write_jsonl(out / "dev_flores" / f"{lang}.jsonl", [{"source": f"flores_dev:{lang}", "text": t} for t in dev_lines])
        _write_jsonl(out / "test_flores" / f"{lang}.jsonl", [{"source": f"flores_test:{lang}", "text": t} for t in test_lines])
        manifest["flores"][lang] = {"fcode": fcode, "dev_sentences": len(dev_lines), "devtest_sentences": len(test_lines)}
    print("Prepared FLORES-200 dev & devtest for 11 languages.", flush=True)

    # 2. Wikipedia train / dev_wiki / test_wiki per language.
    for lang, (wcode, _) in LANG_SPECS.items():
        tr_bud = int((args.en_mb if lang == "en" else args.mb_per_lang) * 1_000_000)
        tr, dv, te, src_fn = _fetch_wiki_lang(fs, wcode, tr_bud, 200_000, 250_000)
        b_tr = _write_jsonl(out / "train" / f"{lang}.jsonl", tr)
        b_dv = _write_jsonl(out / "dev_wiki" / f"{lang}.jsonl", dv)
        b_te = _write_jsonl(out / "test_wiki" / f"{lang}.jsonl", te)
        manifest["languages"][lang] = {
            "wiki_file": src_fn,
            "train_docs": len(tr),
            "train_bytes": b_tr,
            "dev_bytes": b_dv,
            "test_bytes": b_te,
        }
        print(f"wiki {lang}: train={b_tr:,}B ({len(tr)} docs), dev={b_dv:,}B, test={b_te:,}B", flush=True)

    # 3. Code (Python, Rust, JS, TS).
    tr, dv, te, cfiles = _fetch_code(3_000_000, 250_000, 500_000)
    manifest["domains"]["code"] = {
        "sources": cfiles,
        "train_bytes": _write_jsonl(out / "train" / "code.jsonl", tr),
        "dev_bytes": _write_jsonl(out / "dev_tech" / "code.jsonl", dv),
        "test_bytes": _write_jsonl(out / "test_tech" / "code.jsonl", te),
    }
    print("code:", manifest["domains"]["code"]["train_bytes"], "B train", flush=True)

    # 4. JSON & Tool-call traces (Hermes function calling).
    j_tr, j_dv, j_te = _fetch_hermes("json-mode-agentic.json", "json_mode", 1_500_000, 150_000, 250_000)
    manifest["domains"]["json"] = {
        "source": "NousResearch/hermes-function-calling-v1/json-mode-agentic.json",
        "train_bytes": _write_jsonl(out / "train" / "json.jsonl", j_tr),
        "dev_bytes": _write_jsonl(out / "dev_tech" / "json.jsonl", j_dv),
        "test_bytes": _write_jsonl(out / "test_tech" / "json.jsonl", j_te),
    }
    t_tr, t_dv, t_te = _fetch_hermes("func-calling.json", "tool_call", 1_500_000, 150_000, 250_000)
    manifest["domains"]["tool_traces"] = {
        "source": "NousResearch/hermes-function-calling-v1/func-calling.json",
        "train_bytes": _write_jsonl(out / "train" / "tool_traces.jsonl", t_tr),
        "dev_bytes": _write_jsonl(out / "dev_tech" / "tool_traces.jsonl", t_dv),
        "test_bytes": _write_jsonl(out / "test_tech" / "tool_traces.jsonl", t_te),
    }
    print("json/tool_traces:", manifest["domains"]["json"]["train_bytes"], manifest["domains"]["tool_traces"]["train_bytes"], flush=True)

    # 5. Math / LaTeX (open-web-math shard 0).
    m_tr, m_dv, m_te, m_fn = _fetch_math(fs, 2_000_000, 150_000, 300_000)
    manifest["domains"]["math_latex"] = {
        "source": f"open-web-math/open-web-math/{m_fn}",
        "train_bytes": _write_jsonl(out / "train" / "math_latex.jsonl", m_tr),
        "dev_bytes": _write_jsonl(out / "dev_tech" / "math_latex.jsonl", m_dv),
        "test_bytes": _write_jsonl(out / "test_tech" / "math_latex.jsonl", m_te),
    }
    print("math_latex:", manifest["domains"]["math_latex"]["train_bytes"], "B train", flush=True)

    # 6. Build combined `en_plus_tech.jsonl` for parity-aware training so technical domains
    #    participate in global merges without distorting the parallel FLORES-200 chooser.
    en_plus = out / "train" / "en_plus_tech.jsonl"
    total_en_plus = 0
    with en_plus.open("w", encoding="utf-8", newline="\n") as out_fh:
        for fn in ("en.jsonl", "code.jsonl", "json.jsonl", "tool_traces.jsonl", "math_latex.jsonl"):
            for line in (out / "train" / fn).read_text(encoding="utf-8").splitlines():
                if line.strip():
                    out_fh.write(line + "\n")
                    total_en_plus += len(json.loads(line)["text"].encode("utf-8"))
    manifest["en_plus_tech_bytes"] = total_en_plus

    # 7. Benign synthetic annotation traces & reversibility stress suite.
    ann = _build_synthetic_annotations(300, seed=20261225)
    manifest["synthetic_annotations_bytes"] = _write_jsonl(out / "test_tech" / "annotation_traces.jsonl", ann)
    stress = _build_stress_suite()
    with (out / "test_tech" / "reversibility_stress.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for s in stress:
            fh.write(json.dumps(s, ensure_ascii=False) + "\n")
    manifest["stress_cases"] = len(stress)

    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("Corpus manifest written to", out / "manifest.json", flush=True)


if __name__ == "__main__":
    main()
