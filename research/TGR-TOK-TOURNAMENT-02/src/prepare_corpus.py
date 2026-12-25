"""Prepare a ~500 MB realistic, rights-clean, strictly disjoint corpus for TGR-TOK-TOURNAMENT-02.

Realistic Bet/Gimme target mix (~500 MB train, 13.9x larger than tok01's 35.88 MB pilot):
- 150 MB (30%) English Wikipedia (20231101.en)
- 100 MB (20%) Permissive code (codeparrot/github-code-clean: MIT/Apache-2.0/BSD/ISC/Unlicense/CC0,
               Python, Rust, JavaScript, TypeScript, Go, C)
-  60 MB (12%) Math/LaTeX (open-web-math)
-  ~20 MB (4%) JSON & Tool traces (all 5 NousResearch/hermes-function-calling-v1 JSON files)
- 170 MB (34%) 10 non-EN Wikipedia languages (17 MB each: bn, tl, fr, de, es, el, ru, hi, ar, zh)

Strict zero-overlap splits (deterministic blake2b hash bucket on source key: h < 10 -> test, else train):
- train/      : ~500 MB JSONL rows with {"source": ..., "text": ...}
- dev_flores/ : Official FLORES-200 `dev` (997 parallel x 11 langs) — parity chooser ONLY
- test_flores/: Official FLORES-200 `devtest` (1,012 parallel x 11 langs) — STRICT holdout
- test_wiki/  : Disjoint Wikipedia test slice (1.0 MB en + 0.5 MB x 10 langs) — STRICT holdout
- test_tech/  : Disjoint code (1.5 MB), math (1.0 MB), json (0.5 MB), tool_traces (0.5 MB),
                300 synthetic benign annotation traces, and 18 edge-case reversibility stress cases.

Streams parquets and JSON directly over HfFileSystem to avoid caching multi-GB shards on disk.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import random
import time
import urllib.parse
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem, list_repo_files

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

PERMISSIVE_LICENSES = {
    "mit",
    "apache-2.0",
    "bsd-3-clause",
    "bsd-2-clause",
    "isc",
    "unlicense",
    "cc0-1.0",
}

TARGET_CODE_LANGS = {
    "Python": "python",
    "Rust": "rust",
    "JavaScript": "javascript",
    "TypeScript": "typescript",
    "GO": "go",
    "Go": "go",
    "C": "c",
}


def _is_test(key: str) -> bool:
    h = int(hashlib.blake2b(key.encode("utf-8"), digest_size=4).hexdigest(), 16) % 100
    return h < 10


def _open_buf_writer(path: pathlib.Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.open("w", encoding="utf-8", newline="\n", buffering=4 * 1024 * 1024)


def _write_rec(fh, source: str, text: str) -> int:
    fh.write(json.dumps({"source": source, "text": text}, ensure_ascii=False) + "\n")
    return len(text.encode("utf-8"))


def _stream_wiki_lang(
    fs: HfFileSystem,
    out_dir: pathlib.Path,
    code: str,
    train_budget: int,
    test_budget: int,
) -> dict[str, Any]:
    prefix = f"20231101.{code}/"
    files = sorted(
        f
        for f in list_repo_files("wikimedia/wikipedia", repo_type="dataset")
        if f.startswith(prefix) and f.endswith(".parquet")
    )
    if not files:
        raise RuntimeError(f"no wikipedia parquet files for {code}")

    b_tr = b_te = n_tr = n_te = 0
    used_files: list[str] = []
    tr_path = out_dir / "train" / f"{code}.jsonl"
    te_path = out_dir / "test_wiki" / f"{code}.jsonl"
    with _open_buf_writer(tr_path) as f_tr, _open_buf_writer(te_path) as f_te:
        for fn in files:
            used_files.append(fn)
            with fs.open(f"datasets/wikimedia/wikipedia/{fn}", "rb") as fh:
                pf = pq.ParquetFile(fh)
                for batch in pf.iter_batches(columns=["id", "text"], batch_size=512):
                    ids = batch.column("id").to_pylist()
                    texts = batch.column("text").to_pylist()
                    for rid, text in zip(ids, texts):
                        if not text or len(text) < 40:
                            continue
                        key = f"wiki:{code}:{rid}"
                        if _is_test(key):
                            if b_te < test_budget:
                                b_te += _write_rec(f_te, key, text)
                                n_te += 1
                        else:
                            if b_tr < train_budget:
                                b_tr += _write_rec(f_tr, key, text)
                                n_tr += 1
                        if b_tr >= train_budget and b_te >= test_budget:
                            return {
                                "wiki_files": used_files,
                                "train_docs": n_tr,
                                "train_bytes": b_tr,
                                "test_docs": n_te,
                                "test_bytes": b_te,
                            }
    return {
        "wiki_files": used_files,
        "train_docs": n_tr,
        "train_bytes": b_tr,
        "test_docs": n_te,
        "test_bytes": b_te,
    }


def _stream_code(
    fs: HfFileSystem,
    out_dir: pathlib.Path,
    train_budget: int,
    test_budget: int,
    max_shards: int = 12,
) -> dict[str, Any]:
    # Per-language caps so no single language hogs the 100 MB budget.
    lang_keys = ["python", "rust", "javascript", "typescript", "go", "c"]
    per_lang_tr_cap = int(train_budget * 0.22)
    per_lang_te_cap = int(test_budget * 0.22)
    tr_by_lg = {k: 0 for k in lang_keys}
    te_by_lg = {k: 0 for k in lang_keys}
    b_tr = b_te = n_tr = n_te = 0
    used_shards: list[str] = []

    tr_path = out_dir / "train" / "code.jsonl"
    te_path = out_dir / "test_tech" / "code.jsonl"
    with _open_buf_writer(tr_path) as f_tr, _open_buf_writer(te_path) as f_te:
        for si in range(max_shards):
            fn = f"data/train-{si:05d}-of-00880.parquet"
            used_shards.append(fn)
            with fs.open(f"datasets/codeparrot/github-code-clean/{fn}", "rb") as fh:
                pf = pq.ParquetFile(fh)
                for batch in pf.iter_batches(columns=["code", "repo_name", "language", "license"], batch_size=1024):
                    codes = batch.column("code").to_pylist()
                    repos = batch.column("repo_name").to_pylist()
                    langs = batch.column("language").to_pylist()
                    lics = batch.column("license").to_pylist()
                    for content, repo, lang_raw, lic in zip(codes, repos, langs, lics):
                        lg = TARGET_CODE_LANGS.get(lang_raw or "")
                        if lg is None:
                            continue
                        if (lic or "").lower() not in PERMISSIVE_LICENSES:
                            continue
                        if not content or len(content) < 40:
                            continue
                        if len(content) > 16000:
                            content = content[:16000]
                        src = f"code:{lg}:{repo or 'unknown'}"
                        if _is_test(src):
                            if b_te < test_budget and te_by_lg[lg] < per_lang_te_cap:
                                bl = _write_rec(f_te, src, content)
                                b_te += bl
                                te_by_lg[lg] += bl
                                n_te += 1
                        else:
                            if b_tr < train_budget and tr_by_lg[lg] < per_lang_tr_cap:
                                bl = _write_rec(f_tr, src, content)
                                b_tr += bl
                                tr_by_lg[lg] += bl
                                n_tr += 1
                        if b_tr >= train_budget and b_te >= test_budget:
                            return {
                                "source": "codeparrot/github-code-clean",
                                "licenses": sorted(PERMISSIVE_LICENSES),
                                "shards": used_shards,
                                "train_docs": n_tr,
                                "train_bytes": b_tr,
                                "train_by_lang": tr_by_lg,
                                "test_docs": n_te,
                                "test_bytes": b_te,
                                "test_by_lang": te_by_lg,
                            }
    return {
        "source": "codeparrot/github-code-clean",
        "licenses": sorted(PERMISSIVE_LICENSES),
        "shards": used_shards,
        "train_docs": n_tr,
        "train_bytes": b_tr,
        "train_by_lang": tr_by_lg,
        "test_docs": n_te,
        "test_bytes": b_te,
        "test_by_lang": te_by_lg,
    }


def _stream_math(
    fs: HfFileSystem,
    out_dir: pathlib.Path,
    train_budget: int,
    test_budget: int,
) -> dict[str, Any]:
    files = sorted(
        f
        for f in list_repo_files("open-web-math/open-web-math", repo_type="dataset")
        if f.startswith("data/") and f.endswith(".parquet")
    )
    b_tr = b_te = n_tr = n_te = 0
    used: list[str] = []
    with _open_buf_writer(out_dir / "train" / "math_latex.jsonl") as f_tr, _open_buf_writer(
        out_dir / "test_tech" / "math_latex.jsonl"
    ) as f_te:
        for fn in files[:4]:
            used.append(fn)
            with fs.open(f"datasets/open-web-math/open-web-math/{fn}", "rb") as fh:
                pf = pq.ParquetFile(fh)
                for batch in pf.iter_batches(columns=["url", "text"], batch_size=512):
                    urls = batch.column("url").to_pylist()
                    texts = batch.column("text").to_pylist()
                    for url, text in zip(urls, texts):
                        if not text or len(text) < 80:
                            continue
                        if len(text) > 16000:
                            text = text[:16000]
                        dom = urllib.parse.urlparse(url or "").netloc or "unknown"
                        src = f"math:{dom}"
                        bkey = f"math:{url}:{len(text)}"
                        if _is_test(bkey):
                            if b_te < test_budget:
                                b_te += _write_rec(f_te, src, text)
                                n_te += 1
                        else:
                            if b_tr < train_budget:
                                b_tr += _write_rec(f_tr, src, text)
                                n_tr += 1
                        if b_tr >= train_budget and b_te >= test_budget:
                            return {
                                "source": "open-web-math/open-web-math",
                                "shards": used,
                                "train_docs": n_tr,
                                "train_bytes": b_tr,
                                "test_docs": n_te,
                                "test_bytes": b_te,
                            }
    return {
        "source": "open-web-math/open-web-math",
        "shards": used,
        "train_docs": n_tr,
        "train_bytes": b_tr,
        "test_docs": n_te,
        "test_bytes": b_te,
    }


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


def _stream_hermes_group(
    fs: HfFileSystem,
    out_dir: pathlib.Path,
    tag: str,
    filenames: list[str],
    train_budget: int,
    test_budget: int,
) -> dict[str, Any]:
    b_tr = b_te = n_tr = n_te = 0
    with _open_buf_writer(out_dir / "train" / f"{tag}.jsonl") as f_tr, _open_buf_writer(
        out_dir / "test_tech" / f"{tag}.jsonl"
    ) as f_te:
        for fn in filenames:
            with fs.open(f"datasets/NousResearch/hermes-function-calling-v1/{fn}", "rb") as fh:
                data = json.loads(fh.read().decode("utf-8"))
            for idx, item in enumerate(data):
                convs = item.get("conversations", [])
                if not convs:
                    continue
                text = _format_hermes_conv(convs)
                src = f"{tag}:{fn}:{item.get('category', 'general')}:{idx // 5}"
                bkey = f"{tag}:{fn}:{idx}"
                if _is_test(bkey):
                    if b_te < test_budget:
                        b_te += _write_rec(f_te, src, text)
                        n_te += 1
                else:
                    if b_tr < train_budget:
                        b_tr += _write_rec(f_tr, src, text)
                        n_tr += 1
                if b_tr >= train_budget and b_te >= test_budget:
                    return {
                        "sources": [f"NousResearch/hermes-function-calling-v1/{f}" for f in filenames],
                        "train_docs": n_tr,
                        "train_bytes": b_tr,
                        "test_docs": n_te,
                        "test_bytes": b_te,
                    }
    return {
        "sources": [f"NousResearch/hermes-function-calling-v1/{f}" for f in filenames],
        "train_docs": n_tr,
        "train_bytes": b_tr,
        "test_docs": n_te,
        "test_bytes": b_te,
    }


def _build_stress_suite() -> list[dict[str, str]]:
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
    t0 = time.perf_counter()
    ap = argparse.ArgumentParser()
    ap.add_argument("--flores-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--en-mb", type=float, default=150.0)
    ap.add_argument("--non-en-mb", type=float, default=17.0)
    ap.add_argument("--code-mb", type=float, default=100.0)
    ap.add_argument("--math-mb", type=float, default=60.0)
    ap.add_argument("--json-mb", type=float, default=8.0)
    ap.add_argument("--tool-mb", type=float, default=12.0)
    args = ap.parse_args()

    out = pathlib.Path(args.out)
    flores_root = pathlib.Path(args.flores_dir)
    fs = HfFileSystem()
    manifest: dict[str, Any] = {"languages": {}, "domains": {}, "flores": {}, "target_mix_mb": vars(args).copy()}
    manifest["target_mix_mb"].pop("flores_dir", None)
    manifest["target_mix_mb"].pop("out", None)

    # 1. FLORES-200 parallel dev (parity chooser ONLY) and devtest (STRICT holdout).
    for lang, (_, fcode) in LANG_SPECS.items():
        dev_lines = [l.strip() for l in (flores_root / "dev" / f"{fcode}.dev").read_text(encoding="utf-8").splitlines() if l.strip()]
        test_lines = [l.strip() for l in (flores_root / "devtest" / f"{fcode}.devtest").read_text(encoding="utf-8").splitlines() if l.strip()]
        with _open_buf_writer(out / "dev_flores" / f"{lang}.jsonl") as fh:
            for t in dev_lines:
                _write_rec(fh, f"flores_dev:{lang}", t)
        with _open_buf_writer(out / "test_flores" / f"{lang}.jsonl") as fh:
            for t in test_lines:
                _write_rec(fh, f"flores_test:{lang}", t)
        manifest["flores"][lang] = {"fcode": fcode, "dev_sentences": len(dev_lines), "devtest_sentences": len(test_lines)}
    print(f"[{time.perf_counter()-t0:.1f}s] FLORES-200 dev & devtest ready.", flush=True)

    # 2. Wikipedia train + held-out test per language.
    for lang, (wcode, _) in LANG_SPECS.items():
        tr_bud = int((args.en_mb if lang == "en" else args.non_en_mb) * 1_000_000)
        te_bud = 1_000_000 if lang == "en" else 500_000
        info = _stream_wiki_lang(fs, out, wcode, tr_bud, te_bud)
        manifest["languages"][lang] = info
        print(
            f"[{time.perf_counter()-t0:.1f}s] wiki {lang}: train={info['train_bytes']:,}B ({info['train_docs']} docs), "
            f"test={info['test_bytes']:,}B ({info['test_docs']} docs)",
            flush=True,
        )

    # 3. Code (permissive github-code-clean).
    cinfo = _stream_code(fs, out, int(args.code_mb * 1_000_000), 1_500_000)
    manifest["domains"]["code"] = cinfo
    print(
        f"[{time.perf_counter()-t0:.1f}s] code: train={cinfo['train_bytes']:,}B ({cinfo['train_docs']} docs) "
        f"by_lang={cinfo['train_by_lang']}",
        flush=True,
    )

    # 4. Math/LaTeX (open-web-math).
    minfo = _stream_math(fs, out, int(args.math_mb * 1_000_000), 1_000_000)
    manifest["domains"]["math_latex"] = minfo
    print(f"[{time.perf_counter()-t0:.1f}s] math_latex: train={minfo['train_bytes']:,}B ({minfo['train_docs']} docs)", flush=True)

    # 5. JSON & tool traces (all 5 Hermes JSON files).
    jinfo = _stream_hermes_group(
        fs, out, "json", ["json-mode-agentic.json", "json-mode-singleturn.json"], int(args.json_mb * 1_000_000), 500_000
    )
    manifest["domains"]["json"] = jinfo
    tinfo = _stream_hermes_group(
        fs,
        out,
        "tool_traces",
        ["func-calling.json", "func-calling-singleturn.json", "glaive-function-calling-5k.json"],
        int(args.tool_mb * 1_000_000),
        500_000,
    )
    manifest["domains"]["tool_traces"] = tinfo
    print(
        f"[{time.perf_counter()-t0:.1f}s] json={jinfo['train_bytes']:,}B, tool_traces={tinfo['train_bytes']:,}B",
        flush=True,
    )

    # 6. Synthetic annotation traces & reversibility stress suite.
    ann = _build_synthetic_annotations(300, seed=20261225)
    ann_b = 0
    with _open_buf_writer(out / "test_tech" / "annotation_traces.jsonl") as fh:
        for r in ann:
            ann_b += _write_rec(fh, r["source"], r["text"])
    manifest["synthetic_annotations_bytes"] = ann_b
    stress = _build_stress_suite()
    with _open_buf_writer(out / "test_tech" / "reversibility_stress.jsonl") as fh:
        for s in stress:
            fh.write(json.dumps(s, ensure_ascii=False) + "\n")
    manifest["stress_cases"] = len(stress)

    # Totals & exact mix shares.
    total_tr_wiki = sum(v["train_bytes"] for v in manifest["languages"].values())
    total_tr_tech = sum(v["train_bytes"] for v in manifest["domains"].values())
    total_tr = total_tr_wiki + total_tr_tech
    en_b = manifest["languages"]["en"]["train_bytes"]
    non_en_b = total_tr_wiki - en_b
    manifest["totals"] = {
        "train_bytes": total_tr,
        "train_wiki_bytes": total_tr_wiki,
        "train_tech_bytes": total_tr_tech,
        "en_plus_tech_bytes": en_b + total_tr_tech,
        "en_share": round(en_b / max(1, total_tr), 4),
        "non_en_wiki_share": round(non_en_b / max(1, total_tr), 4),
        "code_share": round(manifest["domains"]["code"]["train_bytes"] / max(1, total_tr), 4),
        "math_share": round(manifest["domains"]["math_latex"]["train_bytes"] / max(1, total_tr), 4),
        "json_plus_tool_share": round(
            (manifest["domains"]["json"]["train_bytes"] + manifest["domains"]["tool_traces"]["train_bytes"]) / max(1, total_tr),
            4,
        ),
        "en_plus_tech_share": round((en_b + total_tr_tech) / max(1, total_tr), 4),
        "wall_s": round(time.perf_counter() - t0, 2),
    }

    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[{time.perf_counter()-t0:.1f}s] DONE. total_train={total_tr:,}B shares={manifest['totals']}", flush=True)


if __name__ == "__main__":
    main()
