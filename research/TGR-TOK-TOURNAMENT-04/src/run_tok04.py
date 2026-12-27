"""100.66M-token (3,072 steps x 64 x 512) 5-arm V=49,152 confirmation tournament.

Arms (identical MiniLM d=384, L=6, H=6, d_ff=1024, seq_len=512, 29.50M total / 10.62M non-emb params):
1. dg_incumbent_49k     : incumbent reference (235 single bytes)
2. en_code_bpe_49k      : EN/code/math/JSON/tool-specific BPE (256 single bytes)
3. ordinary_bpe_49k     : banked multilingual primary (256 single bytes)
4. pafast_parity_75_49k : banked multilingual parity runner-up (256 single bytes)
5. pafast_parity_50_49k : multilingual fairness comparator (256 single bytes)

Features:
- Mid-run atomic checkpointing every --ckpt-every steps (model + opt + step) deleted upon arm completion,
  plus completed arm JSON resume, so vramorama --guard-power / --restart survives resets cleanly.
- Scaling trajectory evals at steps [256, 1024, 2048, 3072] (8.39M -> 33.55M -> 67.11M -> 100.66M tok).
- Explicit 5-floor scorecard: aggregate mix, code, math_latex, structured tool/JSON, multilingual fairness.
- Full raw-vs-roundtrip byte denominator audit on train and eval.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import pathlib
import random
import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

LANGS = ["en", "bn", "tl", "fr", "de", "es", "el", "ru", "hi", "ar", "zh"]
TECH_DOMAINS = ["code", "json", "tool_traces", "math_latex", "annotation_traces"]
TRAIN_FILES = [
    "en.jsonl",
    "bn.jsonl",
    "tl.jsonl",
    "fr.jsonl",
    "de.jsonl",
    "es.jsonl",
    "el.jsonl",
    "ru.jsonl",
    "hi.jsonl",
    "ar.jsonl",
    "zh.jsonl",
    "code.jsonl",
    "math_latex.jsonl",
    "json.jsonl",
    "tool_traces.jsonl",
]


@dataclass
class ModelConfig:
    vocab_size: int = 49152
    d_model: int = 384
    n_layers: int = 6
    n_heads: int = 6
    d_ff: int = 1024
    max_seq_len: int = 512
    rope_theta: float = 10000.0
    rms_eps: float = 1e-6


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).type_as(x) * self.weight


def _precompute_rope(head_dim: int, max_len: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    t = torch.arange(max_len, dtype=torch.float32)
    ang = torch.outer(t, freqs)
    return torch.cos(ang), torch.sin(ang)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    T = x.size(2)
    c = cos[:T].unsqueeze(0).unsqueeze(0).to(x.dtype)
    s = sin[:T].unsqueeze(0).unsqueeze(0).to(x.dtype)
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)


class CausalBlock(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.norm1 = RMSNorm(cfg.d_model, cfg.rms_eps)
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.norm2 = RMSNorm(cfg.d_model, cfg.rms_eps)
        self.w_gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.o_proj(attn)
        h2 = self.norm2(x)
        return x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))


class MiniLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([CausalBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm_f = RMSNorm(cfg.d_model, cfg.rms_eps)
        cos, sin = _precompute_rope(cfg.d_model // cfg.n_heads, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self._init_weights()

    def _init_weights(self) -> None:
        resid_std = 0.02 / math.sqrt(2 * self.cfg.n_layers)
        for name, p in self.named_parameters():
            if p.ndim < 2:
                nn.init.ones_(p)
            elif name.endswith("o_proj.weight") or name.endswith("w_down.weight"):
                nn.init.normal_(p, mean=0.0, std=resid_std)
            else:
                nn.init.normal_(p, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(idx)
        for blk in self.blocks:
            x = blk(x, self.rope_cos, self.rope_sin)
        return F.linear(self.norm_f(x), self.tok_emb.weight)


def _load_full_shuffled_docs(train_dir: pathlib.Path, seed: int) -> list[tuple[str, str, int]]:
    docs: list[tuple[str, str, int]] = []
    for fn in TRAIN_FILES:
        p = train_dir / fn
        with p.open("r", encoding="utf-8", buffering=4 * 1024 * 1024) as fh:
            for line in fh:
                if not line.strip():
                    continue
                txt = json.loads(line)["text"]
                docs.append((fn, txt, len(txt.encode("utf-8"))))
    random.Random(seed).shuffle(docs)
    return docs


def _build_stream_by_tokens(
    tok: Tokenizer,
    bos_id: int,
    docs: list[tuple[str, str, int]],
    needed_tokens: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    chunks: list[np.ndarray] = []
    total_toks = raw_bytes = rt_bytes = dropped_bytes = rev_fails = docs_seen = 0
    bytes_by_file = {fn: 0 for fn in TRAIN_FILES}

    for i in range(0, len(docs), 256):
        batch = docs[i : i + 256]
        encs = tok.encode_batch([b[1] for b in batch], add_special_tokens=False)
        decs = tok.decode_batch([e.ids for e in encs], skip_special_tokens=False)
        for (fn, txt, bl), enc, dec in zip(batch, encs, decs):
            if total_toks >= needed_tokens:
                break
            ids = enc.ids
            arr = np.empty(len(ids) + 1, dtype=np.uint16)
            arr[0] = bos_id
            if ids:
                arr[1:] = ids
            take = min(len(arr), needed_tokens - total_toks)
            chunks.append(arr[:take])
            frac = 1.0 if take == len(arr) else max(0, take - 1) / max(1, len(ids))
            fb = bl if take == len(arr) else int(round(bl * frac))
            if dec != txt:
                rev_fails += 1
                rt_bl = len(dec.encode("utf-8"))
                frt = rt_bl if take == len(arr) else int(round(rt_bl * frac))
                dropped_bytes += bl - rt_bl
            else:
                frt = fb
            total_toks += take
            raw_bytes += fb
            rt_bytes += frt
            bytes_by_file[fn] += fb
            docs_seen += 1
        if total_toks >= needed_tokens:
            break
    if total_toks < needed_tokens:
        raise RuntimeError(f"corpus short: {total_toks} < {needed_tokens}")
    return np.concatenate(chunks, axis=0), {
        "train_tokens_seen": total_toks - 1,
        "train_raw_utf8_bytes_seen": raw_bytes,
        "train_roundtrip_utf8_bytes_seen": rt_bytes,
        "train_dropped_bytes_full_docs": dropped_bytes,
        "train_rev_fails": rev_fails,
        "train_docs_seen": docs_seen,
        "train_bytes_by_file": bytes_by_file,
    }


def _load_eval_splits(corpus_root: pathlib.Path, wiki_cap: int = 200_000, tech_cap: int = 300_000) -> dict[str, list[str]]:
    splits: dict[str, list[str]] = {}
    for lg in LANGS:
        p = corpus_root / "test_flores" / f"{lg}.jsonl"
        splits[f"flores:{lg}"] = [json.loads(l)["text"] for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    for lg in LANGS:
        p = corpus_root / "test_wiki" / f"{lg}.jsonl"
        docs: list[str] = []
        bs = 0
        for l in p.read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            t = json.loads(l)["text"]
            docs.append(t)
            bs += len(t.encode("utf-8"))
            if bs >= wiki_cap:
                break
        splits[f"wiki:{lg}"] = docs
    for dom in TECH_DOMAINS:
        p = corpus_root / "test_tech" / f"{dom}.jsonl"
        docs = []
        bs = 0
        for l in p.read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            t = json.loads(l)["text"]
            docs.append(t)
            bs += len(t.encode("utf-8"))
            if bs >= tech_cap:
                break
        splits[f"tech:{dom}"] = docs
    return splits


def _compute_common_clean_masks(
    eval_splits: dict[str, list[str]],
    arm_specs: list[tuple[str, pathlib.Path]],
) -> tuple[dict[str, list[bool]], dict[str, dict[str, int]]]:
    masks = {k: [True] * len(v) for k, v in eval_splits.items()}
    audit: dict[str, dict[str, int]] = {}
    for name, path in arm_specs:
        tok = Tokenizer.from_file(str(path))
        a_info = {"rev_fails": 0, "dropped_bytes": 0, "total_bytes": 0}
        for sname, docs in eval_splits.items():
            encs = tok.encode_batch(docs, add_special_tokens=False)
            decs = tok.decode_batch([e.ids for e in encs], skip_special_tokens=False)
            for i, (d, dec) in enumerate(zip(docs, decs)):
                rb = len(d.encode("utf-8"))
                a_info["total_bytes"] += rb
                if dec != d:
                    masks[sname][i] = False
                    a_info["rev_fails"] += 1
                    a_info["dropped_bytes"] += rb - len(dec.encode("utf-8"))
        audit[name] = a_info
    return masks, audit


@torch.no_grad()
def evaluate_nats_per_byte(
    model: MiniLM,
    tok: Tokenizer,
    bos_id: int,
    eval_splits: dict[str, list[str]],
    common_clean_masks: dict[str, list[bool]],
    device: torch.device,
    use_bf16: bool,
    eval_batch_size: int = 8,
) -> tuple[dict[str, Any], dict[str, list[float]]]:
    model.eval()
    seq_len = model.cfg.max_seq_len
    stride = seq_len
    results: dict[str, Any] = {}
    doc_nlls_out: dict[str, list[float]] = {}

    for sname, docs in eval_splits.items():
        windows: list[tuple[int, list[int], int]] = []
        raw_bytes = [len(d.encode("utf-8")) for d in docs]
        rt_bytes = [0] * len(docs)
        doc_toks = [0] * len(docs)
        rev_fails = 0
        encs = tok.encode_batch(docs, add_special_tokens=False)
        decs = tok.decode_batch([e.ids for e in encs], skip_special_tokens=False)
        for di, (d, enc, dec) in enumerate(zip(docs, encs, decs)):
            ids = enc.ids
            doc_toks[di] = len(ids)
            rt_bytes[di] = len(dec.encode("utf-8"))
            if dec != d:
                rev_fails += 1
            full = [bos_id] + ids
            if len(full) <= 1:
                continue
            if len(full) <= seq_len + 1:
                windows.append((di, full, 0))
            else:
                start = prev_end = 0
                while start < len(full) - 1:
                    end = min(len(full), start + seq_len + 1)
                    windows.append((di, full[start:end], prev_end - start))
                    prev_end = end - 1
                    if end == len(full):
                        break
                    start += stride

        windows.sort(key=lambda w: len(w[1]))
        doc_nll = [0.0] * len(docs)
        for wi in range(0, len(windows), eval_batch_size):
            chunk = windows[wi : wi + eval_batch_size]
            max_w = max(len(w[1]) for w in chunk)
            inp = torch.full((len(chunk), max_w - 1), bos_id, dtype=torch.long)
            tgt = torch.full((len(chunk), max_w - 1), -100, dtype=torch.long)
            for bi, (_, win, score_from) in enumerate(chunk):
                L = len(win) - 1
                inp[bi, :L] = torch.tensor(win[:-1], dtype=torch.long)
                if score_from < L:
                    tgt[bi, score_from:L] = torch.tensor(win[1 + score_from : 1 + L], dtype=torch.long)
            inp = inp.to(device, non_blocking=True)
            tgt = tgt.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(inp)
                losses = F.cross_entropy(
                    logits.view(-1, logits.size(-1)),
                    tgt.view(-1),
                    ignore_index=-100,
                    reduction="none",
                ).view(len(chunk), max_w - 1)
            row_sums = losses.float().sum(dim=1).cpu().tolist()
            for bi, (di, _, _) in enumerate(chunk):
                doc_nll[di] += row_sums[bi]

        tot_nll = sum(doc_nll)
        tot_raw = sum(raw_bytes)
        tot_rt = sum(rt_bytes)
        tot_t = sum(doc_toks)
        mask = common_clean_masks[sname]
        clean_nll = sum(n for n, m in zip(doc_nll, mask) if m)
        clean_b = sum(b for b, m in zip(raw_bytes, mask) if m)
        results[sname] = {
            "docs": len(docs),
            "utf8_bytes": tot_raw,
            "roundtrip_utf8_bytes": tot_rt,
            "dropped_bytes": tot_raw - tot_rt,
            "tokens": tot_t,
            "bytes_per_token": round(tot_raw / max(1, tot_t), 4),
            "total_nll_nats": round(tot_nll, 4),
            "nats_per_byte": round(tot_nll / max(1, tot_raw), 6),
            "nats_per_roundtrip_byte": round(tot_nll / max(1, tot_rt), 6),
            "clean_common_nats_per_byte": round(clean_nll / max(1, clean_b), 6),
            "clean_common_bytes": clean_b,
            "nats_per_token": round(tot_nll / max(1, tot_t), 6),
            "rev_fails": rev_fails,
        }
        doc_nlls_out[sname] = [round(v / max(1, b), 6) for v, b in zip(doc_nll, raw_bytes)]

    model.train()
    return results, doc_nlls_out


def _summarize_aggs(eval_res: dict[str, Any]) -> dict[str, Any]:
    flores_npb = [eval_res[f"flores:{lg}"]["nats_per_byte"] for lg in LANGS]
    wiki_npb = [eval_res[f"wiki:{lg}"]["nats_per_byte"] for lg in LANGS]
    tech_npb = [eval_res[f"tech:{d}"]["nats_per_byte"] for d in ["code", "json", "tool_traces", "math_latex"]]
    mix_weights = {
        "wiki:en": 0.30,
        "tech:code": 0.20,
        "tech:math_latex": 0.12,
        "tech:json": 0.015,
        "tech:tool_traces": 0.025,
        **{f"wiki:{lg}": 0.034 for lg in LANGS if lg != "en"},
    }
    real_keys = [f"wiki:{lg}" for lg in LANGS] + [f"tech:{d}" for d in ["code", "json", "tool_traces", "math_latex"]]
    all_nll = sum(eval_res[k]["total_nll_nats"] for k in real_keys)
    all_raw = sum(eval_res[k]["utf8_bytes"] for k in real_keys)
    all_rt = sum(eval_res[k]["roundtrip_utf8_bytes"] for k in real_keys)
    return {
        "flores_mean_nats_per_byte": round(sum(flores_npb) / len(flores_npb), 6),
        "flores_en_nats_per_byte": eval_res["flores:en"]["nats_per_byte"],
        "flores_bn_nats_per_byte": eval_res["flores:bn"]["nats_per_byte"],
        "flores_tl_nats_per_byte": eval_res["flores:tl"]["nats_per_byte"],
        "flores_zh_nats_per_byte": eval_res["flores:zh"]["nats_per_byte"],
        "flores_el_nats_per_byte": eval_res["flores:el"]["nats_per_byte"],
        "flores_hi_nats_per_byte": eval_res["flores:hi"]["nats_per_byte"],
        "wiki_mean_nats_per_byte": round(sum(wiki_npb) / len(wiki_npb), 6),
        "tech_mean_nats_per_byte": round(sum(tech_npb) / len(tech_npb), 6),
        "target_mix_nats_per_byte": round(sum(w * eval_res[k]["nats_per_byte"] for k, w in mix_weights.items()), 6),
        "real_test_byte_weighted_nats_per_byte": round(all_nll / max(1, all_raw), 6),
        "real_test_roundtrip_weighted_nats_per_byte": round(all_nll / max(1, all_rt), 6),
        "en_code_math_tool_avg_npb": round(
            (
                eval_res["flores:en"]["nats_per_byte"]
                + eval_res["tech:code"]["nats_per_byte"]
                + eval_res["tech:math_latex"]["nats_per_byte"]
                + eval_res["tech:tool_traces"]["nats_per_byte"]
            )
            / 4.0,
            6,
        ),
        "total_rev_fails_in_eval": sum(v["rev_fails"] for v in eval_res.values()),
        "total_dropped_bytes_in_eval": sum(v["dropped_bytes"] for v in eval_res.values()),
    }


def _train_arm(
    *,
    name: str,
    tok_path: pathlib.Path,
    train_docs: list[tuple[str, str, int]],
    eval_splits: dict[str, list[str]],
    common_clean_masks: dict[str, list[bool]],
    cfg: ModelConfig,
    device: torch.device,
    use_bf16: bool,
    steps: int,
    eval_steps: set[int],
    ckpt_every: int,
    batch_size: int,
    micro_bs: int,
    eval_batch_size: int,
    lr: float,
    seed: int,
    runs_dir: pathlib.Path,
) -> dict[str, Any]:
    runs_dir.mkdir(parents=True, exist_ok=True)
    out_json = runs_dir / f"{name}.json"
    if out_json.exists():
        data = json.loads(out_json.read_text(encoding="utf-8"))
        print(f"[RESUME] {name} already complete (mix={data['aggregates']['target_mix_nats_per_byte']:.5f})", flush=True)
        return data

    assert batch_size % micro_bs == 0
    grad_accum = batch_size // micro_bs
    seq_len = cfg.max_seq_len
    tok_per_step = batch_size * seq_len
    tok = Tokenizer.from_file(str(tok_path))
    assert tok.get_vocab_size() == cfg.vocab_size
    bos_id = tok.token_to_id("<|endoftext|>")
    if bos_id is None:
        raise RuntimeError(f"{name}: missing <|endoftext|>")

    t_data0 = time.perf_counter()
    stream, data_info = _build_stream_by_tokens(tok, bos_id, train_docs, steps * tok_per_step + 1)
    t_data = time.perf_counter() - t_data0
    print(
        f"[{name}] packed {data_info['train_tokens_seen']:,} toks ({data_info['train_raw_utf8_bytes_seen']:,} raw B, "
        f"{data_info['train_raw_utf8_bytes_seen']/data_info['train_tokens_seen']:.4f} B/tok, "
        f"rev_fails={data_info['train_rev_fails']}) in {t_data:.2f}s",
        flush=True,
    )

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats()
    model = MiniLM(cfg).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    emb_params = model.tok_emb.weight.numel()

    decay_params = [p for _, p in model.named_parameters() if p.ndim >= 2]
    nodecay_params = [p for _, p in model.named_parameters() if p.ndim < 2]
    opt = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": 0.1}, {"params": nodecay_params, "weight_decay": 0.0}],
        lr=lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=(device.type == "cuda"),
    )

    ckpt_path = runs_dir / f"{name}.ckpt.pt"
    start_step = 0
    elapsed_prev = 0.0
    curve: list[dict[str, float]] = []
    trajectory: list[dict[str, Any]] = []
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_step = int(ck["next_step"])
        elapsed_prev = float(ck["elapsed_s"])
        curve = list(ck["curve"])
        trajectory = list(ck["trajectory"])
        print(f"  [RESUME-CKPT] {name} from step {start_step}/{steps} (prev_elapsed={elapsed_prev:.1f}s)", flush=True)

    warmup = max(1, int(0.05 * steps))
    min_lr = lr * 0.1
    block_perm = np.random.default_rng(seed).permutation(steps * batch_size)
    t_train0 = time.perf_counter()

    model.train()
    for step in range(start_step, steps):
        if step < warmup:
            cur_lr = lr * (step + 1) / warmup
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            cur_lr = min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for mb in range(grad_accum):
            b_ids = block_perm[step * batch_size + mb * micro_bs : step * batch_size + (mb + 1) * micro_bs]
            xs = np.empty((micro_bs, seq_len), dtype=np.int64)
            ys = np.empty((micro_bs, seq_len), dtype=np.int64)
            for ri, bid in enumerate(b_ids):
                s0 = int(bid) * seq_len
                ch = stream[s0 : s0 + seq_len + 1]
                xs[ri] = ch[:-1]
                ys[ri] = ch[1:]
            x = torch.from_numpy(xs).to(device, non_blocking=True)
            y = torch.from_numpy(ys).to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(x)
                loss = F.cross_entropy(logits.view(-1, cfg.vocab_size), y.view(-1)) / grad_accum
            loss.backward()
            step_loss += float(loss.detach().cpu())
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        opt.step()

        cur = step + 1
        if cur == 1 or cur % 256 == 0 or cur == steps:
            dt = elapsed_prev + (time.perf_counter() - t_train0)
            tps = (cur * tok_per_step) / max(1e-6, dt)
            curve.append({"step": cur, "loss_nats_per_tok": round(step_loss, 5), "lr": round(cur_lr, 7), "grad_norm": round(grad_norm, 4)})
            print(f"  [{name}] {cur}/{steps} loss={step_loss:.4f} gnorm={grad_norm:.2f} tok/s={tps:,.0f} elapsed={dt:.1f}s", flush=True)

        if cur in eval_steps and cur != steps:
            ev_s, _ = evaluate_nats_per_byte(
                model, tok, bos_id, eval_splits, common_clean_masks, device, use_bf16=use_bf16, eval_batch_size=eval_batch_size
            )
            ag_s = _summarize_aggs(ev_s)
            trajectory.append({
                "step": cur,
                "tokens_seen": cur * tok_per_step,
                "aggregates": ag_s,
                "code_npb": ev_s["tech:code"]["nats_per_byte"],
                "math_npb": ev_s["tech:math_latex"]["nats_per_byte"],
                "tool_npb": ev_s["tech:tool_traces"]["nats_per_byte"],
                "json_npb": ev_s["tech:json"]["nats_per_byte"],
            })
            print(
                f"  [EVAL {name}@{cur}] mix={ag_s['target_mix_nats_per_byte']:.5f} real={ag_s['real_test_byte_weighted_nats_per_byte']:.5f} "
                f"en={ag_s['flores_en_nats_per_byte']:.5f} code={ev_s['tech:code']['nats_per_byte']:.5f} "
                f"math={ev_s['tech:math_latex']['nats_per_byte']:.5f} tool={ev_s['tech:tool_traces']['nats_per_byte']:.5f} "
                f"bn={ag_s['flores_bn_nats_per_byte']:.5f} tl={ag_s['flores_tl_nats_per_byte']:.5f}",
                flush=True,
            )

        if ckpt_every > 0 and cur % ckpt_every == 0 and cur != steps:
            tmp_ck = ckpt_path.with_suffix(".tmp")
            torch.save(
                {
                    "model": model.state_dict(),
                    "opt": opt.state_dict(),
                    "next_step": cur,
                    "elapsed_s": elapsed_prev + (time.perf_counter() - t_train0),
                    "curve": curve,
                    "trajectory": trajectory,
                },
                tmp_ck,
            )
            tmp_ck.replace(ckpt_path)

    total_train_s = elapsed_prev + (time.perf_counter() - t_train0)
    peak_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if device.type == "cuda" else 0.0

    t_eval0 = time.perf_counter()
    eval_res, doc_nlls = evaluate_nats_per_byte(
        model, tok, bos_id, eval_splits, common_clean_masks, device, use_bf16=use_bf16, eval_batch_size=eval_batch_size
    )
    t_eval = time.perf_counter() - t_eval0
    aggs = _summarize_aggs(eval_res)
    trajectory.append({
        "step": steps,
        "tokens_seen": steps * tok_per_step,
        "aggregates": aggs,
        "code_npb": eval_res["tech:code"]["nats_per_byte"],
        "math_npb": eval_res["tech:math_latex"]["nats_per_byte"],
        "tool_npb": eval_res["tech:tool_traces"]["nats_per_byte"],
        "json_npb": eval_res["tech:json"]["nats_per_byte"],
    })

    rec = {
        "arm": name,
        "seed": seed,
        "model_config": asdict(cfg),
        "total_params": total_params,
        "emb_params_tied": emb_params,
        "non_emb_params": total_params - emb_params,
        "device": str(device),
        "bf16": use_bf16,
        "steps": steps,
        "batch_size": batch_size,
        "micro_bs": micro_bs,
        "lr": lr,
        **data_info,
        "train_bytes_per_token": round(data_info["train_raw_utf8_bytes_seen"] / max(1, data_info["train_tokens_seen"]), 4),
        "data_prep_s": round(t_data, 2),
        "train_wall_s": round(total_train_s, 2),
        "eval_wall_s": round(t_eval, 2),
        "train_tok_per_s": round(data_info["train_tokens_seen"] / max(1e-6, total_train_s), 1),
        "train_bytes_per_s": round(data_info["train_raw_utf8_bytes_seen"] / max(1e-6, total_train_s), 1),
        "peak_cuda_mib": peak_mb,
        "train_curve": curve,
        "trajectory": trajectory,
        "aggregates": aggs,
        "eval_splits": eval_res,
        "doc_nlls": doc_nlls,
    }
    runs_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_json.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out_json)
    if ckpt_path.exists():
        ckpt_path.unlink()
    print(
        f"[{name}] DONE mix={aggs['target_mix_nats_per_byte']:.5f} real={aggs['real_test_byte_weighted_nats_per_byte']:.5f} "
        f"en={aggs['flores_en_nats_per_byte']:.5f} code={eval_res['tech:code']['nats_per_byte']:.5f} "
        f"math={eval_res['tech:math_latex']['nats_per_byte']:.5f} tool={eval_res['tech:tool_traces']['nats_per_byte']:.5f} "
        f"bn={aggs['flores_bn_nats_per_byte']:.5f} tl={aggs['flores_tl_nats_per_byte']:.5f} "
        f"train={total_train_s:.1f}s peak={peak_mb}MiB",
        flush=True,
    )
    del model, opt, stream
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return rec


def _paired_diffs(ref_nlls: dict[str, list[float]], arm_nlls: dict[str, list[float]]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for k in ref_nlls:
        a = np.asarray(arm_nlls[k], dtype=np.float64)
        b = np.asarray(ref_nlls[k], dtype=np.float64)
        if len(a) != len(b) or len(a) < 2:
            continue
        diff = a - b
        out[k] = {
            "mean_diff_npb": round(float(diff.mean()), 6),
            "paired_se": round(float(diff.std(ddof=1) / math.sqrt(len(diff))), 6),
            "n_docs": int(len(diff)),
        }
    return out


def _build_floor_scorecard(arms: list[dict[str, Any]], ref_name: str) -> dict[str, Any]:
    ref = next(a for a in arms if a["arm"] == ref_name)
    scorecard: dict[str, Any] = {}
    for a in arms:
        nm = a["arm"]
        if nm == ref_name:
            continue
        def pct(av: float, rv: float) -> float:
            return round((av / rv - 1.0) * 100.0, 2)
        c_d = pct(a["eval_splits"]["tech:code"]["nats_per_byte"], ref["eval_splits"]["tech:code"]["nats_per_byte"])
        m_d = pct(a["eval_splits"]["tech:math_latex"]["nats_per_byte"], ref["eval_splits"]["tech:math_latex"]["nats_per_byte"])
        t_d = pct(a["eval_splits"]["tech:tool_traces"]["nats_per_byte"], ref["eval_splits"]["tech:tool_traces"]["nats_per_byte"])
        j_d = pct(a["eval_splits"]["tech:json"]["nats_per_byte"], ref["eval_splits"]["tech:json"]["nats_per_byte"])
        fl_d = pct(a["aggregates"]["flores_mean_nats_per_byte"], ref["aggregates"]["flores_mean_nats_per_byte"])
        bn_d = pct(a["eval_splits"]["flores:bn"]["nats_per_byte"], ref["eval_splits"]["flores:bn"]["nats_per_byte"])
        tl_d = pct(a["eval_splits"]["flores:tl"]["nats_per_byte"], ref["eval_splits"]["flores:tl"]["nats_per_byte"])
        zh_d = pct(a["eval_splits"]["flores:zh"]["nats_per_byte"], ref["eval_splits"]["flores:zh"]["nats_per_byte"])
        en_d = pct(a["eval_splits"]["flores:en"]["nats_per_byte"], ref["eval_splits"]["flores:en"]["nats_per_byte"])
        mix_d = pct(a["aggregates"]["target_mix_nats_per_byte"], ref["aggregates"]["target_mix_nats_per_byte"])
        real_d = pct(a["aggregates"]["real_test_byte_weighted_nats_per_byte"], ref["aggregates"]["real_test_byte_weighted_nats_per_byte"])
        bytes_d = pct(a["train_raw_utf8_bytes_seen"], ref["train_raw_utf8_bytes_seen"])
        scorecard[nm] = {
            "exposure_bytes_pct_vs_ref": bytes_d,
            "target_mix_pct_vs_ref": mix_d,
            "real_byte_wtd_pct_vs_ref": real_d,
            "floors": {
                "code": {"delta_pct": c_d, "pass_le_1_5pct": c_d <= 1.5},
                "math_latex": {"delta_pct": m_d, "pass_le_1_5pct": m_d <= 1.5},
                "tool_traces": {"delta_pct": t_d, "pass_le_2_0pct": t_d <= 2.0},
                "json": {"delta_pct": j_d, "pass_le_2_0pct": j_d <= 2.0},
                "multilingual_fairness": {
                    "flores11_delta_pct": fl_d,
                    "bn_delta_pct": bn_d,
                    "tl_delta_pct": tl_d,
                    "zh_delta_pct": zh_d,
                    "en_delta_pct": en_d,
                    "pass_flores11_lt_0_and_bn_tl_lt_0": (fl_d < 0.0 and bn_d < 0.0 and tl_d < 0.0),
                },
            },
        }
    return scorecard


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus-root", required=True)
    ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--ref-arm", default="dg_incumbent_49k")
    ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--seed", type=int, default=20261226)
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--n-layers", type=int, default=6)
    ap.add_argument("--n-heads", type=int, default=6)
    ap.add_argument("--d-ff", type=int, default=1024)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--steps", type=int, default=3072)
    ap.add_argument("--eval-steps", default="256,1024,2048,3072")
    ap.add_argument("--ckpt-every", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--micro-bs", type=int, default=8)
    ap.add_argument("--eval-batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--wiki-eval-cap", type=int, default=200_000)
    ap.add_argument("--tech-eval-cap", type=int, default=300_000)
    args = ap.parse_args()

    torch.set_float32_matmul_precision("high")
    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    use_bf16 = bool(args.bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())
    cfg = ModelConfig(
        vocab_size=49152,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        max_seq_len=args.seq_len,
    )
    arm_specs = [(s.split("=", 1)[0], pathlib.Path(s.split("=", 1)[1])) for s in args.arm]
    eval_steps = {int(x.strip()) for x in args.eval_steps.split(",") if x.strip()}
    runs_dir = pathlib.Path(args.runs_dir)
    corpus_root = pathlib.Path(args.corpus_root)

    eval_splits = _load_eval_splits(corpus_root, wiki_cap=args.wiki_eval_cap, tech_cap=args.tech_eval_cap)
    common_clean_masks, eval_roundtrip_audit = _compute_common_clean_masks(eval_splits, arm_specs)
    total_eval_b = sum(sum(len(d.encode("utf-8")) for d in ds) for ds in eval_splits.values())
    common_clean_b = sum(
        sum(len(d.encode("utf-8")) for d, m in zip(eval_splits[k], common_clean_masks[k]) if m) for k in eval_splits
    )
    print(f"Eval splits={len(eval_splits)}, raw_B={total_eval_b:,}, common_clean_B={common_clean_b:,}, audit={eval_roundtrip_audit}", flush=True)

    t0 = time.perf_counter()
    train_docs = _load_full_shuffled_docs(corpus_root / "train", seed=args.seed)
    print(f"Loaded FULL corpus: {len(train_docs):,} docs ({sum(x[2] for x in train_docs):,} B) in {time.perf_counter()-t0:.2f}s", flush=True)

    all_arms: list[dict[str, Any]] = []
    for name, path in arm_specs:
        r = _train_arm(
            name=name,
            tok_path=path,
            train_docs=train_docs,
            eval_splits=eval_splits,
            common_clean_masks=common_clean_masks,
            cfg=cfg,
            device=device,
            use_bf16=use_bf16,
            steps=args.steps,
            eval_steps=eval_steps,
            ckpt_every=args.ckpt_every,
            batch_size=args.batch_size,
            micro_bs=args.micro_bs,
            eval_batch_size=args.eval_batch_size,
            lr=args.lr,
            seed=args.seed,
            runs_dir=runs_dir,
        )
        all_arms.append(r)

    ref_r = next(a for a in all_arms if a["arm"] == args.ref_arm)
    paired = {
        f"{a['arm']}_minus_{args.ref_arm}": _paired_diffs(ref_r["doc_nlls"], a["doc_nlls"])
        for a in all_arms
        if a["arm"] != args.ref_arm
    }
    compact_arms = [{k: v for k, v in a.items() if k != "doc_nlls"} for a in all_arms]
    scorecard = _build_floor_scorecard(compact_arms, args.ref_arm)

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "config": {k: v for k, v in vars(args).items() if k not in ("corpus_root", "runs_dir", "out", "arm")},
                "eval_roundtrip_audit": eval_roundtrip_audit,
                "eval_total_raw_bytes": total_eval_b,
                "eval_common_clean_bytes": common_clean_b,
                "floor_scorecard_vs_ref": scorecard,
                "paired_diffs_vs_ref": paired,
                "arms": compact_arms,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Wrote tok04 summary to {out}", flush=True)


if __name__ == "__main__":
    main()
