"""Matched-architecture, equal-compute step-0 causal Transformer pretrainer & nats/UTF-8-byte evaluator.

Every tokenizer arm trains the EXACT same Transformer architecture (V=49,152, d=512, L=6, H=8, d_ff=1536,
tied emb/LM head, RMSNorm, RoPE, SwiGLU) from the EXACT same random initialization, optimizer, LR schedule,
and shuffled document order, for the EXACT same number of training tokens (= equal FLOPs).

Evaluation scores the EXACT same held-out raw UTF-8 byte strings across every arm using sliding-window
context (covering 100% of every document with zero truncation bias favoring higher-B/tok tokenizers),
reporting:
- nats / UTF-8 byte (primary cross-tokenizer metric)
- nats / token (training sanity only)
- paired document-level SE vs reference arm (dg_incumbent_49k)
- effective UTF-8 bytes seen during equal-FLOP training
"""

from __future__ import annotations

import argparse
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
    d_model: int = 512
    n_layers: int = 6
    n_heads: int = 8
    d_ff: int = 1536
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
    # x: (B, H, T, D)
    T = x.size(2)
    c = cos[:T].unsqueeze(0).unsqueeze(0).to(x.dtype)
    s = sin[:T].unsqueeze(0).unsqueeze(0).to(x.dtype)
    x1, x2 = x[..., ::2], x[..., 1::2]
    y1 = x1 * c - x2 * s
    y2 = x1 * s + x2 * c
    return torch.stack((y1, y2), dim=-1).flatten(-2)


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
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x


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
        x = self.norm_f(x)
        return F.linear(x, self.tok_emb.weight)  # tied emb / LM head


def _load_shuffled_train_docs(
    train_dir: pathlib.Path,
    needed_bytes_est: int,
    seed: int,
) -> list[tuple[str, str, int]]:
    """Sequentially load a deterministic stratified subset (zero random seeks), then shuffle in RAM."""
    import hashlib

    total_dir_bytes = sum((train_dir / fn).stat().st_size for fn in TRAIN_FILES)
    # Use generous margin so every arm sees strictly identical shuffled doc order without exhausting stream.
    keep_frac = min(1.0, max(0.35, (needed_bytes_est * 1.45) / max(1, total_dir_bytes)))
    keep_mod = int(round(keep_frac * 1000))
    docs: list[tuple[str, str, int]] = []
    for fn in TRAIN_FILES:
        p = train_dir / fn
        with p.open("r", encoding="utf-8", buffering=4 * 1024 * 1024) as fh:
            for idx, line in enumerate(fh):
                if not line.strip():
                    continue
                if keep_mod < 1000:
                    h = int(hashlib.blake2b(f"{fn}:{idx}".encode("utf-8"), digest_size=2).hexdigest(), 16) % 1000
                    if h >= keep_mod:
                        continue
                txt = json.loads(line)["text"]
                docs.append((fn, txt, len(txt.encode("utf-8"))))
    rng = random.Random(seed)
    rng.shuffle(docs)
    return docs


def _build_token_stream(
    tok: Tokenizer,
    bos_id: int,
    docs: list[tuple[str, str, int]],
    needed_tokens: int,
) -> tuple[np.ndarray, int, int, dict[str, int]]:
    """Encode docs in deterministic shuffled order until `needed_tokens` tokens are collected."""
    chunks: list[np.ndarray] = []
    total_toks = 0
    total_bytes = 0
    docs_seen = 0
    bytes_by_file: dict[str, int] = {fn: 0 for fn in TRAIN_FILES}

    for i in range(0, len(docs), 256):
        batch = docs[i : i + 256]
        encs = tok.encode_batch([b[1] for b in batch], add_special_tokens=False)
        for (fn, _, bl), enc in zip(batch, encs):
            if total_toks >= needed_tokens:
                break
            ids = enc.ids
            arr = np.empty(len(ids) + 1, dtype=np.uint16)
            arr[0] = bos_id
            if ids:
                arr[1:] = ids
            take = min(len(arr), needed_tokens - total_toks)
            chunks.append(arr[:take])
            frac_bytes = bl if take == len(arr) else int(round(bl * max(0, take - 1) / max(1, len(ids))))
            total_toks += take
            total_bytes += frac_bytes
            bytes_by_file[fn] += frac_bytes
            docs_seen += 1
        if total_toks >= needed_tokens:
            break

    if total_toks < needed_tokens:
        raise RuntimeError(f"corpus subset produced only {total_toks} tokens < needed {needed_tokens}")
    return np.concatenate(chunks, axis=0), total_bytes, docs_seen, bytes_by_file


def _load_eval_splits(
    corpus_root: pathlib.Path,
    wiki_cap: int = 250_000,
    tech_cap: int = 400_000,
    flores_docs: int = 0,
) -> dict[str, list[str]]:
    """Load exact identical raw UTF-8 document lists across all arms."""
    splits: dict[str, list[str]] = {}
    for lg in LANGS:
        p = corpus_root / "test_flores" / f"{lg}.jsonl"
        lines = [json.loads(l)["text"] for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        if flores_docs > 0:
            lines = lines[:flores_docs]
        splits[f"flores:{lg}"] = lines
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


@torch.no_grad()
def evaluate_nats_per_byte(
    model: MiniLM,
    tok: Tokenizer,
    bos_id: int,
    eval_splits: dict[str, list[str]],
    device: torch.device,
    use_bf16: bool,
    eval_batch_size: int = 32,
    eval_stride: int = 0,
) -> tuple[dict[str, Any], dict[str, list[float]]]:
    """Exact window evaluation covering 100% of every held-out document's UTF-8 bytes."""
    model.eval()
    seq_len = model.cfg.max_seq_len
    stride = eval_stride if eval_stride > 0 else seq_len
    results: dict[str, Any] = {}
    doc_nlls_out: dict[str, list[float]] = {}

    for sname, docs in eval_splits.items():
        # Build all windows with (doc_idx, input_ids, target_start_offset_in_window).
        windows: list[tuple[int, list[int], int]] = []
        doc_bytes = [len(d.encode("utf-8")) for d in docs]
        doc_toks = [0] * len(docs)
        rev_fails = 0
        encs = tok.encode_batch(docs, add_special_tokens=False)
        for di, (d, enc) in enumerate(zip(docs, encs)):
            ids = enc.ids
            doc_toks[di] = len(ids)
            if tok.decode(ids, skip_special_tokens=False) != d:
                rev_fails += 1
            full = [bos_id] + ids
            if len(full) <= 1:
                continue
            if len(full) <= seq_len + 1:
                windows.append((di, full, 0))
            else:
                start = 0
                prev_end = 0
                while start < len(full) - 1:
                    end = min(len(full), start + seq_len + 1)
                    win = full[start:end]
                    score_from = prev_end - start  # target positions relative to targets=win[1:]
                    windows.append((di, win, score_from))
                    prev_end = end - 1
                    if end == len(full):
                        break
                    start += stride

        # Sort windows by length to eliminate wasted padding on short FLORES sentences (exact math).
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
        tot_b = sum(doc_bytes)
        tot_t = sum(doc_toks)
        results[sname] = {
            "docs": len(docs),
            "utf8_bytes": tot_b,
            "tokens": tot_t,
            "bytes_per_token": round(tot_b / max(1, tot_t), 4),
            "total_nll_nats": round(tot_nll, 4),
            "nats_per_byte": round(tot_nll / max(1, tot_b), 6),
            "bits_per_byte": round((tot_nll / math.log(2.0)) / max(1, tot_b), 6),
            "nats_per_token": round(tot_nll / max(1, tot_t), 6),
            "rev_fails": rev_fails,
        }
        doc_nlls_out[sname] = [round(v / max(1, b), 6) for v, b in zip(doc_nll, doc_bytes)]

    model.train()
    return results, doc_nlls_out


def train_and_eval_arm(
    name: str,
    tok_path: pathlib.Path,
    train_docs: list[tuple[str, str, int]],
    eval_splits: dict[str, list[str]],
    cfg: ModelConfig,
    device: torch.device,
    steps: int,
    batch_size: int,
    micro_bs: int,
    lr: float,
    seed: int,
    use_bf16: bool,
    eval_batch_size: int,
    eval_stride: int = 0,
) -> tuple[dict[str, Any], dict[str, list[float]]]:
    assert batch_size % micro_bs == 0
    grad_accum = batch_size // micro_bs
    tok = Tokenizer.from_file(str(tok_path))
    assert tok.get_vocab_size() == cfg.vocab_size, f"{name}: vocab {tok.get_vocab_size()} != {cfg.vocab_size}"
    bos_id = tok.token_to_id("<|endoftext|>")
    if bos_id is None:
        raise RuntimeError(f"{name}: missing <|endoftext|> token")

    needed_tokens = steps * batch_size * cfg.max_seq_len + 1
    t_data0 = time.perf_counter()
    stream, bytes_seen, docs_seen, bytes_by_file = _build_token_stream(
        tok, bos_id, train_docs, needed_tokens
    )
    t_data = time.perf_counter() - t_data0
    print(
        f"[{name}] packed {len(stream):,} tokens ({bytes_seen:,} UTF-8 B, {docs_seen} docs) in {t_data:.2f}s",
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

    warmup = max(1, int(0.10 * steps))
    min_lr = lr * 0.1
    seq_len = cfg.max_seq_len
    tok_per_step = batch_size * seq_len
    n_blocks = steps * batch_size
    # Permute fixed-length blocks across the single-pass stream so every step mixes languages & domains.
    block_perm = np.random.default_rng(seed).permutation(n_blocks)
    curve: list[dict[str, float]] = []
    t_train0 = time.perf_counter()

    model.train()
    for step in range(steps):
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

        if step == 0 or (step + 1) % max(1, steps // 8) == 0 or step == steps - 1:
            dt = time.perf_counter() - t_train0
            tps = ((step + 1) * tok_per_step) / max(1e-6, dt)
            curve.append({"step": step + 1, "loss_nats_per_tok": round(step_loss, 5), "lr": round(cur_lr, 7), "grad_norm": round(grad_norm, 4)})
            print(
                f"  [{name}] step {step+1}/{steps} loss={step_loss:.4f} lr={cur_lr:.2e} "
                f"gnorm={grad_norm:.2f} tok/s={tps:,.0f} elapsed={dt:.1f}s",
                flush=True,
            )

    t_train = time.perf_counter() - t_train0
    peak_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if device.type == "cuda" else 0.0

    t_eval0 = time.perf_counter()
    eval_res, doc_nlls = evaluate_nats_per_byte(
        model, tok, bos_id, eval_splits, device, use_bf16=use_bf16, eval_batch_size=eval_batch_size, eval_stride=eval_stride
    )
    t_eval = time.perf_counter() - t_eval0

    # Aggregate summaries.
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
    mix_npb = sum(w * eval_res[k]["nats_per_byte"] for k, w in mix_weights.items())
    # Exact corpus-weighted test bytes across all wiki+tech (excluding synthetic annotations).
    real_keys = [f"wiki:{lg}" for lg in LANGS] + [f"tech:{d}" for d in ["code", "json", "tool_traces", "math_latex"]]
    all_nll = sum(eval_res[k]["total_nll_nats"] for k in real_keys)
    all_bytes = sum(eval_res[k]["utf8_bytes"] for k in real_keys)

    summary = {
        "arm": name,
        "model_config": asdict(cfg),
        "total_params": total_params,
        "emb_params_tied": emb_params,
        "non_emb_params": total_params - emb_params,
        "device": str(device),
        "bf16": use_bf16,
        "seed": seed,
        "steps": steps,
        "batch_size": batch_size,
        "micro_bs": micro_bs,
        "lr": lr,
        "train_tokens_seen": steps * tok_per_step,
        "train_utf8_bytes_seen": bytes_seen,
        "train_bytes_per_token": round(bytes_seen / max(1, steps * tok_per_step), 4),
        "train_docs_seen": docs_seen,
        "train_bytes_by_file": bytes_by_file,
        "data_prep_s": round(t_data, 2),
        "train_wall_s": round(t_train, 2),
        "eval_wall_s": round(t_eval, 2),
        "train_tok_per_s": round((steps * tok_per_step) / max(1e-6, t_train), 1),
        "train_bytes_per_s": round(bytes_seen / max(1e-6, t_train), 1),
        "peak_cuda_mib": peak_mb,
        "train_curve": curve,
        "aggregates": {
            "flores_mean_nats_per_byte": round(sum(flores_npb) / len(flores_npb), 6),
            "flores_en_nats_per_byte": eval_res["flores:en"]["nats_per_byte"],
            "flores_bn_nats_per_byte": eval_res["flores:bn"]["nats_per_byte"],
            "flores_tl_nats_per_byte": eval_res["flores:tl"]["nats_per_byte"],
            "wiki_mean_nats_per_byte": round(sum(wiki_npb) / len(wiki_npb), 6),
            "tech_mean_nats_per_byte": round(sum(tech_npb) / len(tech_npb), 6),
            "target_mix_nats_per_byte": round(mix_npb, 6),
            "real_test_byte_weighted_nats_per_byte": round(all_nll / max(1, all_bytes), 6),
            "total_rev_fails_in_eval": sum(v["rev_fails"] for v in eval_res.values()),
        },
        "eval_splits": eval_res,
    }
    print(
        f"[{name}] DONE: mix_npb={summary['aggregates']['target_mix_nats_per_byte']:.5f} "
        f"flores11={summary['aggregates']['flores_mean_nats_per_byte']:.5f} "
        f"en={summary['aggregates']['flores_en_nats_per_byte']:.5f} "
        f"bn={summary['aggregates']['flores_bn_nats_per_byte']:.5f} "
        f"tl={summary['aggregates']['flores_tl_nats_per_byte']:.5f} "
        f"code={eval_res['tech:code']['nats_per_byte']:.5f} "
        f"bytes_seen={bytes_seen:,} ({summary['train_bytes_per_token']} B/tok) "
        f"train={t_train:.1f}s peak={peak_mb}MiB",
        flush=True,
    )
    del model, opt, stream
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary, doc_nlls


def _paired_diffs(ref_nlls: dict[str, list[float]], arm_nlls: dict[str, list[float]]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for k in ref_nlls:
        a = np.asarray(arm_nlls[k], dtype=np.float64)
        b = np.asarray(ref_nlls[k], dtype=np.float64)
        if len(a) != len(b) or len(a) < 2:
            continue
        diff = a - b
        mean_d = float(diff.mean())
        se = float(diff.std(ddof=1) / math.sqrt(len(diff)))
        out[k] = {"mean_diff_npb": round(mean_d, 6), "paired_se": round(se, 6), "n_docs": int(len(diff))}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus-root", required=True)
    ap.add_argument("--arm", action="append", required=True, help="name=path_to_tokenizer.json")
    ap.add_argument("--ref-arm", default="dg_incumbent_49k")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--n-layers", type=int, default=6)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--d-ff", type=int, default=1536)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--micro-bs", type=int, default=32)
    ap.add_argument("--eval-batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--seed", type=int, default=20261225)
    ap.add_argument("--wiki-eval-cap", type=int, default=250_000)
    ap.add_argument("--tech-eval-cap", type=int, default=400_000)
    ap.add_argument("--flores-eval-docs", type=int, default=0)
    ap.add_argument("--eval-stride", type=int, default=0)
    ap.add_argument("--cpu-threads", type=int, default=0)
    args = ap.parse_args()

    if args.cpu_threads > 0:
        torch.set_num_threads(args.cpu_threads)
    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    cpu_bf16_ok = hasattr(torch.cpu, "_is_avx512_bf16_supported") and bool(torch.cpu._is_avx512_bf16_supported())
    use_bf16 = bool(
        args.bf16
        and (
            (device.type == "cuda" and torch.cuda.is_bf16_supported())
            or (device.type == "cpu" and cpu_bf16_ok)
        )
    )
    cfg = ModelConfig(
        vocab_size=49152,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        max_seq_len=args.seq_len,
    )
    corpus_root = pathlib.Path(args.corpus_root)
    eval_splits = _load_eval_splits(
        corpus_root,
        wiki_cap=args.wiki_eval_cap,
        tech_cap=args.tech_eval_cap,
        flores_docs=args.flores_eval_docs,
    )
    total_eval_bytes = sum(sum(len(d.encode("utf-8")) for d in ds) for ds in eval_splits.values())
    needed_toks = args.steps * args.batch_size * args.seq_len + 1
    t_load0 = time.perf_counter()
    # Keep subset bounded for small CPU pilot runs while remaining strictly > 1 epoch of max B/tok arm.
    train_docs = _load_shuffled_train_docs(corpus_root / "train", needed_bytes_est=max(needed_toks * 6, 12_000_000), seed=args.seed)
    print(
        f"Loaded {len(train_docs):,} shuffled train docs ({sum(x[2] for x in train_docs):,} B) in {time.perf_counter()-t_load0:.2f}s; "
        f"{len(eval_splits)} eval splits ({total_eval_bytes:,} B); device={device} bf16={use_bf16}",
        flush=True,
    )

    summaries: list[dict[str, Any]] = []
    all_doc_nlls: dict[str, dict[str, list[float]]] = {}
    for spec in args.arm:
        name, path_str = spec.split("=", 1)
        summary, doc_nlls = train_and_eval_arm(
            name=name,
            tok_path=pathlib.Path(path_str),
            train_docs=train_docs,
            eval_splits=eval_splits,
            cfg=cfg,
            device=device,
            steps=args.steps,
            batch_size=args.batch_size,
            micro_bs=args.micro_bs,
            lr=args.lr,
            seed=args.seed,
            use_bf16=use_bf16,
            eval_batch_size=args.eval_batch_size,
            eval_stride=args.eval_stride,
        )
        summaries.append(summary)
        all_doc_nlls[name] = doc_nlls

    paired: dict[str, Any] = {}
    if args.ref_arm in all_doc_nlls:
        ref = all_doc_nlls[args.ref_arm]
        for s in summaries:
            nm = s["arm"]
            if nm == args.ref_arm:
                continue
            paired[f"{nm}_minus_{args.ref_arm}"] = _paired_diffs(ref, all_doc_nlls[nm])

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"config": vars(args), "arms": summaries, "paired_diffs_vs_ref": paired}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote LM receipt to {out}", flush=True)


if __name__ == "__main__":
    main()
