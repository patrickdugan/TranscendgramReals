"""Standalone H100-optimized trainer for ALEPH-SFT-SCALE-03 (`PrimeRLLoRAMuon`, 8K BF16, FP32 masters).

Zero external repo imports — self-contained exact copy of `TiedAlephModel` (`ALEPH_SCHEDULE_R2`),
`FP32MasterLoRA` (BF16 GEMMs, FP32 master weights), and `PrimeRLLoRAMuon` (`update_rms=0.18`,
`beta=0.95`, 5-step BF16 Newton-Schulz, FP32 momentum).
Verifies all SHA-256 pins before training, saves exact `2m/5m/10m/20m/30m` + `final` adapters,
and optionally uploads all outputs to a private Hugging Face model repo.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import pathlib
import signal
import sys
import time
from collections import Counter
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

ALEPH_SCHEDULE_R2: tuple[int, ...] = (0,) + tuple(range(1, 11)) + tuple(range(1, 11)) + (11, 12, 13)
EXPECTED_PARENT_SHA = "cca5dc2d35a6c2d7eede0fa99f57dd5d00978594de85c433b4dc07c78337b271"
EXPECTED_INIT_SHA = "c00414b65aafbc1572300de802fc99425728bac8810ac039816b156b1f2098b8"
EXPECTED_IDS_SHA = "cfd5f0f1f07e3f8367ad6ddfdea9a2a33b4f9e82b6c5f8dbfa4697c27977a5c3"
EXPECTED_MSK_SHA = "7cc5ed76eedd25d048f39228e8e389e9806c8a263b3712ec7f1eece0b1f3d114"


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(4 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return ((xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)) * w.float()).to(x.dtype)


def _apply_rope_interleaved(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


class FP32MasterLoRA(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, rank: int = 16, alpha: float = 32.0) -> None:
        super().__init__()
        self.A = nn.Parameter(torch.empty((rank, in_dim), dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros((out_dim, rank), dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = float(alpha) / float(rank)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(F.linear(x, self.A.to(x.dtype)), self.B.to(x.dtype)) * self.scale


class TiedAlephBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, n_kv_heads: int, ff_dim: int, dtype: torch.dtype) -> None:
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = dim // n_heads
        self.kv_groups = n_heads // n_kv_heads
        self.n1 = nn.Parameter(torch.ones(dim, dtype=dtype))
        self.n2 = nn.Parameter(torch.ones(dim, dtype=dtype))
        self.q = nn.Parameter(torch.empty(dim, dim, dtype=dtype))
        self.kp = nn.Parameter(torch.empty(n_kv_heads * self.head_dim, dim, dtype=dtype))
        self.v = nn.Parameter(torch.empty(n_kv_heads * self.head_dim, dim, dtype=dtype))
        self.o = nn.Parameter(torch.empty(dim, dim, dtype=dtype))
        self.gate = nn.Parameter(torch.empty(ff_dim, dim, dtype=dtype))
        self.up = nn.Parameter(torch.empty(ff_dim, dim, dtype=dtype))
        self.down = nn.Parameter(torch.empty(dim, ff_dim, dtype=dtype))

    @staticmethod
    def _lin(x: torch.Tensor, w: torch.Tensor, lora: FP32MasterLoRA | None) -> torch.Tensor:
        y = F.linear(x, w)
        return y + lora(x) if lora is not None else y

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        slot_loras: Mapping[str, FP32MasterLoRA],
        eps: float = 1e-6,
    ) -> torch.Tensor:
        b, s, d = x.shape
        h = _rms_norm(x, self.n1, eps)
        q = self._lin(h, self.q, slot_loras["q"]).view(b, s, self.n_heads, self.head_dim).transpose(1, 2)
        k = self._lin(h, self.kp, slot_loras["kp"]).view(b, s, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self._lin(h, self.v, slot_loras["v"]).view(b, s, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q = _apply_rope_interleaved(q, cos, sin)
        k = _apply_rope_interleaved(k, cos, sin)
        ay = F.scaled_dot_product_attention(
            q,
            k.repeat_interleave(self.kv_groups, dim=1),
            v.repeat_interleave(self.kv_groups, dim=1),
            is_causal=True,
        )
        x = x + self._lin(ay.transpose(1, 2).contiguous().view(b, s, d), self.o, slot_loras["o"])
        h2 = _rms_norm(x, self.n2, eps)
        g = self._lin(h2, self.gate, slot_loras["gate"])
        u = self._lin(h2, self.up, slot_loras["up"])
        return x + self._lin(F.silu(g) * u, self.down, slot_loras["down"])


class TiedAlephModel(nn.Module):
    def __init__(self, max_seq_len: int = 8192, grad_checkpoint: bool = False) -> None:
        super().__init__()
        self.dim = 2048
        self.head_dim = 128
        self.norm_eps = 1e-6
        self.grad_checkpoint = bool(grad_checkpoint)
        self.embed = nn.Parameter(torch.empty(49152, 2048, dtype=torch.bfloat16))
        self.norm = nn.Parameter(torch.ones(2048, dtype=torch.bfloat16))
        self.blocks = nn.ModuleList([
            TiedAlephBlock(2048, 16, 4, 8960 if 1 <= i <= 10 else 8192, dtype=torch.bfloat16)
            for i in range(14)
        ])
        inv_freq = 1.0 / (1_000_000.0 ** (torch.arange(0, 128, 2, dtype=torch.float32) / 128.0))
        pos = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        self.register_buffer("cos_table", freqs.cos().to(torch.bfloat16), persistent=False)
        self.register_buffer("sin_table", freqs.sin().to(torch.bfloat16), persistent=False)
        for p in self.parameters():
            p.requires_grad_(False)
        self.loras = nn.ModuleDict()
        for slot, bi in enumerate(ALEPH_SCHEDULE_R2):
            ff = self.blocks[bi].gate.shape[0]
            shapes = {
                "q": (2048, 2048), "kp": (2048, 512), "v": (2048, 512), "o": (2048, 2048),
                "gate": (2048, ff), "up": (2048, ff), "down": (ff, 2048),
            }
            for pk, (in_d, out_d) in shapes.items():
                self.loras[f"s{slot}_{pk}"] = FP32MasterLoRA(in_d, out_d, rank=16, alpha=32.0)

    def _slot_loras(self, slot: int) -> dict[str, FP32MasterLoRA]:
        return {pk: self.loras[f"s{slot}_{pk}"] for pk in ("q", "kp", "v", "o", "gate", "up", "down")}  # type: ignore[misc]

    def forward_hidden(self, inp: torch.Tensor) -> torch.Tensor:
        b, s = inp.shape
        pos = torch.arange(s, device=inp.device, dtype=torch.long).unsqueeze(0).expand(b, -1)
        cos = self.cos_table[pos].unsqueeze(1)
        sin = self.sin_table[pos].unsqueeze(1)
        x = F.embedding(inp, self.embed)
        for slot, bi in enumerate(ALEPH_SCHEDULE_R2):
            blk, sl = self.blocks[bi], self._slot_loras(slot)
            if self.grad_checkpoint and x.requires_grad:
                x = torch.utils.checkpoint.checkpoint(
                    lambda z, _b=blk, _s=sl: _b(z, cos, sin, _s, self.norm_eps),
                    x, use_reentrant=False,
                )
            else:
                x = blk(x, cos, sin, sl, self.norm_eps)
        return x


@torch.no_grad()
def newton_schulz_default_bf16(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.to(dtype=torch.bfloat16)
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.mT
    X = X / X.norm().clamp_min(eps)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.mT
    return X


class PrimeRLLoRAMuon(torch.optim.Optimizer):
    def __init__(self, named_params: list[tuple[str, nn.Parameter]], *, lr: float, update_rms: float = 0.18, muon_beta: float = 0.95, ns_steps: int = 5, weight_decay: float = 0.0) -> None:
        muon_params = [p for _, p in named_params if p.requires_grad and p.ndim == 2]
        adam_params = [p for _, p in named_params if p.requires_grad and p.ndim != 2]
        groups = [
            {"kind": "muon", "params": muon_params, "lr": float(lr), "beta": float(muon_beta), "weight_decay": float(weight_decay)},
            {"kind": "adamw", "params": adam_params, "lr": float(lr), "weight_decay": float(weight_decay)},
        ]
        self.update_rms = float(update_rms)
        self.ns_steps = int(ns_steps)
        self.n_muon_tensors = len(muon_params)
        self.n_adam_tensors = len(adam_params)
        self.last_upd_rms_mean = 0.0
        self.last_upd_rms_max = 0.0
        super().__init__(groups, {"lr": float(lr), "weight_decay": float(weight_decay)})

    @torch.no_grad()
    def step(self, closure=None):
        rms_vals: list[float] = []
        for group in self.param_groups:
            if not group["params"]:
                continue
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            beta = float(group["beta"])
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.float()
                st = self.state[p]
                if not st:
                    st["step"] = 0
                    st["momentum_buffer"] = torch.zeros_like(p, dtype=torch.float32)
                st["step"] += 1
                m = st["momentum_buffer"]
                m.mul_(beta).add_(g, alpha=1.0 - beta)
                buf = g.mul(1.0 - beta).add(m, alpha=beta)
                if float(buf.norm().item()) < 1e-12:
                    continue
                u = newton_schulz_default_bf16(buf, steps=self.ns_steps).float()
                scale = self.update_rms * math.sqrt(max(p.size(0), p.size(1)))
                upd = u * scale
                rms_vals.append(float(upd.norm().item() / math.sqrt(max(1, upd.numel()))))
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(upd.to(p.dtype), alpha=-lr)
        if rms_vals:
            self.last_upd_rms_mean = round(sum(rms_vals) / len(rms_vals), 5)
            self.last_upd_rms_max = round(max(rms_vals), 5)


def ce_sum_chunked(model: TiedAlephModel, hidden: torch.Tensor, lbl: torch.Tensor, chunk: int = 4096) -> tuple[torch.Tensor, int]:
    flat_h = hidden.reshape(-1, hidden.size(-1))
    flat_y = lbl.reshape(-1)
    vp = torch.nonzero(flat_y != -100, as_tuple=False).squeeze(-1)
    if vp.numel() == 0:
        return hidden.sum() * 0.0, 0
    hs, ys = flat_h[vp], flat_y[vp]
    tot = torch.zeros((), dtype=torch.float32, device=hidden.device)
    for c0 in range(0, int(ys.numel()), chunk):
        hc, yc = hs[c0 : c0 + chunk], ys[c0 : c0 + chunk]

        def _c(_h: torch.Tensor, _y: torch.Tensor) -> torch.Tensor:
            return F.cross_entropy(F.linear(_rms_norm(_h, model.norm, model.norm_eps), model.embed).float(), _y, reduction="sum")

        tot = tot + torch.utils.checkpoint.checkpoint(_c, hc, yc, use_reentrant=False)
    return tot, int(ys.numel())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm-id", default="aleph_sft_scale_03_muon_h100")
    ap.add_argument("--parent-weights", type=pathlib.Path, required=True)
    ap.add_argument("--init-adapter", type=pathlib.Path, required=True)
    ap.add_argument("--pack-dir", type=pathlib.Path, required=True)
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--micro-bs", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--ce-chunk", type=int, default=4096)
    ap.add_argument("--grad-checkpoint", action="store_true", default=False)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup-steps", type=int, default=50)
    ap.add_argument("--update-rms", type=float, default=0.18)
    ap.add_argument("--muon-beta", type=float, default=0.95)
    ap.add_argument("--ns-steps", type=int, default=5)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--milestones", default="2000000,5000000,10000000,20000000,30000000")
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261229)
    ap.add_argument("--upload-repo", default="", help="Optional HF private model repo to upload checkpoints & receipt")
    ap.add_argument("--expect-parent-sha", default="")
    ap.add_argument("--expect-init-sha", default="")
    ap.add_argument("--expect-ids-sha", default="")
    ap.add_argument("--expect-msk-sha", default="")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(args.seed)

    # Fail-closed SHA-256 verification
    p_sha = sha256_file(args.parent_weights)
    i_sha = sha256_file(args.init_adapter)
    ids_p = args.pack_dir / "input_ids.npy"
    msk_p = args.pack_dir / "loss_mask.npy"
    ids_sha = sha256_file(ids_p)
    msk_sha = sha256_file(msk_p)
    want_p = args.expect_parent_sha or EXPECTED_PARENT_SHA
    want_i = args.expect_init_sha or EXPECTED_INIT_SHA
    want_ids = args.expect_ids_sha or EXPECTED_IDS_SHA
    want_msk = args.expect_msk_sha or EXPECTED_MSK_SHA
    assert p_sha == want_p, f"Parent SHA mismatch: {p_sha}"
    assert i_sha == want_i, f"Init SHA mismatch: {i_sha}"
    assert ids_sha == want_ids, f"input_ids SHA mismatch: {ids_sha}"
    assert msk_sha == want_msk, f"loss_mask SHA mismatch: {msk_sha}"
    print(f"[h100] SHA_OK parent={p_sha[:12]} init={i_sha[:12]} ids={ids_sha[:12]} msk={msk_sha[:12]}", flush=True)

    pack_man = json.loads((args.pack_dir / "manifest.json").read_text(encoding="utf-8"))
    ids_arr = np.load(ids_p, mmap_mode="r")
    msk_arr = np.load(msk_p, mmap_mode="r")
    n_packs, seq_len = ids_arr.shape
    bin_meta = json.loads((args.pack_dir / "pack_bin_meta.json").read_text(encoding="utf-8"))
    packs_per_step = args.micro_bs * args.grad_accum
    total_steps = math.ceil(n_packs / packs_per_step)
    target_sup_total = int(pack_man["pack_stats"]["supervised_tokens_shifted_labels"])
    milestones = sorted({int(x.strip()) for x in args.milestones.split(",") if x.strip()})

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    gpu_name = torch.cuda.get_device_name(device)
    gpu_mem_gb = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)

    sd = load_file(str(args.parent_weights), device="cpu")
    model = TiedAlephModel(max_seq_len=seq_len, grad_checkpoint=args.grad_checkpoint)
    with torch.no_grad():
        model.embed.copy_(sd["embed.weight"])
        model.norm.copy_(sd["norm.weight"])
        for i in range(14):
            blk = model.blocks[i]
            for a in ("n1", "n2", "q", "kp", "v", "o", "gate", "up", "down"):
                getattr(blk, a).copy_(sd[f"blocks.{i}.{a}.weight"])
    del sd
    model.loras.load_state_dict(load_file(str(args.init_adapter), device="cpu"), strict=True)
    model = model.to(device)

    named_trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    trainable = [p for _, p in named_trainable]
    opt = PrimeRLLoRAMuon(named_trainable, lr=args.lr, update_rms=args.update_rms, muon_beta=args.muon_beta, ns_steps=args.ns_steps, weight_decay=args.weight_decay)

    def _lr_at(s1: int) -> float:
        if s1 <= args.warmup_steps:
            return args.lr * (s1 / max(1, args.warmup_steps))
        prog = min(1.0, max(0.0, (s1 - args.warmup_steps) / max(1, total_steps - args.warmup_steps)))
        return args.lr * (args.min_lr_ratio + (1.0 - args.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))

    ckpt_p = args.out_dir / "latest_ckpt.pt"
    step = cursor = sup_seen = pos_seen = 0
    prior_wall_s = 0.0
    saved_milestones: list[dict[str, Any]] = []
    done_ms: set[int] = set()
    loss_log: list[dict[str, Any]] = []
    domain_sup: Counter[str] = Counter()

    if ckpt_p.is_file():
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        assert ck["pack_ids_sha256"] == ids_sha and ck["pack_msk_sha256"] == msk_sha
        model.loras.load_state_dict(ck["lora_state"], strict=True)
        opt.load_state_dict(ck["opt_state"])
        step, cursor, sup_seen, pos_seen = int(ck["step"]), int(ck["cursor"]), int(ck["sup_seen"]), int(ck["pos_seen"])
        prior_wall_s = float(ck.get("total_wall_s", 0.0))
        saved_milestones = list(ck["saved_milestones"])
        done_ms = {int(m["target_sup"]) for m in saved_milestones}
        loss_log = list(ck["loss_log"])
        domain_sup = Counter(ck.get("domain_sup", {}))
        print(f"[h100] RESUMED step={step}/{total_steps} cursor={cursor}/{n_packs} sup={sup_seen:,}", flush=True)

    stop_flag = {"requested": False, "reason": ""}

    def _sig(signum: int, _f: Any) -> None:
        stop_flag["requested"] = True
        stop_flag["reason"] = f"signal_{signum}"

    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)
    t_start = time.monotonic()
    sup_start, pos_start = sup_seen, pos_seen

    def _save_ckpt() -> None:
        tmp = ckpt_p.with_suffix(".pt.tmp")
        torch.save({
            "step": step, "cursor": cursor, "sup_seen": sup_seen, "pos_seen": pos_seen,
            "total_wall_s": prior_wall_s + (time.monotonic() - t_start),
            "lora_state": {k: v.detach().cpu().clone() for k, v in model.loras.state_dict().items()},
            "opt_state": opt.state_dict(), "saved_milestones": saved_milestones,
            "loss_log": loss_log, "domain_sup": dict(domain_sup),
            "pack_ids_sha256": ids_sha, "pack_msk_sha256": msk_sha,
        }, tmp)
        tmp.replace(ckpt_p)

    print(f"[h100] START gpu={gpu_name} ({gpu_mem_gb:.1f}GB) mbs={args.micro_bs} ga={args.grad_accum} gc={args.grad_checkpoint} chunk={args.ce_chunk} steps={total_steps} lr={args.lr} muon={opt.n_muon_tensors} adam={opt.n_adam_tensors}", flush=True)

    while cursor < n_packs and not stop_flag["requested"]:
        end_c = min(n_packs, cursor + packs_per_step)
        cur_start, cursor = cursor, end_c
        step += 1
        lr_now = _lr_at(step)
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        opt.zero_grad(set_to_none=True)

        msk_step = np.asarray(msk_arr[cur_start:end_c], dtype=np.uint8)
        b_sup = int((msk_step[:, 1:] > 0).sum())
        b_pos = int((end_c - cur_start) * seq_len)
        b_loss_sum = 0.0

        for mb0 in range(cur_start, end_c, args.micro_bs):
            mb1 = min(end_c, mb0 + args.micro_bs)
            inp_np = np.asarray(ids_arr[mb0:mb1], dtype=np.int64)
            msk_np = np.asarray(msk_arr[mb0:mb1], dtype=np.uint8)
            lbl_np = np.where(msk_np[:, 1:] > 0, inp_np[:, 1:], -100)
            inp_t = torch.from_numpy(inp_np).to(device, non_blocking=True)
            lbl_t = torch.from_numpy(lbl_np).to(device, non_blocking=True)
            hid = model.forward_hidden(inp_t)[:, :-1, :]
            ls, ns = ce_sum_chunked(model, hid, lbl_t, chunk=args.ce_chunk)
            if ns > 0 and b_sup > 0:
                (ls / float(b_sup)).backward()
                b_loss_sum += float(ls.detach().item())

        gn = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
        opt.step()
        sup_seen += b_sup
        pos_seen += b_pos
        for pi in range(cur_start, end_c):
            for ln, val in bin_meta[pi].get("lanes_sup", {}).items():
                domain_sup[ln] += int(val)

        if not math.isfinite(b_loss_sum) or not math.isfinite(gn):
            _save_ckpt()
            raise RuntimeError(f"Non-finite loss/grad at step={step} loss={b_loss_sum} gn={gn}")

        if step == 1 or step % args.log_every == 0 or cursor >= n_packs:
            dt = max(1e-3, time.monotonic() - t_start)
            sr = (sup_seen - sup_start) / dt
            pr = (pos_seen - pos_start) / dt
            mean_ce = b_loss_sum / max(1, b_sup)
            eta_m = max(0, target_sup_total - sup_seen) / max(1.0, sr) / 60.0
            rec = {
                "step": step, "cursor": cursor, "sup_seen": sup_seen, "pos_seen": pos_seen,
                "lr": round(lr_now, 8), "raw_ce": round(mean_ce, 5), "gn": round(gn, 4),
                "upd_rms_mean": opt.last_upd_rms_mean, "upd_rms_max": opt.last_upd_rms_max,
                "sup_per_s": round(sr, 1), "pos_per_s": round(pr, 1),
                "elapsed_s": round(prior_wall_s + dt, 1),
            }
            loss_log.append(rec)
            print(f"[h100] {step:4d}/{total_steps} sup={sup_seen:,} ce={mean_ce:.4f} gn={gn:.3f} urms={opt.last_upd_rms_mean:.4f} lr={lr_now:.2e} sup/s={sr:.0f} pos/s={pr:.0f} eta={eta_m:.1f}m", flush=True)

        for mv in milestones:
            if mv not in done_ms and sup_seen >= mv:
                tag = f"{mv // 1_000_000}m" if mv % 1_000_000 == 0 else f"{mv // 1_000}k"
                mp = args.out_dir / f"{args.arm_id}_at_{tag}.safetensors"
                save_file({k: v.detach().cpu().contiguous() for k, v in model.loras.state_dict().items()}, str(mp))
                msha = sha256_file(mp)
                saved_milestones.append({"target_sup": mv, "label": tag, "sup_seen": sup_seen, "step": step, "cursor": cursor, "filename": mp.name, "sha256": msha, "bytes": mp.stat().st_size})
                done_ms.add(mv)
                print(f"[h100] MILESTONE {tag} step={step} sup={sup_seen:,} sha={msha}", flush=True)
                _save_ckpt()

        if step % args.save_every == 0 or cursor >= n_packs:
            _save_ckpt()

    completed = cursor >= n_packs
    ad_path = args.out_dir / (f"{args.arm_id}_final.safetensors" if completed else f"{args.arm_id}_paused_s{step}.safetensors")
    save_file({k: v.detach().cpu().contiguous() for k, v in model.loras.state_dict().items()}, str(ad_path))
    _save_ckpt()

    dt_s = max(1e-3, time.monotonic() - t_start)
    tot_wall = prior_wall_s + dt_s
    receipt = {
        "schema": "compactrsi.aleph_sft_scale_03.h100_receipt.v1",
        "arm_id": args.arm_id,
        "gpu_name": gpu_name,
        "completed": completed,
        "stop_reason": stop_flag["reason"] or ("completed" if completed else ""),
        "parent_weights_sha256": p_sha,
        "init_adapter_sha256": i_sha,
        "pack_ids_sha256": ids_sha,
        "pack_msk_sha256": msk_sha,
        "optimizer": "primerl_lora_muon",
        "update_rms": args.update_rms,
        "muon_beta": args.muon_beta,
        "ns_steps": args.ns_steps,
        "lr_peak": args.lr,
        "warmup_steps": args.warmup_steps,
        "min_lr_ratio": args.min_lr_ratio,
        "micro_bs": args.micro_bs,
        "grad_accum": args.grad_accum,
        "grad_checkpoint": args.grad_checkpoint,
        "ce_chunk": args.ce_chunk,
        "total_steps": step,
        "horizon_steps": total_steps,
        "cursor": cursor,
        "sup_tokens_seen": sup_seen,
        "pos_seen": pos_seen,
        "session_sup_per_s": round((sup_seen - sup_start) / dt_s, 1),
        "session_pos_per_s": round((pos_seen - pos_start) / dt_s, 1),
        "peak_alloc_mib": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved(device) / (1024 ** 2), 2),
        "total_wall_s": round(tot_wall, 2),
        "saved_milestones": saved_milestones,
        "saved_adapter_filename": ad_path.name,
        "saved_adapter_sha256": sha256_file(ad_path),
        "saved_adapter_bytes": ad_path.stat().st_size,
        "domain_sup_exposure": dict(sorted(domain_sup.items())),
        "start_raw_ce": loss_log[0]["raw_ce"] if loss_log else None,
        "end_raw_ce": loss_log[-1]["raw_ce"] if loss_log else None,
        "loss_log": loss_log,
        "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    rec_p = args.out_dir / f"{args.arm_id}_train_receipt.json"
    rec_p.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"H100_DONE completed={completed} step={step}/{total_steps} sup={sup_seen:,} pos={pos_seen:,} sup/s={receipt['session_sup_per_s']} pos/s={receipt['session_pos_per_s']} wall={tot_wall:.1f}s peak_res={receipt['peak_reserved_mib']}MiB sha={receipt['saved_adapter_sha256']}", flush=True)

    if args.upload_repo and os.environ.get("HF_TOKEN"):
        from huggingface_hub import HfApi
        api = HfApi(token=os.environ["HF_TOKEN"])
        api.create_repo(args.upload_repo, repo_type="model", private=True, exist_ok=True)
        for p in sorted(args.out_dir.glob("*.safetensors")) + [rec_p]:
            api.upload_file(path_or_fileobj=str(p), path_in_repo=p.name, repo_id=args.upload_repo, repo_type="model")
            print(f"[h100] UPLOADED {p.name}", flush=True)
        info = api.model_info(args.upload_repo)
        print(f"UPLOAD_DONE repo=https://huggingface.co/{args.upload_repo}/tree/{info.sha}", flush=True)


if __name__ == "__main__":
    main()
