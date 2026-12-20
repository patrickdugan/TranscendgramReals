"""Optional Qwen3 BF16 inference backend. No change to the caller's model."""

import copy
import ctypes as c
from pathlib import Path

import torch
from torch import nn
from transformers import AttentionInterface, AttentionMaskInterface
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import sdpa_mask


def causal(module, query, key, value, attention_mask, **kw):
    n = query.shape[-2]
    if n > 8 or n == key.shape[-2]:
        return sdpa_attention_forward(module, query, key, value, attention_mask, **kw)
    if query.shape[0] != 1 or module.training:
        raise ValueError("single unpadded inference request only")
    parts = []
    for j in range(n):
        end = key.shape[-2] - n + j + 1
        result, _ = sdpa_attention_forward(
            module,
            query[:, :, j : j + 1].contiguous(),
            key[:, :, :end].contiguous(),
            value[:, :, :end].contiguous(),
            None,
            **kw,
        )
        parts.append(result)
    return torch.cat(parts, 1), None


class Kernels:
    def __init__(self):
        lib = c.CDLL(str(Path(__file__).resolve().with_name("packed.so")))
        self.pack = lib.pack05
        self.pack.argtypes = [c.c_void_p] * 2 + [c.c_int] * 2
        self.pack.restype = c.c_int
        self.linear = lib.linear05
        self.linear.argtypes = [c.c_void_p] * 3 + [c.c_int] * 3
        self.linear.restype = c.c_int


class Packed(nn.Module):
    def __init__(self, original, lib):
        super().__init__()
        self.lib = lib
        self.original = original
        w = original.weight
        self.v, self.d = w.shape
        if (
            w.dtype != torch.bfloat16
            or not w.is_contiguous()
            or w.device.type != "cpu"
            or original.bias is not None
        ):
            raise ValueError("expected contiguous CPU BF16 projection without bias")
        self.buf = torch.empty_like(w)
        if lib.pack(w.data_ptr(), self.buf.data_ptr(), self.v, self.d):
            raise ValueError("unsupported linear shape")

    def forward(self, x):
        if x.shape[-1] != self.d or x.dtype != torch.bfloat16 or x.device.type != "cpu":
            raise ValueError("unexpected input")
        n = x.numel() // self.d
        if n > 8:
            return self.original(x)
        z = x.contiguous()
        out = z.new_empty((*x.shape[:-1], self.v))
        if self.lib.linear(
            self.buf.data_ptr(), z.data_ptr(), out.data_ptr(), n, self.v, self.d
        ):
            raise RuntimeError("invalid inference environment")
        return out


def prepare(m):
    # Config & module hierarchy are private. Borrow immutable parameters and buffers.
    tensors = list(m.parameters()) + list(m.buffers())
    model = copy.deepcopy(m.model, {id(t): t for t in tensors})
    lib = Kernels()
    AttentionInterface.register("tgr05_causal", causal)
    AttentionMaskInterface.register("tgr05_causal", sdpa_mask)
    model.config._attn_implementation = "tgr05_causal"
    count = 0
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if type(child) is nn.Linear:
                setattr(parent, name, Packed(child, lib))
                count += 1
    if count != 196:
        raise ValueError("unexpected architecture")
    return model.eval(), Packed(m.lm_head, lib).eval()
