import ctypes as c
import json
import time

import numpy as np
import torch
from torch import nn

from model import OUT, D, V, W, digest

P = c.c_void_p
I = c.c_int
lib = c.CDLL(str(W / "head.so"))
lib.linear04.argtypes = [P] * 4 + [I] * 3
lib.linear04.restype = I
lib.make04.argtypes = [P] * 6 + [I]
lib.make04.restype = P
lib.free04.argtypes = [P]
lib.free04.restype = None
lib.rank04.argtypes = [P] * 3 + [I]
lib.rank04.restype = I


def project(w, x, logits=False):
    v, d = w.shape
    n = x.numel() // d
    assert (
        w.is_contiguous() and x.shape[-1] == d and w.dtype == x.dtype == torch.bfloat16
    )
    assert w.device.type == x.device.type == "cpu"
    y = x.new_empty((*x.shape[:-1], v), dtype=torch.float if logits else torch.bfloat16)
    z = x.contiguous()
    if lib.linear04(
        w.data_ptr(),
        z.data_ptr(),
        None if logits else y.data_ptr(),
        y.data_ptr() if logits else None,
        d,
        v,
        n,
    ):
        raise ValueError("unsupported projection")
    return y


class Stable(nn.Linear):
    def forward(self, x):
        if x.numel() <= 4 * self.in_features:
            return project(self.weight, x)
        return super().forward(x)


def causal(module, query, key, value, attention_mask, **kwargs):
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    n = query.shape[-2]
    if n > 4:
        return sdpa_attention_forward(
            module, query, key, value, attention_mask, **kwargs
        )
    # Decode only, one unpadded sequence, causal KV history and no sliding window.
    assert query.shape[0] == 1 and not module.training
    z = []
    for i in range(n):
        end = key.shape[-2] - n + i + 1
        row, _ = sdpa_attention_forward(
            module,
            query[:, :, i : i + 1].contiguous(),
            key[:, :, :end].contiguous(),
            value[:, :, :end].contiguous(),
            None,
            **kwargs,
        )
        z.append(row)
    return torch.cat(z, dim=1), None


def install(m):
    from transformers import AttentionInterface, AttentionMaskInterface
    from transformers.masking_utils import sdpa_mask

    AttentionInterface.register("qwen04", causal)
    AttentionMaskInterface.register("qwen04", sdpa_mask)
    m.config._attn_implementation = "qwen04"
    count = 0
    for layer in m.model.modules():
        if type(layer) is nn.Linear:
            assert layer.bias is None
            layer.__class__ = Stable
            count += 1
    assert count == 196


class Heads:
    def __init__(self, m):
        self.dense = m.lm_head.weight
        self.w = self.dense.detach().float().numpy()
        with np.load(W / "index.npz") as f:
            a = dict(f)
        manifest = json.loads((OUT / "geometry.json").read_text())
        assert (
            digest(self.w) == manifest["inputs"]["w"]
            and {k: digest(v) for k, v in a.items()} == manifest["outputs"]
        )
        self.arrays = [self.w]
        for key, dtype, shape in [
            ("center", "f", (D,)),
            ("u", "f", (D, D)),
            ("radii", "d", (V,)),
            ("err", "d", (2,)),
            ("ids", "i", (V,)),
        ]:
            v = a[key]
            assert (
                v.dtype == np.dtype(dtype) and v.shape == shape and v.flags.c_contiguous
            )
            self.arrays.append(v)
        assert np.array_equal(np.sort(a["ids"]), np.arange(V))
        assert (np.diff(a["radii"]) <= 0).all()
        self.ptr = {}
        self.setup = {}
        for key in ("previous", "tiles"):
            start = time.perf_counter()
            self.ptr[key] = lib.make04(
                *(v.ctypes.data for v in self.arrays), key == "tiles"
            )
            assert self.ptr[key]
            self.setup[key] = time.perf_counter() - start

    def __del__(self):
        for p in getattr(self, "ptr", {}).values():
            if p:
                lib.free04(p)

    def rank(self, h, arm, seed=1453):
        assert h.shape == (D,) and h.dtype == torch.bfloat16
        if arm == "dense":
            return project(self.dense, h, True).argmax().item(), (0, V, 0)
        x = h.float().contiguous()
        stats = (I * 3)()
        j = lib.rank04(self.ptr[arm], x.data_ptr(), stats, seed)
        if j < 0:
            raise ValueError("invalid input")
        return j, tuple(stats)
