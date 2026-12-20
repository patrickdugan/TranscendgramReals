"""Separate bounded experiment for greedy readout on routed prefixes."""

import ctypes as ct
import os
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
from model import features, load

from common import POOL, SEEDS, Index, R, data, dump
from sources import TEST

c = ct.CDLL(str(Path("base/precise.so").resolve()))
p = ct.c_void_p
i = ct.c_int
c.make_low.argtypes = [p]
c.make_low.restype = p
c.release_low.argtypes = [p]
c.release_low.restype = None
c.payload.argtypes = []
c.payload.restype = ct.c_size_t
c.rank_scores.argtypes = [p, p, p, p, p, i, i, p]
c.rank_scores.restype = i


def validate(arr, shape, mx):
    a = np.ascontiguousarray(arr, dtype=np.float32)
    if a.shape != shape or not np.isfinite(a).all() or np.max(np.abs(a)) > mx:
        raise ValueError("unexpected shape, nonfinite or outside proven range")
    return a


def exact(w, x, q, ab):
    # All supplied binary32 values are exact dyadic rationals.
    F = lambda v: Fraction.from_float(float(v))
    h = list(map(F, x))
    a, b = map(F, ab)
    scores = [
        a * sum(F(r) * s for r, s in zip(row, h)) + b * F(v) for row, v in zip(w, q)
    ]
    return max(range(len(scores)), key=scores.__getitem__)


class Reader:
    def __init__(self, w):
        self.w = validate(w, (512, 64), 2).copy()
        self.w.flags.writeable = False
        self.obj = c.make_low(self.w.ctypes.data)

    def __del__(self):
        if getattr(self, "obj", None):
            c.release_low(self.obj)

    def prepare(self, x, q, ab):
        n = len(x)
        return (
            validate(x, (n, 64), 32),
            validate(q, (n, 512), 32),
            validate(ab, (n, 2), 8),
        )

    def kernel(self, values, mode):
        x, q, ab = values
        out = np.empty((len(x), 3), "i4")
        if c.rank_scores(
            self.obj,
            self.w.ctypes.data,
            x.ctypes.data,
            q.ctypes.data,
            ab.ctypes.data,
            len(x),
            mode,
            out.ctypes.data,
        ):
            raise ValueError("round-to-nearest required")
        return out

    def decide(self, x, q, ab, fuel=3):
        # 1 quantized only, 2 binary64 refinement, 3 exact fallback.
        if fuel not in (1, 2, 3):
            raise ValueError("invalid precision budget")
        values = self.prepare(x, q, ab)
        out = self.kernel(values, 2 if fuel == 1 else 1)
        if fuel == 3:
            resolve(self, values, out)
        return out[:, 0]


def resolve(reader, values, out):
    pending = np.flatnonzero(out[:, 0] < 0)
    for j in pending:
        out[j, 0] = exact(reader.w, *(a[j] for a in values))
    return len(pending)


@torch.inference_mode()
def state(m, x):
    h = m.emb(x) + m.pos
    for layer in m.blocks:
        h = layer(h)
    return m.norm(h).view(-1, 64)


def benchmark(reader, values):
    t = time.perf_counter_ns
    init = {}
    for mode in (3, 0, 1):
        reader.kernel(values, mode)
    rng = np.random.default_rng(10917)
    for _ in range(12):
        for mode in rng.permutation([0, 1, 3]):
            start = t()
            out = reader.kernel(values, int(mode))
            if mode != 3:
                resolve(reader, values, out)
            init.setdefault(str(mode), []).append((t() - start) / len(out) / 1000.0)
    return {k: dict(rounds_us=v, median=float(np.median(v))) for k, v in init.items()}


@torch.inference_mode()
def run():
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    idx = Index()
    checks = {}
    bench = None
    for seed in SEEDS:
        m, _ = load("late", seed)
        w = np.array(POOL["heads"][str(seed)])
        reader = Reader(m.emb.weight.numpy())
        hist = np.zeros(513, dtype="i8")
        exact_count = fp32 = prod = unresolved = total = 0
        for book in TEST:
            x, y = data(book)
            with np.load(R / f"windows-{book}.npz") as a:
                gate = np.unpackbits(a["mask"])[: x.size].astype(bool)
            for j in range(0, len(x), 128):
                v = torch.from_numpy(x[j : j + 128])
                sel = gate[j * 64 : j * 64 + v.numel()]
                h = state(m, v)[sel]
                raw, st = idx.query(v.numpy())
                q = raw[sel]
                ab = (features(st[sel]) @ w).astype("f")
                values = reader.prepare(h.numpy(), q, ab)
                ref = reader.kernel(values, 0)
                adaptive = reader.kernel(values, 1)
                single = reader.kernel(values, 3)
                exact_count += resolve(reader, values, adaptive)
                unresolved += resolve(reader, values, ref)
                if not np.array_equal(adaptive[:, 0], ref[:, 0]):
                    raise AssertionError("uncertified decision")
                z = torch.nn.functional.linear(h, m.emb.weight).numpy()
                production = np.argmax(ab[:, :1] * z + ab[:, 1:] * q, 1)
                prod += int(np.sum(production != ref[:, 0]))
                fp32 += int(np.sum(single[:, 0] != ref[:, 0]))
                total += len(sel.nonzero()[0])
                hist += np.bincount(adaptive[:, 2], minlength=513)
                if bench is None:
                    bench = benchmark(reader, values)
                    bench["positions"] = len(h)
        checks[str(seed)] = dict(
            n=total,
            exact_fallback=exact_count,
            reference_fallback=unresolved,
            torch_differences=prod,
            native_float_differences=fp32,
            histogram=hist.tolist(),
        )
        print(seed, total, exact_count, prod, fp32, hist[:8], flush=True)
    h = sum(np.array(a["histogram"]) for a in checks.values())
    assert h[0] == 0
    exact_rows = float((h[2:] * np.arange(2, 513)).sum() / h.sum())
    info = dict(
        total=int(h.sum()),
        first_pass_fraction=float(h[1] / h.sum()),
        mean_rows=exact_rows,
        adaptive_mismatches=0,
        low_bytes=c.payload(),
        dense_weight_bytes=512 * 64 * 4,
        adaptive_weight_bytes=c.payload() + exact_rows * 64 * 4,
    )
    dump("precision", dict(info=info, per_seed=checks, timing=bench))
    print(info)
    print({k: v["median"] for k, v in bench.items() if k != "positions"})


if __name__ == "__main__":
    run()
