"""Serial CPU harness. An instance owns an immutable weight snapshot and scratch."""

import ctypes as c
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from reference import P, lib

T = Path(os.environ["T"])
R = Path(os.environ.get("RESULTS", T))
I = c.c_int
MODES = ("dense", "bounded", "adaptive", "ball", "ordered")
COUNTERS = ("pruned", "coarse", "full", "fallback", "survivors", "groups", "exact_rows")
lib.create.argtypes = [P, I, I, I, I, I]
lib.create.restype = P
lib.destroy.argtypes = [P]
lib.destroy.restype = None
lib.select_one.argtypes = [P, P, P, P, I, P]
lib.select_one.restype = I
lib.select_stream.argtypes = [P] * 7
lib.select_stream.restype = I
lib.measure.argtypes = [P, P, P, P, I, P, P, P]
lib.measure.restype = None


def data(name, split):
    key = f"{name}-{split}"
    manifest = json.loads((R / "frozen.json").read_text())[key]
    with np.load(T / f"{key}.npz") as f:
        batch = dict(f)
    if manifest != {
        k: {
            "dtype": v.dtype.str,
            "shape": list(v.shape),
            "sha256": hashlib.sha256(v).hexdigest(),
        }
        for k, v in batch.items()
    }:
        raise ValueError("fixture changed")
    return batch


def array(v, shape):
    if v.shape != shape or v.dtype != np.float32 or not v.flags.c_contiguous:
        raise ValueError("contiguous binary32 with expected shape required")
    return v.ctypes.data


class Head:
    def __init__(self, w, mode, block=1, *, borrow=False, log_prior=False):
        self.v, self.d = w.shape
        self.mode = mode
        self.block = block
        self.w = w if borrow else w.copy(order="C")
        if (
            not 1 <= block <= self.v
            or not 1 <= self.v <= 100000
            or self.d not in range(64, 513, 64)
        ):
            raise ValueError("dimensions")
        self.w.flags.writeable = False
        start = time.perf_counter_ns()
        self.ptr = lib.create(
            array(self.w, (self.v, self.d)),
            self.v,
            self.d,
            MODES.index(mode),
            block,
            int(log_prior),
        )
        self.setup_ns = time.perf_counter_ns() - start
        if not self.ptr:
            raise ValueError("invalid weights, mode or floating-point environment")

    def __del__(self):
        if getattr(self, "ptr", None):
            lib.destroy(self.ptr)

    def one(self, x, q, ab, fuel=3):
        if fuel not in (1, 2, 3):
            raise ValueError("budget")
        counts = np.empty(7, "i")
        winner = lib.select_one(
            self.ptr,
            array(x, (self.d,)),
            None if q is None else array(q, (self.v,)),
            array(ab, (2,)),
            fuel,
            counts.ctypes.data,
        )
        if winner == -2:
            raise ValueError("outside domain or unsupported rounding")
        return winner, dict(zip(COUNTERS, counts.tolist()))

    def measure(self, batch, order):
        x, q, ab = batch["x"], batch.get("q"), batch["ab"]
        n = len(x)
        order = np.ascontiguousarray(order, dtype="i")
        if order.ndim != 1 or order.min() < 0 or order.max() >= n:
            raise ValueError("bad order")
        out = np.zeros((len(order), 8), "i")
        ns = np.zeros(len(order), "i8")
        lib.measure(
            self.ptr,
            array(x, (n, self.d)),
            None if q is None else array(q, (n, self.v)),
            array(ab, (n, 2)),
            len(order),
            order.ctypes.data,
            out.ctypes.data,
            ns.ctypes.data,
        )
        if np.any(out[:, 0] < 0):
            raise ValueError("invalid or unresolved")
        return out, ns


def fraction_id(w, x, q, ab):
    from fractions import Fraction

    def dyadic(z):
        return Fraction.from_float(float(z))

    a, b = map(dyadic, ab)
    h = list(map(dyadic, x))
    return max(
        range(len(w)),
        key=lambda j: (
            a * sum(dyadic(z) * k for z, k in zip(w[j], h)) + b * dyadic(q[j])
        ),
    )


class Pilot:
    """The exact copied 512 x 64 C++ kernel, without any upstream imports."""

    def __init__(self, w):
        self.api = api = c.CDLL(str(T / "copy.so"))
        api.make_low.argtypes = [P]
        api.make_low.restype = P
        api.release_low.argtypes = [P]
        api.release_low.restype = None
        api.rank_scores.argtypes = [P, P, P, P, P, I, I, P]
        api.rank_scores.restype = I
        self.w = w.copy(order="C")
        self.w.flags.writeable = False
        self.ptr = api.make_low(self.check(self.w, (512, 64), 2))

    def __del__(self):
        if getattr(self, "ptr", None):
            self.api.release_low(self.ptr)

    @staticmethod
    def check(a, shape, limit):
        p = array(a, shape)
        if not lib.ready() or not np.all(abs(a) <= limit):
            raise ValueError("outside pilot domain")
        return p

    def one(self, x, q, ab, fuel=3):
        if fuel not in (1, 2, 3):
            raise ValueError("budget")
        out = np.empty(3, "i")
        if self.api.rank_scores(
            self.ptr,
            self.w.ctypes.data,
            self.check(x, (64,), 32),
            self.check(q, (512,), 32),
            self.check(ab, (2,), 8),
            1,
            2 if fuel == 1 else 1,
            out.ctypes.data,
        ):
            raise ValueError("unsupported rounding mode")
        if out[0] < 0 and fuel == 3:
            return fraction_id(self.w, x, q, ab)
        return int(out[0])
