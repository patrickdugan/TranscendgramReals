"""Batch-one verified StoryLM projection. The search has no prior term."""

import ctypes as c
import json
import os
from pathlib import Path

import numpy as np
from geometry import data, proposal, read, train_states

from kernel import COUNTERS, T, array
from reference import P, exact

OUT = Path(os.environ["OUT03"])
I = c.c_int


def save(name, value):
    (OUT / f"{name}.json").write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n"
    )


def config():
    return json.loads((OUT / "dev.json").read_text())["seed_tiles"]


def geometry(w):
    return proposal(w, train_states("story"), read("dev")["story"]["chosen"])


class Tiles:
    def __init__(self, w, shape, seed, gate=True, scalar=False):
        self.api = a = c.CDLL(str(T / ("scalar.so" if scalar else "tiles.so")))
        a.tile_make.argtypes = [P, I, I, P, P, P, I, I]
        a.tile_make.restype = P
        a.tile_delete.argtypes = [P]
        a.tile_delete.restype = None
        a.tile_rank.argtypes = [P, P, I, P, P]
        a.tile_rank.restype = I
        a.tile_bench.argtypes = [P, P, I, P, P, P]
        a.tile_bench.restype = None
        self.w = w
        self.w.flags.writeable = False
        self.v, self.d = w.shape
        center, u, beta = shape
        if not 1 <= seed <= 100000:
            raise ValueError("seed tiles")
        self.ptr = a.tile_make(
            array(w, (self.v, self.d)),
            self.v,
            self.d,
            array(center, (self.d,)),
            array(u, (self.d, self.d)),
            array(beta, w.shape),
            seed,
            gate,
        )
        if not self.ptr:
            raise ValueError("unsupported head or geometry")

    def __del__(self):
        if getattr(self, "ptr", None):
            self.api.tile_delete(self.ptr)

    def one(self, x, fuel=3, trace=False):
        counts = np.zeros(7, "i")
        ids = np.empty(self.v, "i") if trace else None
        if fuel not in (1, 2, 3):
            raise ValueError("budget")
        winner = self.api.tile_rank(
            self.ptr,
            array(x, (self.d,)),
            fuel,
            counts.ctypes.data,
            None if ids is None else ids.ctypes.data,
        )
        if winner == -2:
            raise ValueError("invalid query")
        return winner, counts, ids[: counts[4]] if trace else None

    def measure(self, x, order):
        order = np.ascontiguousarray(order, "i")
        if order.ndim != 1 or order.min() < 0 or order.max() >= len(x):
            raise ValueError("ordering")
        out = np.zeros((len(order), 8), "i")
        ns = np.zeros(len(order), "i8")
        self.api.tile_bench(
            self.ptr,
            array(x, (len(x), self.d)),
            len(order),
            order.ctypes.data,
            out.ctypes.data,
            ns.ctypes.data,
        )
        if np.any(out[:, 0] < 0):
            raise ValueError("unresolved")
        return out, ns


def dev():
    a = data("story", "dev")
    x, w = a["x"], a["w"]
    shape = geometry(w)
    ref = exact(w, x, None, a["ab"])
    rng = np.random.default_rng(38104)
    trials = []
    for n in (8, 16, 32, 48, 64, 80, 96):
        reader = Tiles(w, shape, n)
        reader.measure(x, np.arange(64))
        ns = []
        for _ in range(5):
            idx = rng.permutation(len(x))
            out, dt = reader.measure(x, idx)
            ns.append(dt)
            assert np.array_equal(out[:, 0], ref[idx])
        trials.append(
            {
                "n": n,
                "mean": dict(zip(COUNTERS, out[:, 1:].mean(0).tolist())),
                "p50_ns": float(np.median(ns)),
                "p95_ns": float(np.quantile(ns, 0.95)),
            }
        )
        print(trials[-1], flush=True)
    chosen = min(trials, key=lambda t: t["p50_ns"])["n"]
    save("dev", {"trials": trials, "seed_tiles": chosen})


if __name__ == "__main__":
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    dev()
