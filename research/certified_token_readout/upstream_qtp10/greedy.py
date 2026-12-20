"""Streaming experiment. This path returns a winner only, never a distribution."""

import ctypes as ct
import os
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from common import INV, Index, W, codes, data, dump, get, lib, ptr, tok
from precision import Reader, c, exact
from sources import TEST
from streaming import Stream

c.rank_one.argtypes = [ptr, ptr, ptr, ptr, ptr, ptr, ct.c_int, ptr]
c.rank_one.restype = ct.c_int


class Greedy(Stream):
    def __init__(self, index, kind):
        super().__init__(index, "selective")
        self.kind = kind
        self.ab = np.empty(2, "f")
        self.reader = Reader(self.net.emb.weight.detach().numpy())
        self.weightp = self.reader.w.ctypes.data
        self.abp = self.ab.ctypes.data

    def step(self, w, pos):
        if not pos:
            self.start = 0
        xp = w.data_ptr()
        flag = lib.prefix(
            self.idx.p, xp, pos + 1, self.codeptr, INV, self.rawp, self.bufp, self.stp
        )
        if not self.route(flag):
            return self.buf.argmax().item()
        h = self.hidden(w, xp, pos)
        self.total += 1
        self.start = pos + 1
        if self.kind == "torch":
            z = F.linear(h, self.net.emb.weight).view(-1)
            lib.fuse_readout(z.data_ptr(), self.rawp, self.stp, self.wp)
            return z.argmax().item()
        mode = {"adaptive": 1, "full64": 0, "native32": 3}[self.kind]
        winner = c.rank_one(
            self.reader.obj,
            self.weightp,
            h.data_ptr(),
            self.rawp,
            self.stp,
            self.wp,
            mode,
            self.abp,
        )
        if winner == -2:
            raise ValueError("outside the certified domain")
        if winner == -1:
            return exact(self.reader.w, h.view(-1).numpy(), self.raw.numpy(), self.ab)
        return winner


@torch.inference_mode()
def check(trial):
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    idx = Index()
    table = codes()
    names = ["torch", "native32", "full64", "adaptive"]
    streams = [Greedy(idx, k) for k in names]
    rng = np.random.default_rng(198010 + trial)
    times = np.empty((len(TEST), 3, len(streams)))
    inputs = get("timing" + str(trial))["encoding_us"]
    flips = np.zeros(len(streams), "i8")
    for j, b in enumerate(TEST):
        x, y = data(b)
        with np.load(SCORE_PATH(b)) as z:
            rows = z["rows"]
        ties = (table[rows // 4] >> ((rows % 4) * 2) & 3) == 2
        for k, r in enumerate(rng.choice(len(x) // 40, 3, replace=False)):
            subset = x[40 * r : 40 * (r + 1)]
            outputs = np.zeros((len(streams), W), int)
            windows = list(torch.from_numpy(subset).view(-1, 1, 64))
            for ix in rng.permutation(len(streams)):
                s = streams[ix]
                s.begin(64)
                for pos in range(64):
                    s.step(windows[0], pos)
                s.reset(10357 + int(b))
                s.rng.bit_generator.advance(int(ties[: r * W].sum()))
                s.begin(W)
                t = time.perf_counter_ns()
                for jj, block in enumerate(windows):
                    for pos in range(64):
                        outputs[ix, jj * 64 + pos] = s.step(block, pos)
                times[j, k, ix] = (time.perf_counter_ns() - t) * 0.001 / W + inputs[j]
                assert s.total == W // 10
            flips += (outputs != outputs[2]).sum(axis=1)
    assert flips[3] == 0
    out = dict(
        methods=names,
        per_method=W * 3 * len(TEST),
        flips_vs_full64=flips.tolist(),
        us=times.tolist(),
        means=times.mean((0, 1)).tolist(),
    )
    ix = rng.integers(21, size=(5000, 21))
    pair = times.reshape(-1, 4)[ix].mean(1)
    out["ratios"] = {}
    for j in range(3):
        out["ratios"][names[j]] = np.quantile(
            pair[:, j] / pair[:, 3], [0.025, 0.5, 0.975]
        ).tolist()
    dump("greedy" + str(trial), out)
    print(out["means"], out["ratios"], out["flips_vs_full64"], flush=True)


def SCORE_PATH(b):
    from common import S

    return S / f"{b}-scores.npz"


@torch.inference_mode()
def predict(prompt):
    enc = tok()
    ids = enc.encode(prompt.encode())[-64:]
    if not len(ids):
        raise ValueError("empty prompt")
    w = torch.from_numpy(ids).view(1, -1)
    s = Greedy(Index(), "adaptive")
    s.begin(W)
    for pos in range(len(ids)):
        j = s.step(w, pos)
    print(repr(enc.vocab[j]))


if __name__ == "__main__":
    if sys.argv[1] == "test":
        check(int(sys.argv[2]))
    else:
        predict(sys.argv[1])
