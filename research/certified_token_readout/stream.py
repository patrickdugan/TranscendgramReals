"""Teacher-forced whole-stream comparison on the pinned QTP-10 dispatcher."""

import gc
import os
import time
from pathlib import Path

import numpy as np
import torch
from common import INV, Index, W, data, tok
from common import lib as upstream
from sources import TEST
from streaming import Stream

from bench import plans, ram, save
from kernel import Head
from reference import exact, lib

clock = time.perf_counter_ns


class Greedy(Stream):
    def __init__(self, head_factory=None):
        super().__init__(Index(), "selective", seed=8101)
        self.idx.a.sum()  # fault in the entire shared suffix table
        self.weights = self.net.emb.weight.numpy()
        self.heads = (
            head_factory(self.weights)
            if head_factory
            else {
                k: Head(self.weights, *args, log_prior=True, borrow=True)
                for k, args in plans("tiny").items()
            }
        )
        self.ab = np.empty(2, "f")
        self.stats = np.empty(7, "i")
        self.abp, self.sp = self.ab.ctypes.data, self.stats.ctypes.data

    def step(self, w, pos, capture=None):
        if not pos:
            self.start = 0
        xp = w.data_ptr()
        code = upstream.prefix(
            self.idx.p, xp, pos + 1, self.codeptr, INV, self.rawp, self.bufp, self.stp
        )
        if not self.route(code):
            return self.buf.argmax().item(), False
        h = self.hidden(w, xp, pos)
        self.work += pos + 1 - self.start
        self.start = pos + 1
        self.total += 1
        winner = lib.select_stream(
            self.reader, h.data_ptr(), self.rawp, self.stp, self.wp, self.sp, self.abp
        )
        if winner < 0:
            raise RuntimeError("uncertified streaming input")
        self.fallback += int(self.stats[3])
        if capture is not None:
            capture.append(
                (h.numpy().reshape(64).copy(), self.raw.numpy().copy(), self.ab.copy())
            )
        return winner, True

    def window(self, arm, blocks, book, advance, capture=None):
        self.reader = self.heads[arm].ptr
        self.fallback = 0
        self.reset(10357 + int(book))
        self.rng.bit_generator.advance(advance)
        n = 64 * len(blocks)
        self.begin(n)
        out = np.empty(n, "i")
        routed = np.empty(n, bool)
        start = clock()
        for j, w in enumerate(blocks):
            for pos in range(64):
                i = j * 64 + pos
                out[i], routed[i] = self.step(w, pos, capture)
        elapsed = clock() - start
        return out, routed, elapsed


@torch.inference_mode()
def run(head_factory=None):
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    rng = np.random.default_rng(61303)
    s = Greedy(head_factory)
    table = s.table
    records = []
    encoding = {}
    arms = list(s.heads)
    for book in TEST:
        raw = Path(f"inputs/{book}.txt").read_bytes()
        times = []
        for _ in range(3):
            tokenizer = tok()
            t = clock()
            ids = tokenizer.encode(raw)
            times.append(clock() - t)
        x = data(book)[0]
        assert np.array_equal(ids[: x.size], x.ravel())
        encoding[book] = {"tokens": len(ids), "ns": times}
        rows = s.idx.ids(x)
        ties = (table[rows // 4] >> ((rows % 4) * 2) & 3) == 2
        with np.load(f"results/windows-{book}.npz") as z:
            route = np.unpackbits(z["mask"])[: x.size]
        for ix in rng.choice(x.size // W, 3, replace=False):
            sl = slice(ix * W, (ix + 1) * W)
            advance = int(ties[: sl.start].sum())
            blocks = list(torch.from_numpy(x.ravel()[sl]).reshape(-1, 1, 64))
            outputs = {}
            gc.disable()
            try:
                for arm in rng.permutation(arms):
                    s.window(arm, blocks[:1], book, advance)
                    result, used, ns = s.window(arm, blocks, book, advance)
                    assert np.array_equal(used, route[sl]) and s.total == W // 10
                    outputs[arm] = result
                    records.append(
                        {
                            "book": book,
                            "window": int(ix),
                            "arm": arm,
                            "tokens": W,
                            "routed": s.total,
                            "projections": s.work,
                            "fallback": s.fallback,
                            "ns": ns,
                            "us_per_token": (
                                ns / W + float(np.median(times)) / len(ids)
                            )
                            / 1000,
                        }
                    )
            finally:
                gc.enable()
            # Untimed duplicate pass. Check the actual online hidden states
            # and rounded coefficients, which can differ from batched states.
            capture = []
            gold, used, _ = s.window("bounded", blocks, book, advance, capture)
            assert np.array_equal(used, route[sl])
            gold[used] = exact(s.weights, *map(np.stack, zip(*capture)))
            for rec in records[-len(arms) :]:
                assert rec["projections"] == s.work
                rec["differences"] = int(np.sum(outputs[rec["arm"]] != gold))
                if rec["arm"] != "dense" and rec["differences"]:
                    raise ValueError("stream disagreement")
    us = np.array([[r["us_per_token"] for r in records if r["arm"] == a] for a in arms])
    # Resample paired books, preserving all three windows per book.
    books = us.reshape(len(arms), len(TEST), 3).mean(2)
    ix = rng.integers(len(TEST), size=(10000, len(TEST)))
    ratios = books[:, ix].mean(2) / books[0, ix].mean(1)
    summary = {
        a: {
            "mean_us": float(t.mean()),
            "ratio_to_dense": float(t.mean() / us[0].mean()),
            "book_bootstrap95": np.quantile(r, [0.025, 0.975]).tolist(),
        }
        for a, t, r in zip(arms, us, ratios)
    }
    save(
        "stream",
        {
            "summary": summary,
            "encoding": encoding,
            "suffix_bytes": s.idx.a.nbytes,
            "shared_process": ram(),
            "records": records,
        },
    )
    print(summary)


if __name__ == "__main__":
    run()
