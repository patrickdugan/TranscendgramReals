"""Balanced paired CPU trial. Each arm owns a fresh KV cache on every request."""

import json
import os
import platform
import resource
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns as now

import numpy as np
import torch
import transformers

from engine import Heads, install
from model import DEV, EOS, OUT, W, book, digest, get, prompts, save

ARMS = ("previous", "tiles", "dense", "previous_draft", "combined", "dense_draft")
STEPS = 20
SEED = 40519


def draft(history, cap):
    p = len(history) - 1
    best = period = 0
    for j in range(p - 1, -1, -1):
        if history[j] != history[p]:
            continue
        n = 1
        while n <= j and n < 12 and history[p - n] == history[j - n]:
            n += 1
        if n > best:
            best, period = n, p - j
        if n == 12:
            break
    return [history[p]] + [
        history[p - period + i % period] for i in range(1, min(best, 4, cap))
    ]


def request(m, tok, heads, text, arm, steps=STEPS):
    method = "tiles" if arm == "combined" else arm.split("_")[0]
    speculate = arm.endswith("_draft") or arm == "combined"
    start = now()
    history = tok.encode(text, add_special_tokens=False)
    context = len(history)
    result = m.model(torch.tensor([history]), use_cache=True)
    cache = result.past_key_values
    ready = now()
    hidden = []
    stats = []
    batches = positions = 0
    head_time = 0
    buf = [history[-1]]
    h = result.last_hidden_state[0, -1:]
    while True:
        batches += 1
        positions += len(buf)
        for i in range(len(buf)):
            t = now()
            j, c = heads.rank(h[i], method)
            head_time += now() - t
            stats.append(c)
            hidden.append(h[i])
            history.append(j)
            if j in EOS or i + 1 == len(buf) or j != buf[i + 1]:
                break
        if j in EOS or len(hidden) >= steps:
            break
        if i + 1 < len(buf):
            cache.crop(len(history) - 1)
        assert cache.get_seq_length() == len(history) - 1
        buf = draft(history, steps - len(hidden)) if speculate else [j]
        h = m.model(
            torch.tensor([buf]), past_key_values=cache, use_cache=True
        ).last_hidden_state[0]
    stop = now()
    ids = history[context:]
    decoded = tok.decode(ids, clean_up_tokenization_spaces=False)
    end = now()
    assert isinstance(decoded, str)
    x = torch.stack(hidden).float().numpy()
    coarse, full, exact = map(int, np.sum(stats, axis=0))
    return {
        "arm": arm,
        "wall_ns": end - start,
        "prefill_and_encode_ns": ready - start,
        "decode_ns": stop - ready,
        "head_ns": head_time,
        "batches": batches,
        "positions": positions,
        "coarse": coarse,
        "full": full,
        "exact": exact,
        "ids": ids,
        "hidden": digest(x),
    }, x


def order():
    rng = np.random.default_rng(SEED)
    arms = [rng.permutation(ARMS).tolist() for _ in range(16)]
    for r in range(2):
        for i in rng.permutation(16).tolist():
            for a in arms[i] if not r else arms[i][::-1]:
                yield r, i, a


@torch.inference_mode()
def run():
    m, tok = get()
    install(m)
    cases = prompts(tok)
    assert cases == json.loads((OUT / "prompts.json").read_text())
    t = now()
    heads = Heads(m)
    setup = (now() - t) * 1e-9
    s = book(DEV[1])[3000:3170]
    for arm in ARMS:
        request(m, tok, heads, s, arm, 3)
    print("warm", heads.setup, flush=True)
    raw = []
    truth = {}
    states = {}
    for r, i, arm in order():
        row, x = request(m, tok, heads, cases[i]["text"], arm)
        row.update(prompt=i, round=r)
        if not arm.startswith("dense"):
            item = (row["ids"], row["hidden"])
            if item != truth.setdefault(i, item):
                raise RuntimeError((i, arm, "certified paths diverged"))
            states[i] = x
        raw.append(row)
        if len(raw) % len(ARMS) == 0:
            print(
                r,
                i,
                cases[i]["name"],
                [
                    (
                        a["arm"],
                        round(a["wall_ns"] * 1e-9, 2),
                        a["batches"],
                        a["positions"],
                    )
                    for a in raw[-len(ARMS) :]
                ],
                flush=True,
            )
            save("progress", raw)
    np.save(W / "states.npy", np.concatenate([states[j] for j in range(len(cases))]))
    env = {
        "threads": torch.get_num_threads(),
        "affinity": sorted(os.sched_getaffinity(0)),
        "python": sys.version,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "cpu": next(
            line
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if "model name" in line
        )
        .split(":")[1]
        .strip(),
        "compiler": subprocess.check_output(
            ["g++", "--version"], text=True
        ).splitlines()[0],
        "lib_sha": digest((W / "head.so").read_bytes()),
        "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    save(
        "timing",
        {
            "environment": env,
            "order_seed": SEED,
            "steps": STEPS,
            "setup_seconds": setup,
            "pack_seconds": heads.setup,
            "raw": raw,
        },
    )


if __name__ == "__main__":
    run()
