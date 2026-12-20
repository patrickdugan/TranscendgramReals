"""Additional real contexts for the geometric index and blind confirmation."""

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from common import POOL, Index, W, codes, data, get
from model import features, load
from precision import state
from select_gate import budget, raw_mask
from sources import DEV
from storylm.model.transformer_lm import TransformerLM
from tokenizer import Tokenizer

from freeze import FRESH, DataOnly, text

T = Path(os.environ["T"])
R = Path(os.environ["RESULTS"])


def model_and_bpe():
    src = T / "story"
    config = json.loads((src / "config.json").read_text())
    del config["source_experiment"], config["final_validation_loss"]
    model = TransformerLM(**config, device="cpu").eval()
    model.load_state_dict(
        torch.load(src / "weights.pt", map_location="cpu", weights_only=True)
    )
    model.output_projection = torch.nn.Identity()

    def bpe(name):
        with (src / f"tinystories_{name}.pkl").open("rb") as f:
            return DataOnly(f).load()

    return model, Tokenizer(bpe("vocab"), bpe("merges"))


def save(name, **values):
    arrays = {k: np.ascontiguousarray(x) for k, x in values.items()}
    info = {
        k: {
            "shape": list(v.shape),
            "dtype": v.dtype.str,
            "sha256": hashlib.sha256(v).hexdigest(),
        }
        for k, v in arrays.items()
    }
    np.savez(T / (name + ".npz"), **arrays)
    (R / (name + ".json")).write_text(json.dumps(info, indent=2) + "\n")
    print(name, arrays["x"].shape, flush=True)


@torch.inference_mode()
def run():
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    torch.manual_seed(4101)
    model, enc = model_and_bpe()
    dev = sys.argv[1] == "fit"
    # The first quarter is separate from 01's middle passages.
    contexts = []
    for b in DEV if dev else FRESH:
        raw = text(b).decode("ascii")
        part = raw[len(raw) // 4 : len(raw) // 2]
        ids = enc.encode(part)
        n = 4096 if dev else 2048
        assert len(ids) >= n and enc.decode(ids) == part
        contexts.append(np.array(ids[:n]).reshape(-1, 256))
    ids = np.vstack(contexts)
    x = torch.cat(
        [model(torch.from_numpy(batch)) for batch in np.split(ids, len(ids) // 8)]
    ).numpy()
    if dev:
        save("story-fit", x=x[:, 7::8].reshape(-1, 512), context=ids)
        return
    x = x[:, 31::32].reshape(-1, 512)
    book = np.repeat([int(b) for b in FRESH], 64)
    save(
        "story-fresh",
        x=x,
        book=book,
        context=ids,
        ab=np.tile(np.array([1, 0], "f"), (len(x), 1)),
    )
    net = load("late", 8101)[0].eval()
    coeff = np.asarray(POOL["heads"]["8101"])
    idx = Index()
    table = codes()
    values = []
    for b in FRESH:
        src = data(b)[0]
        rows = idx.ids(src)
        active = budget(
            raw_mask(table[rows // 4] >> ((rows % 4) * 2) & 3, get("frozen")["tie"], b)
        )
        start = (src.size // W // 4) * W
        assert start != (src.size // W // 2) * W
        block = src[start // 64 : (start + W) // 64]
        sel = np.flatnonzero(active[start : start + W])[::2]
        assert len(sel) == 128
        q, st = idx.query(block)
        x = state(net, torch.from_numpy(block)).numpy()
        values.append(
            (
                x[sel],
                q[sel],
                (features(st[sel]) @ coeff).astype("f"),
                np.full(len(sel), int(b)),
                start + sel,
            )
        )
    save(
        "tiny-fresh",
        **dict(zip(("x", "q", "ab", "book", "pos"), map(np.concatenate, zip(*values)))),
    )


if __name__ == "__main__":
    run()
