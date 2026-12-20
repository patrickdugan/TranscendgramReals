"""Evaluate the untouched pilot or freeze pre-head states. No optimizer."""

import hashlib
import json
import os
import pickle
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from common import POOL, Index, S, W, codes, data, get, tok
from model import features, load
from precision import state
from select_gate import budget, raw_mask
from sources import DEV, TEST

T = Path(os.environ["T"])
R = Path(os.environ["RESULTS"])
os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
torch.set_num_threads(1)


def replay():
    import precision

    from reference import exact

    # Compare each bounded reference call with the independent integer oracle.
    # Upstream also checks the adaptive result against that reference.
    checked = 0

    class Audited(precision.Reader):
        def kernel(self, values, mode):
            nonlocal checked
            out = super().kernel(values, mode)
            if mode == 0:
                settled = out.copy()
                precision.resolve(self, values, settled)
                expected = exact(self.w, *values)
                if not np.array_equal(expected, settled[:, 0]):
                    raise RuntimeError("integer oracle disagrees with pilot")
                checked += len(out)
            return out

    # Do not count or time extra oracle calls in the repeated timing rounds.
    pilot_bench, original = precision.benchmark, precision.Reader
    precision.benchmark = lambda reader, values: pilot_bench(original(reader.w), values)
    precision.Reader = Audited
    reference = get("precision")

    def receipt(name, result):
        assert name == "precision"
        for k in ("info", "per_seed"):
            if result[k] != reference[k]:
                raise RuntimeError(f"replay mismatch in {k}")
        assert checked == result["info"]["total"]
        result["oracle"] = {"checked": checked, "disagreements": 0}
        (R / "replay.json").write_text(json.dumps(result, indent=2) + "\n")

    precision.dump = receipt
    precision.run()


# Local identifiers also fix the QTP tie-breaking random stream.
FRESH = dict(
    zip(
        map(str, range(601, 608)),
        (
            "blake-poems",
            "bryant-stories",
            "burgess-busterbrown",
            "carroll-alice",
            "chesterton-brown",
            "melville-moby_dick",
            "whitman-leaves",
        ),
    )
)


def text(book):
    if book in FRESH:
        with zipfile.ZipFile(T / "gutenberg.zip") as archive:
            return archive.read("gutenberg/" + FRESH[book] + ".txt")
    return Path(f"inputs/{book}.txt").read_bytes()


def tokens():
    receipt = {}
    for book in DEV + TEST + list(FRESH):
        src = text(book)
        t = tok()
        start = time.perf_counter_ns()
        ids = t.encode(src)
        ns = time.perf_counter_ns() - start
        np.save(S / f"{book}.npy", ids)
        receipt[book] = {
            "sha256": hashlib.sha256(src).hexdigest(),
            "source": FRESH.get(book, "qtp10/inputs/" + book + ".txt"),
            "tokens": len(ids),
            "encode_ns": ns,
        }
    return receipt


def tiny():
    model = load("late", 8101)[0].eval()
    coeff = np.array(POOL["heads"]["8101"])
    idx = Index()
    table = codes()
    for split, books, n in (("dev", DEV, 64), ("test", FRESH, 128)):
        values = []
        for book in books:
            x = data(book)[0]
            rows = idx.ids(x)
            hit = raw_mask(
                table[rows // 4] >> ((rows % 4) * 2) & 3, get("frozen")["tie"], book
            )
            active = budget(hit)
            # One frozen mid-book quota window. Choose routed positions uniformly.
            start = (x.size // W // 2) * W
            block = x[start // 64 : (start + W) // 64]
            select = np.flatnonzero(active[start : start + W])[:: (W // 10) // n][:n]
            assert len(select) == n
            q, st = idx.query(block)
            h = state(model, torch.from_numpy(block)).numpy()
            ab = (features(st[select]) @ coeff).astype("f")
            values.append(
                (h[select], q[select], ab, np.full(n, int(book)), start + select)
            )
        yield (
            "tiny",
            split,
            dict(
                w=model.emb.weight.numpy(),
                **dict(
                    zip(
                        ("x", "q", "ab", "book", "pos"),
                        map(np.concatenate, zip(*values)),
                    )
                ),
            ),
        )


class DataOnly(pickle.Unpickler):
    def find_class(self, *args):
        raise ValueError("unexpected object in BPE data")


def story():
    from storylm.model.transformer_lm import TransformerLM
    from tokenizer import Tokenizer

    src = T / "story"
    config = json.loads((src / "config.json").read_text())
    del config["source_experiment"], config["final_validation_loss"]
    model = TransformerLM(**config, device="cpu").eval()
    model.load_state_dict(
        torch.load(src / "weights.pt", map_location="cpu", weights_only=True)
    )

    def bpe(name):
        with (src / f"tinystories_{name}.pkl").open("rb") as f:
            return DataOnly(f).load()

    enc = Tokenizer(bpe("vocab"), bpe("merges"))
    w = model.output_projection.weight.numpy()
    assert w.shape == (10000, 512)
    model.output_projection = torch.nn.Identity()
    for split, books, n in (("dev", DEV, 32), ("test", FRESH, 64)):
        values = []
        for book in books:
            src_text = text(book).decode("ascii")
            fragment = src_text[len(src_text) // 2 : len(src_text) // 2 + 16384]
            ids = enc.encode(fragment)
            assert enc.decode(ids) == fragment and len(ids) >= 2048
            ids = np.array(ids[:2048]).reshape(8, 256)
            x = model(torch.from_numpy(ids)).numpy()
            pos = np.arange(256 // (n // 8) - 1, 256, 256 // (n // 8))
            values.append(
                (
                    x[:, pos].reshape(n, 512),
                    np.full(n, int(book)),
                    (np.arange(8)[:, None] * 256 + pos).ravel(),
                    ids,
                )
            )
        yield (
            "story",
            split,
            dict(
                w=w,
                ab=np.tile(np.array([1.0, 0.0], "f"), (len(books) * n, 1)),
                **dict(
                    zip(
                        ("x", "book", "pos", "context"),
                        map(np.concatenate, zip(*values)),
                    )
                ),
            ),
        )


@torch.inference_mode()
def main():
    if sys.argv[1] == "replay":
        tokens()
        replay()
        return
    torch.manual_seed(4101)
    enc = tokens()
    (R / "encoding.json").write_text(json.dumps(enc, indent=2) + "\n")
    manifest = {}
    for gen in (tiny, story):
        for name, split, batch in gen():
            key = f"{name}-{split}"
            arrays = {k: np.ascontiguousarray(v) for k, v in batch.items()}
            np.savez(T / f"{key}.npz", **arrays)
            manifest[key] = {
                k: {
                    "dtype": v.dtype.str,
                    "shape": v.shape,
                    "sha256": hashlib.sha256(v).hexdigest(),
                }
                for k, v in arrays.items()
            }
            print(
                key,
                arrays["x"].shape,
                abs(arrays["w"]).max(),
                abs(arrays["x"]).max(),
                flush=True,
            )
    (R / "frozen.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
