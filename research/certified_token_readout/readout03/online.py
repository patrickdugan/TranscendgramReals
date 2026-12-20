"""Use one native transformer path for all arms. Prompt lookup is causal."""

import ctypes as c
import hashlib
import json
import os
import sys
from time import perf_counter_ns

import numpy as np
import torch
from geometry import Nested, data
from reader import OUT, Tiles, config, geometry, save
from sources import DEV
from states import model_and_bpe

from freeze import FRESH, text
from kernel import Head, T
from reference import P, exact

ARMS = {
    "dense": ("dense", 0),
    "previous": ("previous", 0),
    "tiles": ("tiles", 0),
    "previous_draft": ("previous", 2),
    "fixed": ("tiles", 1),
    "combined": ("tiles", 2),
}
STEPS = 64
ROUNDS = 5
EOS = 256


def digest(arr):
    return hashlib.sha256(arr).hexdigest()


def prompts(enc, books):
    result = []
    for b in books:
        src = text(b).decode("ascii")
        chunk = src[len(src) * 3 // 4 :]
        ids = enc.encode(chunk)
        assert len(ids) > 1024 and enc.decode(ids) == chunk
        for start in (0, 768):
            tokens = ids[start : start + 32]
            fragment = enc.decode(tokens)
            assert enc.encode(fragment) == tokens
            result.append({"book": b, "start": start, "tokens": tokens})
    return result


class Decode:
    def __init__(self, model):
        self.model = model
        self.w = data("story", "dev")["w"]
        self.shape = geometry(self.w)
        self.heads = {
            "dense": Head(self.w, "dense", borrow=True),
            "previous": Nested(self.w, self.shape, "both", 32),
            "tiles": Tiles(self.w, self.shape, config()),
        }
        rope = model.layers[0].attention.rope
        arrays = [
            model.token_embeddings.weight,
            model.final_norm.weight,
            rope.cos_cache,
            rope.sin_cache,
        ]
        for layer in model.layers:
            a = layer.attention
            ff = layer.feed_forward_nn
            arrays.extend(
                [
                    layer.norm1.weight,
                    a.q_proj.weight,
                    a.k_proj.weight,
                    a.v_proj.weight,
                    a.output_proj.weight,
                    layer.norm2.weight,
                    ff.w1.weight,
                    ff.w3.weight,
                    ff.w2.weight,
                ]
            )
        expected = [(10000, 512), (512,), (256, 16), (256, 16)] + (
            [(512,)]
            + [(512, 512)] * 4
            + [(512,), (1344, 512), (1344, 512), (512, 1344)]
        ) * 4
        assert len(arrays) == 40
        for x, shape in zip(arrays, expected, strict=True):
            assert (
                x.is_contiguous()
                and x.dtype == torch.float32
                and tuple(x.shape) == shape
                and x.device.type == "cpu"
            )
        self.p = (P * 40)(*[x.data_ptr() for x in arrays])
        self.native = self.heads["tiles"].api.generate
        self.native.argtypes = [P] * 4 + [c.c_int] * 4 + [P] * 4
        self.native.restype = c.c_int

    def run(self, ids, arm, steps=STEPS, capture=False):
        ids = np.ascontiguousarray(ids, "i")
        if ids.ndim != 1 or not 0 < steps <= 255:
            raise ValueError("prompt")
        tag, policy = ARMS[arm]
        head = self.heads[tag]
        out = np.empty(steps, "i")
        stats = np.zeros(7, "i")
        ns = np.zeros(2, "i8")
        hidden = np.empty((steps, 512), "f") if capture else None
        status = self.native(
            self.p,
            None if tag == "tiles" else head.ptr,
            head.ptr if tag == "tiles" else None,
            ids.ctypes.data,
            len(ids),
            steps,
            EOS,
            policy,
            out.ctypes.data,
            stats.ctypes.data,
            ns.ctypes.data,
            hidden.ctypes.data if capture else None,
        )
        if status or not stats[2]:
            raise ValueError("invalid generation")
        return (out[: stats[2]], stats, ns, hidden[: stats[2]] if capture else None)

    def validate(self, ids, oracle=True):
        out, _, _, x = self.run(ids, "previous", capture=True)
        for arm in ARMS:
            got, stats, _, h = self.run(ids, arm, capture=True)
            if arm != "dense":
                assert np.array_equal(got, out) and np.array_equal(h, x), arm
            assert stats[1] >= stats[2] and stats[2] >= stats[0]
        # Re-evaluate the very same histories under the published torch path.
        inputs = torch.tensor([list(ids) + out[:-1].tolist()])
        torch_h = self.model(inputs)[0, len(ids) - 1 :].contiguous().numpy()
        torch_ids = (torch_h @ self.w.T).argmax(1)
        if oracle:
            truth = exact(self.w, x, None, np.tile(np.array([1, 0], "f"), (len(x), 1)))
            assert np.array_equal(out, truth)
        return (
            out,
            x,
            {
                "torch_max_abs": float(np.max(np.abs(torch_h - x))),
                "torch_id_changes": int(np.sum(torch_ids != out)),
                "states": digest(x),
                "outputs": out.tolist(),
            },
        )


def pilot(dec, inputs):
    for p in inputs:
        ids = p["tokens"]
        _, _, audit = dec.validate(ids, False)
        for arm in ARMS:
            out, stats, t, _ = dec.run(ids, arm)
            print(
                p["book"],
                arm,
                len(out),
                stats[:3].tolist(),
                np.round(t[1] / len(out) / 1000, 1),
                audit["torch_max_abs"],
                audit["torch_id_changes"],
                flush=True,
            )


def paired(records, arm, control):
    # Preserve both prompts and all repeated measurements within each book.
    if arm == control:
        return {"ratio": 1.0, "book_ci95": [1.0, 1.0], "wins": 0}
    t = np.zeros((2, len(FRESH)))
    for r in records:
        if r["arm"] in (arm, control):
            t[int(r["arm"] == control), list(FRESH).index(r["book"])] += r["wall_ns"]
    rng = np.random.default_rng(33409)
    idx = rng.integers(len(FRESH), size=(10000, len(FRESH)))
    ratio = t[0, idx].sum(1) / t[1, idx].sum(1)
    return {
        "ratio": float(t[0].sum() / t[1].sum()),
        "book_ci95": np.quantile(ratio, [0.025, 0.975]).tolist(),
        "wins": int(np.sum(t[0] < t[1])),
    }


def generate(dec, enc, repeat=False):
    entries = json.loads((OUT / "prompts.json").read_text())
    assert entries == prompts(enc, FRESH)
    checks = []
    all_x = []
    for i, item in enumerate(entries):
        out, x, audit = dec.validate(item["tokens"])
        checks.append(audit)
        all_x.append(x)
        print("validated", i, len(x), audit["torch_id_changes"], flush=True)
    states = np.concatenate(all_x)
    state_record = {
        "prompts": checks,
        "hidden_sha256": digest(states),
        "exact_ids": len(states),
        "oracle_disagreements": 0,
    }
    if repeat:
        assert json.loads((OUT / "checks.json").read_text()) == state_record
    else:
        save("checks", state_record)
    np.save(T / "generated03.npy", states)
    seed = 33120 if repeat else 33119
    trial = np.random.default_rng(seed)
    records = []
    # Exclude model/index initialization and one short warmup per arm.
    for arm in ARMS:
        dec.run(entries[0]["tokens"], arm, 8)
    for r in range(ROUNDS):
        for i in trial.permutation(len(entries)):
            item = entries[i]
            prompt = enc.decode(item["tokens"])
            for arm in trial.permutation(list(ARMS)):
                begin = perf_counter_ns()
                ids = enc.encode(prompt)
                out, stats, ts, _ = dec.run(ids, arm)
                decoded = enc.decode(out.tolist())
                wall = perf_counter_ns() - begin
                assert ids == item["tokens"] and isinstance(decoded, str)
                changes = sum(a != b for a, b in zip(out, checks[i]["outputs"])) + abs(
                    len(out) - len(checks[i]["outputs"])
                )
                if arm != "dense" and changes:
                    raise AssertionError("certified token path changed")
                records.append(
                    {
                        "round": r,
                        "prompt": int(i),
                        "book": item["book"],
                        "arm": arm,
                        "wall_ns": wall,
                        "prefill_ns": int(ts[0]),
                        "decode_ns": int(ts[1]),
                        "changes": int(changes),
                        **dict(
                            zip(
                                (
                                    "batches",
                                    "positions",
                                    "emitted",
                                    "fallback",
                                    "compressed",
                                    "full",
                                    "eos",
                                ),
                                stats.tolist(),
                            )
                        ),
                    }
                )
        print("round", r, flush=True)
    summary = {}
    for arm in ARMS:
        selected = [z for z in records if z["arm"] == arm]
        sums = {
            k: sum(z[k] for z in selected)
            for k in (
                "batches",
                "positions",
                "emitted",
                "fallback",
                "compressed",
                "full",
                "eos",
                "changes",
            )
        }
        n = sums["emitted"]
        summary[arm] = {
            **sums,
            "total_us_per_output": sum(z["wall_ns"] for z in selected) / n / 1000,
            "decode_us_per_output": sum(z["decode_ns"] for z in selected) / n / 1000,
            "combined_vs_this": paired(records, "combined", arm),
            "prompt_time_ms_p50_p95": (
                np.quantile([z["wall_ns"] for z in selected], [0.5, 0.95]) / 1e6
            ).tolist(),
        }
        print(arm, summary[arm], flush=True)
    save(
        "repeat" if repeat else "online",
        {
            "arms": ARMS,
            "seed": seed,
            "rounds": ROUNDS,
            "summary": summary,
            "raw": records,
        },
    )


@torch.inference_mode()
def main():
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    torch.set_num_threads(1)
    torch.manual_seed(4101)
    model, enc = model_and_bpe()
    assert enc.vocab[EOS] == b"<|endoftext|>"
    cmd = sys.argv[1]
    if cmd == "freeze":
        save("prompts", prompts(enc, FRESH))
        return
    dec = Decode(model)
    if cmd == "pilot":
        pilot(dec, prompts(enc, DEV)[:2])
    else:
        generate(dec, enc, cmd == "repeat")


if __name__ == "__main__":
    main()
