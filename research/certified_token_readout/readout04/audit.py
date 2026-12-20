"""Independent exhaustive checks and stock Qwen BF16 comparisons."""

import json

import numpy as np
import torch

from engine import project
from model import OUT, D, V, W, digest, get, prompts, save


def records():
    cases = json.loads((OUT / "prompts.json").read_text())
    timing = json.loads((OUT / "timing.json").read_text())
    a = np.load(W / "states.npy")
    n = 0
    result = []
    for i, p in enumerate(cases):
        r = next(
            z for z in timing["raw"] if z["prompt"] == i and z["arm"] == "combined"
        )
        x = a[n : n + len(r["ids"])]
        assert r["hidden"] == digest(x)
        result.append((p, r["ids"], x))
        n += len(x)
    assert n == len(a)
    return result


def ints(x):
    # A common exact integer unit for all finite binary32 values.
    return [
        n << (150 - d.bit_length()) for n, d in (float(z).as_integer_ratio() for z in x)
    ]


def oracle(w, x):
    # No index, score approximation, or native code from either readout.
    assert (
        w.shape == (V, D)
        and x.shape[1] == D
        and abs(w).max() <= 2
        and abs(x).max() <= 512
    )
    # All original vocabulary rows in binary64. Exact integer rescoring of the
    # best two and of any possible tie or reversal, using a generous error bound.
    scores = np.empty((len(x), V), dtype="d")
    for i in range(0, V, 4096):
        scores[:, i : i + 4096] = x.astype("d") @ w[i : i + 4096].astype("d").T
    assert np.isfinite(scores).all()
    rows = []
    for h, s in zip(x, scores, strict=True):
        threshold = np.partition(s, -2)[-2] - 2**-14
        possible = np.flatnonzero(s >= threshold)
        b = ints(h)

        def exact(j, b=b):
            return sum(p * q for p, q in zip(b, ints(w[j]), strict=True))

        ranked = sorted(
            ((exact(int(j)), int(j)) for j in possible),
            key=lambda pair: (-pair[0], pair[1]),
        )
        (a, i), (b2, j) = ranked[:2]
        rows.append(
            {
                "id": i,
                "second": j,
                "margin": (a - b2) * 2.0**-298,
                "integer_rows": len(ranked),
            }
        )
    return rows, scores


@torch.inference_mode()
def run():
    m, tok = get()
    cases = records()
    assert [p for p, _, _ in cases] == prompts(tok)
    x = np.concatenate([h for _, _, h in cases])
    w = m.lm_head.weight.float().numpy()
    assert digest(w) == json.loads((OUT / "geometry.json").read_text())["inputs"]["w"]
    rows, scores = oracle(w, x)
    ids = [j for _, seq, _ in cases for j in seq]
    assert [row["id"] for row in rows] == ids
    print("exhaustive oracle verified", len(rows), flush=True)
    # Serial BF16 Transformer, forced to consume the exact recorded history even
    # when its own top ID differs. No generation filters or prompt stop rules.
    k = 0
    for i, (p, seq, h) in enumerate(cases):
        cache = None
        for offset, token in enumerate(seq):
            native = torch.from_numpy(h[offset]).bfloat16()
            own = project(m.lm_head.weight, native, True).numpy()
            stock_head = m.lm_head(native[None])[0].float().numpy()
            step = p["ids"] if offset == 0 else [seq[offset - 1]]
            out = m.model(torch.tensor([step]), past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            original = out.last_hidden_state[0, -1]
            original_logits = m.lm_head(original[None])[0].float().numpy()
            rows[k].update(
                prompt=i,
                step=offset,
                native_dense=int(own.argmax()),
                stock_head=int(stock_head.argmax()),
                stock_full=int(original_logits.argmax()),
                native_logit_linf=float(abs(scores[k] - own).max()),
                stock_head_logit_linf=float(abs(scores[k] - stock_head).max()),
                stock_full_logit_linf=float(abs(scores[k] - original_logits).max()),
                hidden_linf=float((original.float() - native.float()).abs().max()),
            )
            k += 1
        print("stock", p["name"], k, flush=True)
    summary = {
        key: sum(r[key] != r["id"] for r in rows)
        for key in ("native_dense", "stock_head", "stock_full")
    }
    for key in (
        "native_logit_linf",
        "stock_head_logit_linf",
        "stock_full_logit_linf",
        "hidden_linf",
    ):
        summary[key] = max(r[key] for r in rows)
    print(summary)
    save(
        "audit",
        {
            "states": digest(x),
            "n": len(rows),
            "oracle_errors": 0,
            "summary": summary,
            "rows": rows,
        },
    )


if __name__ == "__main__":
    run()
