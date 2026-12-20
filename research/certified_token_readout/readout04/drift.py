"""Calibration on a dev fragment. Compare the same histories at each batch width."""

import time

import torch

from engine import install
from model import DEV, book, digest, get, save


@torch.inference_mode()
def check():
    m, tok = get()
    ids = torch.tensor(tok.encode(book(DEV[0])[:1500])[:92])[None]
    result = []
    for mode in ("stock", "stable"):
        if mode == "stable":
            install(m)
        for j in (1, 2, 3, 4):
            kv = m.model(ids[:, :64], use_cache=True).past_key_values
            t = time.perf_counter()
            hs = []
            for k in range(0, 12, j):
                hs.append(
                    m.model(
                        ids[:, 64 + k : 64 + k + j], past_key_values=kv, use_cache=True
                    ).last_hidden_state
                )
            elapsed = (time.perf_counter() - t) * j / 12
            y = torch.cat(hs, 1).float()
            if j == 1:
                base = y
            info = {
                "mode": mode,
                "width": j,
                "batch_seconds": elapsed,
                "changed": int((base != y).sum()),
                "max_abs": float((base - y).abs().max()),
                "sha256": digest(y.numpy()),
            }
            print(info, flush=True)
            result.append(info)
    save("drift", result)
    assert not any(r["changed"] for r in result if r["mode"] == "stable")


if __name__ == "__main__":
    check()
