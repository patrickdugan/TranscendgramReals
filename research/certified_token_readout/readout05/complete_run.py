"""Post-hoc secondary challenge, fixed in COMPLETE.md."""

import json
from pathlib import Path

import numpy as np
import torch
from model import get

from arctic_test import Arctic
from bench import WARM, T
from decoder import Decoder, stock


@torch.inference_mode()
def main():
    m, tok = get()
    d = Decoder(m, tok)
    if d.reason:
        raise RuntimeError(d.reason)

    def call(arm, user, n):
        if arm == "arctic":
            return d._run(user, n, arm, True, None, external=Arctic)
        if arm == "stock":
            return stock(m, tok, user, n)
        return d.generate(user, n, policy=arm, audit=True)

    rng = np.random.default_rng(50196)
    jobs = json.loads(Path(__file__).with_name("complete.json").read_text())
    arms = ["stock", "transfer", "suffix", "arctic"]
    for a in arms:
        call(a, WARM, 4)
    with (T / "complete.jsonl").open("x") as f:
        for i in rng.permutation(len(jobs)).tolist():
            job = jobs[i]
            for a in rng.permutation(arms).tolist():
                r = call(a, job["user"], job["limit"])
                rec = dict(
                    case=i,
                    arm=a,
                    ids=r.ids,
                    text=r.text,
                    bf16_logits_sha256=r.digest,
                    **r.counts,
                )
                print(json.dumps(rec, separators=(",", ":")), file=f, flush=True)
                print(i, a, len(r.ids), r.counts["wall_ns"] / 1e9, flush=True)


if __name__ == "__main__":
    main()
