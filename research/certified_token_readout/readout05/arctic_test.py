"""Supplementary matched comparison against the pinned Arctic suffix tree."""

import json
import time

import numpy as np
import torch
from arctic_inference.suffix_decoding.cache import SuffixDecodingCache
from model import get

from bench import CASES, WARM, T
from decoder import Decoder


class Arctic:
    def __init__(self, prompt):
        self.cache = SuffixDecodingCache(max_cached_requests=0)
        self.cache.start_request(0, prompt)
        self.prompt = prompt.copy()
        self.done = 0

    def predict(self, answer, tok, limit):
        self.cache.add_active_response(0, answer[self.done :])
        self.done = len(answer)
        return list(
            self.cache.speculate(
                0, self.prompt + answer, max_spec_tokens=limit
            ).token_ids
        )


@torch.inference_mode()
def run():
    m, tok = get()
    d = Decoder(m, tok)
    if d.reason:
        raise RuntimeError(d.reason)

    def call(arm, text, limit):
        if arm == "transfer":
            return d.generate(text, limit, policy=arm, audit=True)
        return d._run(text, limit, arm, True, None, external=Arctic)

    for arm in ("transfer", "arctic"):
        call(arm, WARM, 4)
    cases = json.loads(CASES.read_text())[:12]
    rng = np.random.default_rng(50194)
    order = rng.integers(2, size=len(cases))
    with (T / "arctic.jsonl").open("x") as f:
        for i in rng.permutation(len(cases)).tolist():
            case = cases[i]
            arms = ("transfer", "arctic")
            for arm in arms if not order[i] else arms[::-1]:
                start = time.perf_counter_ns()
                result = call(arm, case["user"], case["limit"])
                row = {
                    "arm": arm,
                    "case": i,
                    "ids": result.ids,
                    "bf16_logits_sha256": result.digest,
                    "caller_ns": time.perf_counter_ns() - start,
                    **result.counts,
                }
                print(json.dumps(row, separators=(",", ":")), file=f, flush=True)
                print(
                    arm,
                    i,
                    row["calls"],
                    row["accepted"],
                    row["wall_ns"] / 1e9,
                    flush=True,
                )


if __name__ == "__main__":
    run()
