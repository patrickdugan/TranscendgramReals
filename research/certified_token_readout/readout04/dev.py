"""Check speed, accuracy and tail cutoff on calibration states alone."""

from time import perf_counter

import numpy as np
import torch

from engine import Heads
from model import W, get, save


@torch.inference_mode()
def dev():
    m, _ = get()
    heads = Heads(m)
    x = torch.from_numpy(np.load(W / "fit.npy")[15::96]).bfloat16()
    print("setup", heads.setup, flush=True)
    rng = np.random.default_rng(617)
    ref = []
    all_stats = {}
    for name in ("previous", "tiles", "dense"):
        trial = []
        answers = np.zeros(len(x), "i")
        for i in rng.permutation(len(x)):
            start = perf_counter()
            j, s = heads.rank(x[i], name)
            trial.append((i.item(), (perf_counter() - start) * 1000, *s))
            answers[i] = j
        if name == "previous":
            ref = answers
        print(
            name,
            np.mean(trial, 0),
            np.median(trial, 0),
            sum(answers != ref),
            flush=True,
        )
        if name == "tiles":
            np.testing.assert_array_equal(answers, ref)
        all_stats[name] = {"rows": trial, "ids": answers.tolist()}
    save("dev", all_stats)


if __name__ == "__main__":
    dev()
