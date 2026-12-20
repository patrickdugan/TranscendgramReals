"""The proposal uses dev second moments. The certificate checks rounded inputs."""

import ctypes as c
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from kernel import COUNTERS, Head, R, T, array
from reference import P, exact, lib

lib.configure.argtypes = [P] * 4 + [c.c_int] * 2
lib.configure.restype = c.c_int
POLICIES = ("anchor", "bound", "both")
BLOCK = {"tiny": 8, "story": 32}
ROOT = Path(os.environ["ROOT"])


def read(key):
    return json.loads((R / f"{key}.json").read_text())


def save(name, value):
    (R / f"{name}.json").write_text(json.dumps(value, allow_nan=False, indent=2) + "\n")


def data(name, split):
    with np.load(T / f"{name}-{split}.npz") as f:
        result = dict(f)
    if split in ("dev", "test"):
        info = json.loads((ROOT / "receipts/frozen.json").read_text())[
            name + "-" + split
        ]
    else:
        info = read(name + "-" + split)
    actual = {
        k: {
            "shape": list(v.shape),
            "dtype": v.dtype.str,
            "sha256": hashlib.sha256(v).hexdigest(),
        }
        for k, v in result.items()
    }
    if info != actual:
        raise ValueError("input hash mismatch " + name + "-" + split)
    return result


def power(a, p):
    s, u = np.linalg.eigh(a)
    return (u * np.maximum(s, 1e-10) ** p) @ u.T


def proposal(w, hidden, portion):
    # Give the rows most likely to be skipped a shared ellipsoid. Re-estimate
    # its center and shape once on the rows with smallest transformed residual.
    def moment(x):
        cov = x.T @ x / len(x)
        return cov + np.eye(len(cov)) * (0.003 * np.trace(cov) / len(cov))

    h = moment(hidden.astype("d"))
    ids = np.argsort(-np.linalg.norm(w, axis=1), kind="stable")
    for _ in range(2):
        tail = w[ids[: int(portion * len(w))]].astype("d")
        center = tail.mean(0).astype("f")
        root = power(moment(tail - center), 0.5)
        metric = root @ power(root @ h @ root, -0.5) @ root
        u = np.ascontiguousarray(np.linalg.cholesky(metric).T, "f")
        coeff = np.ascontiguousarray(
            (w.astype("d") - center) @ np.linalg.inv(u.astype("d")), "f"
        )
        ids = np.argsort(np.linalg.norm(coeff, axis=1), kind="stable")
    return center, u, coeff


class Nested(Head):
    def __init__(self, w, metric, policy, block, log_prior=False):
        start = perf_counter_ns()
        super().__init__(w, "adaptive", block, log_prior=log_prior, borrow=True)
        center, u, beta = metric
        d = self.d
        if lib.configure(
            self.ptr,
            array(center, (d,)),
            array(u, (d, d)),
            array(beta, (self.v, d)),
            block,
            POLICIES.index(policy) + 1,
        ):
            raise ValueError("invalid proposal")
        self.setup_ns = perf_counter_ns() - start
        self.mode = policy


def train_states(name):
    return data(name, "fit" if name == "story" else "dev")["x"]


def build(name, arm, w):
    t = perf_counter_ns()
    if arm in POLICIES:
        inputs = proposal(w, train_states(name), read("dev")[name]["chosen"])
        head = Nested(w, inputs, arm, BLOCK[name], log_prior=name == "tiny")
    else:
        mode, block = (
            (("ordered" if name == "story" else "ball"), 128)
            if arm == "previous"
            else (arm, 1)
        )
        head = Head(w, mode, block, log_prior=name == "tiny", borrow=True)
    head.total_ns = perf_counter_ns() - t
    return head


def dev():
    result = {}
    for name in ("tiny", "story"):
        a = data(name, "dev")
        w = a["w"]
        train = train_states(name)
        ids = exact(w, a["x"], a.get("q"), a["ab"])
        trials = []
        for portion in (0.25, 0.35, 0.4, 0.5):
            t = perf_counter_ns()
            inputs = proposal(w, train, portion)
            head = Nested(w, inputs, "both", BLOCK[name], log_prior=name == "tiny")
            setup = perf_counter_ns() - t
            order = np.arange(len(ids))
            head.measure(a, order[:64])
            out, ns = head.measure(a, order)
            assert np.array_equal(out[:, 0], ids) and not out[:, 4].any()
            item = {
                "portion": portion,
                "setup_ns": setup,
                "mean": dict(zip(COUNTERS, out[:, 1:].mean(axis=0).tolist())),
                "skip": float(1 - out[:, 2].mean() / len(w)),
                "p50_ns": float(np.median(ns)),
                "proposal_sha256": [hashlib.sha256(z).hexdigest() for z in inputs],
            }
            print(
                name,
                portion,
                item["skip"],
                item["p50_ns"],
                item["mean"]["full"],
                flush=True,
            )
            trials.append(item)
        winner = max(trials, key=lambda x: x["skip"])
        result[name] = {
            "chosen": winner["portion"],
            "block": BLOCK[name],
            "trials": trials,
        }
    save("dev", result)


if __name__ == "__main__":
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    dev()
