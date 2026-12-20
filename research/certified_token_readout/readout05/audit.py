"""Independently reconcile the additional receipts using NumPy and plain Python."""

import argparse
import json

import numpy as np

from complete_cases import generate
from replay import rubric
from summarize import EOS, HERE, read, verify


def validate_stress(root):
    stress = json.loads((root / "stress.json").read_bytes())
    assert stress["cancelled"]
    checks = stress["widths"]
    assert [r["width"] for r in checks] == ["reference"] + list(range(1, 9))
    assert len({r["digest"] for r in checks}) == 1
    for r in checks:
        assert r["unequal_bits_by_tensor"] == [0, 0, 0] and r["max_abs"] == [0, 0, 0]
    probes = stress["stress"]
    assert len(probes) == 6 and probes[0] == probes[-1]
    assert max(r["input_tokens"] for r in probes) >= 1024
    for r in probes:
        assert r["digest"] == r["reference_digest"] and r["ids"] == r["reference_ids"]
        assert r["eos"] == (r["ids"][-1] in EOS)
        assert len(r["ids"]) <= r["limit"] and (r["eos"] or len(r["ids"]) == r["limit"])
    smoke = json.loads((root / "smoke.json").read_bytes())
    for key in ("checked", "stock"):
        d = smoke[key]
        assert d["info"]["ready"] and d["info"]["accelerated"] == (key == "checked")
        out = d["outputs"]
        assert len(out) == 6
        assert out[1:4] == [{"error": "invalid_request"}] * 3
        assert out[0]["ids"] == out[-1]["ids"]
        for i in (0, 4, 5):
            assert out[i]["route"] == ("transfer" if key == "checked" else "stock")
            assert out[i]["shadow"] == (key == "checked")
            assert out[i]["ids"] == smoke["stock"]["outputs"][i]["ids"]
    return sum(len(p["ids"]) for p in probes)


def validate_replay(root):
    detail = json.loads((root / "replay.json").read_bytes())
    paired = read(root / "paired.jsonl")
    prompts = json.loads((HERE / "cases.json").read_bytes())
    assert len(detail["scores"]) == 12
    for i, r in enumerate(detail["scores"]):
        assert r == rubric(i, prompts[i], r["generated"])
    assert detail["canonical_prefixes"] == sum(
        r["exact_prefix"] for r in detail["scores"]
    )
    assert detail["matched_runs_reconstructed"] == len(paired)
    assert len(detail["rows"]) == 20
    multi = novel = beyond = 0
    saved = json.loads((root / "copy_bound.json").read_bytes())
    assert len(saved) == 12
    refs = {r["case"]: r for r in read(root / "stock.jsonl") if r["arm"] == "stock"}
    for i, x in enumerate(detail["rows"]):
        assert x["name"] == prompts[i]["name"] and x["case"] == i
        for r in paired:
            if r["arm"] == "transfer" and r["case"] == i:
                for key in (
                    "calls",
                    "accepted",
                    "proposed",
                    "transfer_accepted",
                    "transfer_proposed",
                    "transfer_calls",
                ):
                    assert x[key] == r[key]
                assert len(x["trace"]) == r["transfer_calls"]
                for b in x["trace"]:
                    draft = b["draft"]
                    j = b["offset"]
                    n = b["accepted"]
                    assert draft[:n] == r["ids"][j : j + n]
                    assert n == len(draft) or draft[n] != r["ids"][j + n]
                    assert 0 <= b["literal_max"] <= n
        assert x["transfer_accepted"] == sum(b["accepted"] for b in x["trace"])
        if i < 12:
            entry = saved[i]
            prompt = entry["prompt_ids"]
            assert entry["case"] == i and len(prompt) == refs[i]["input_tokens"]
            assert entry["actual_calls"] == x["calls"]
            ids = refs[i]["ids"]
            # Independent forward shortest path through the committed lengths.
            steps = [1e6] * (len(ids) + 1)
            steps[1] = 1
            for j in range(1, len(ids)):
                prev = prompt + ids[:j]
                for k in range(min(8, len(ids) - j)):
                    if any(
                        prev[t : t + k] == ids[j : j + k]
                        for t in range(len(prev) - k + 1)
                    ):
                        steps[j + k + 1] = min(steps[j + k + 1], steps[j] + 1)
            assert steps[-1] == entry["min_calls"]
            for b in x["trace"]:
                prev = prompt + ids[: b["offset"]]
                a = b["draft"][: b["accepted"]]
                longest = max(
                    k
                    for k in range(len(a) + 1)
                    if any(prev[t : t + k] == a[:k] for t in range(len(prev) - k + 1))
                )
                assert longest == b["literal_max"]
                if b["accepted"] >= 2:
                    diff = b["accepted"] - b["literal_max"]
                    multi += 1
                    novel += diff > 0
                    beyond += diff
    assert [multi, novel, beyond] == [
        detail[k]
        for k in (
            "primary_multitoken_blocks",
            "absent_as_one_span",
            "accepted_beyond_one_span",
        )
    ]


def complete(root):
    data = read(root / "complete.jsonl")
    jobs = json.loads((HERE / "complete.json").read_text())
    assert jobs == list(generate())
    names = ["stock", "transfer", "suffix", "arctic"]
    rng = np.random.default_rng(50196)
    assert [(r["case"], r["arm"]) for r in data] == [
        (i, a)
        for i in rng.permutation(6).tolist()
        for a in rng.permutation(names).tolist()
    ]
    correct = []
    different = []
    finished = []
    nonblank = []
    for i, job in enumerate(jobs):
        ref = next(r for r in data if r["case"] == i and r["arm"] == "stock")
        if ref["ids"][-1] in EOS:
            finished.append(i)
            # Post-hoc sensitivity only. Preserve every nonblank line, in order.
            lines = [line.rstrip() for line in ref["text"].splitlines() if line.strip()]
            if lines == job["expected"].splitlines():
                nonblank.append(i)
            if ref["text"].rstrip() == job["expected"]:
                correct.append(i)
        for r in data:
            if r["case"] != i:
                continue
            assert r["wall_ns"] > 0 and 1 <= len(r["ids"]) <= job["limit"]
            assert not EOS.intersection(r["ids"][:-1]) and (
                len(r["ids"]) == job["limit"] or r["ids"][-1] in EOS
            )
            if any(
                r[k] != ref[k]
                for k in ("text", "ids", "bf16_logits_sha256", "input_tokens")
            ):
                different.append([i, r["arm"]])

    def costs(indices):
        out = {}
        for a in names:
            rr = [r for r in data if r["case"] in indices and r["arm"] == a]
            out[a] = sum(r["wall_ns"] for r in rr) / 1e9
        return out

    return {
        "ended": finished,
        "correct": correct,
        "ignoring_empty_lines_and_line_end_spaces": nonblank,
        "errors": different,
        "all_seconds": costs(range(6)),
        "correct_seconds": costs(correct),
        "outputs_per_method": sum(len(r["ids"]) for r in data if r["arm"] == "stock"),
    }


def service(root):
    data = json.loads((root / "service.json").read_bytes())
    refs = {
        r["case"]: r["ids"] for r in read(root / "stock.jsonl") if r["arm"] == "stock"
    }
    calls = data["requests"]
    assert [(r["round"], r["case"]) for r in calls] == [
        (k, i)
        for k, order in enumerate((range(12), reversed(range(12))))
        for i in order
    ]
    for row in calls:
        r = row["response"]
        assert r["ids"] == refs[row["case"]] and r["route"] == "transfer"
        assert not r["shadow"] and not r["reason"]
        assert row["client_ns"] >= r["elapsed_ns"] >= r["stats"]["wall_ns"] > 0
    ns = np.array([r["client_ns"] for r in calls])
    generated = sum(len(r["response"]["ids"]) for r in calls)
    return {
        "startup_s": data["startup_ns"] / 1e9,
        "requests": len(calls),
        "client_ms_per_token": ns.sum() / generated / 1e6,
        "seconds_p50_p95": np.quantile(ns / 1e9, [0.5, 0.95]).tolist(),
        "rss_GiB_ready_pass1_pass2_peak": [
            v / 2**20
            for v in (
                data["ready_rss_kib"],
                calls[11]["rss_kib"],
                calls[-1]["rss_kib"],
                data["rss_peak_kib"],
            )
        ],
    }


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=type(HERE), nargs="?", default=HERE / "receipts")
    args = parser.parse_args()
    root = args.root
    results = verify(root)
    assert results == json.loads((root / "results.json").read_bytes())
    assert not results["arctic_errors"] and not results["parity_errors"]
    validate_replay(root)
    print("Stress positions", validate_stress(root))
    print("Service", service(root))
    post = complete(root)
    print("Complete responses", post)
    assert not post["errors"]
    print("Receipt checks passed. Primary statistical gate:", results["primary_pass"])


if __name__ == "__main__":
    main()
