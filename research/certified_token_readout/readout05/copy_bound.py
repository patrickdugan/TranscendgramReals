"""Post-hoc lower bound on target calls with one contiguous copy per draft."""

import argparse
import json
import os
from pathlib import Path

from summarize import EOS, HERE, read


def minimum_calls(prompt, answer):
    """Free oracle alignment, no anchor required. No EOS before the cap."""
    if not answer or EOS.intersection(answer):
        raise ValueError("requires a capped, EOS-free trajectory")
    # f[i] is the fewest additional verifier calls after committing i choices.
    f = [0] * (len(answer) + 1)
    for i in range(len(answer) - 1, 0, -1):
        history = prompt + answer[:i]
        longest = 0
        for k in range(1, min(7, len(answer) - i - 1) + 1):
            desired = answer[i : i + k]
            if not any(
                history[j : j + k] == desired for j in range(len(history) - k + 1)
            ):
                break
            longest = k
        f[i] = 1 + min(f[i + 1 : i + longest + 2])
    return 1 + f[1]


def analyze(root):
    from transformers import AutoTokenizer

    from decoder import encode

    tokenizer = AutoTokenizer.from_pretrained(
        Path(os.environ["W"]) / "qwen", local_files_only=True, trust_remote_code=False
    )
    cases = json.loads((HERE / "cases.json").read_text())[:12]
    refs = {r["case"]: r for r in read(root / "stock.jsonl") if r["arm"] == "stock"}
    runs = {
        r["case"]: r
        for r in read(root / "paired.jsonl")
        if r["arm"] == "transfer" and r["round"] == 0
    }
    result = []
    for i, p in enumerate(cases):
        prompt = encode(tokenizer, p["user"])
        assert (
            len(prompt) == refs[i]["input_tokens"] and runs[i]["ids"] == refs[i]["ids"]
        )
        result.append(
            {
                "case": i,
                "prompt_ids": prompt,
                "min_calls": minimum_calls(prompt, refs[i]["ids"]),
                "actual_calls": runs[i]["calls"],
            }
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path, nargs="?", default=HERE / "receipts")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    data = analyze(args.directory)
    dest = args.directory / "copy_bound.json"
    if args.write:
        dest.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    else:
        assert data == json.loads(dest.read_bytes())
    print([(r["case"], r["min_calls"], r["actual_calls"]) for r in data])
