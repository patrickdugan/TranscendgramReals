"""Explain every matched proposal from its committed prefix, without loading weights."""

import argparse
import json
import os
from pathlib import Path

from propose import EOS, Transfer, longest, lookup, suffix
from summarize import HERE, read

# This rubric is for post-hoc task quality only. No generation code imports it.
# Each tuple is a format and a separator. The private-value array is special.
FORMATS = [
    ("{1}/{0}", "\n"),
    ("{1}:{2}", "\n"),
    ("{2} ({0})", "\n"),
    ("{0}={1}", "; "),
    ("{2} {0}", "\n"),
    ("{0}\t{2}", "\n"),
    ("{2},{1}", "\n"),
    ("{4}: {3}", "\n"),
    ("{1}", ","),
    ("{1} ({0})", "\n"),
    ("{2},{1}", "\n"),
    ("{2}: {3}", "\n"),
]


def rubric(i, p, text):
    lines = p["user"].split("\n\n")[1].splitlines()[1:]
    pattern, sep = FORMATS[i]
    expected = sep.join(pattern.format(*line.split(p["sep"])) for line in lines)
    if i == 8:
        expected = "[" + expected + "]"
    return {
        "case": i,
        "name": p["name"],
        "generated": text,
        "canonical": expected,
        "exact_prefix": bool(text) and expected.startswith(text),
    }


def simulate(tok, user, prompt, ids, limit, arm):
    """Use the stock IDs as a verifier only AFTER drafting from prior commits."""
    plan = Transfer(user) if arm == "transfer" else None
    f = {"lookup": lookup, "suffix": suffix, "transfer": suffix, "longest": longest}
    answer = ids[:1]
    counts = {
        "calls": 1,
        "accepted": 0,
        "proposed": 0,
        "transfer_calls": 0,
        "transfer_accepted": 0,
        "transfer_proposed": 0,
    }
    transfers = []
    while len(answer) < limit and answer[-1] not in EOS:
        k = len(answer)
        history = prompt + answer
        cap = min(7, limit - k - 1)
        draft = plan.predict(answer, tok, cap) if plan and cap else []
        via = bool(draft)
        if not via and arm != "serial" and cap:
            draft = f[arm](history, cap)
        assert len(draft) <= cap
        accepted = []
        for t in draft:
            if t != ids[k + len(accepted)]:
                break
            accepted.append(t)
            if t in EOS:
                break
        counts["calls"] += 1
        counts["proposed"] += len(draft)
        counts["accepted"] += len(accepted)
        if via:
            counts["transfer_calls"] += 1
            counts["transfer_proposed"] += len(draft)
            counts["transfer_accepted"] += len(accepted)
            # No required n-gram anchor. Even an oracle may start anywhere
            # inside the existing history, but may only copy one contiguous span.
            copied = 0
            for width in range(1, len(accepted) + 1):
                if not any(
                    history[j : j + width] == accepted[:width]
                    for j in range(len(history) - width + 1)
                ):
                    break
                copied = width
            transfers.append(
                {
                    "offset": k,
                    "draft": draft,
                    "accepted": len(accepted),
                    "literal_max": copied,
                    "accepted_text": tok.decode(
                        accepted, clean_up_tokenization_spaces=False
                    ),
                }
            )
        answer = ids[: k + len(accepted) + int(not accepted or accepted[-1] not in EOS)]
    assert answer == ids
    return counts, transfers


def replay(root):
    from transformers import AutoTokenizer

    from decoder import encode

    tok = AutoTokenizer.from_pretrained(
        Path(os.environ["W"]) / "qwen", local_files_only=True, trust_remote_code=False
    )
    cases = json.loads((HERE / "cases.json").read_text())
    stock = {r["case"]: r for r in read(root / "stock.jsonl") if r["arm"] == "stock"}
    matched = read(root / "paired.jsonl")
    rows = []
    scores = []
    verified = 0
    for i, p in enumerate(cases):
        prompt = encode(tok, p["user"])
        ids = stock[i]["ids"]
        assert len(prompt) == stock[i]["input_tokens"]
        if i < 12:
            scores.append(
                rubric(
                    i,
                    p,
                    tok.decode(
                        ids,
                        skip_special_tokens=True,
                        clean_up_tokenization_spaces=False,
                    ),
                )
            )
        for arm in ["lookup", "longest", "suffix", "serial", "transfer"]:
            counts, trace = simulate(tok, p["user"], prompt, ids, p["limit"], arm)
            receipts = [r for r in matched if i == r["case"] and arm == r["arm"]]
            assert len(receipts) == 2
            for r in receipts:
                assert all(r[key] == v for key, v in counts.items()), (
                    i,
                    arm,
                    counts,
                    r,
                )
                verified += 1
            if arm == "transfer":
                rows.append(dict(case=i, name=p["name"], **counts, trace=trace))
    blocks = [b for r in rows[:12] for b in r["trace"] if b["accepted"] >= 2]
    unseen = [b for b in blocks if b["accepted"] > b["literal_max"]]
    return {
        "matched_runs_reconstructed": verified,
        "canonical_prefixes": sum(s["exact_prefix"] for s in scores),
        "primary_multitoken_blocks": len(blocks),
        "absent_as_one_span": len(unseen),
        "accepted_beyond_one_span": sum(
            b["accepted"] - b["literal_max"] for b in unseen
        ),
        "scores": scores,
        "rows": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path, nargs="?", default=HERE / "receipts")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = replay(args.directory)
    dest = args.directory / "replay.json"
    if args.write:
        dest.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    else:
        assert json.loads(dest.read_bytes()) == result
    print({k: v for k, v in result.items() if isinstance(v, int)})
