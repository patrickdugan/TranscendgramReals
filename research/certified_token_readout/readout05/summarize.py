"""Independent receipt reconciliation, no model weights required."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CASES = HERE / "cases.json"
ARMS = ("transfer", "suffix", "lookup", "longest", "serial")
EOS = {151643, 151645}
N = 10000


def read(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def sequence(names, n, rounds, seed):
    rng = np.random.default_rng(seed)
    orders = [rng.permutation(names).tolist() for i in range(n)]
    return [
        (r, i, arm)
        for r in range(rounds)
        for i in rng.permutation(n).tolist()
        for arm in (orders[i] if r == 0 else orders[i][::-1])
    ]


def trial(t, control, draws):
    # Rows name prompts, columns name competing controls.
    values = control.sum(0)
    by_draw = control[draws].sum(1).min(1)
    return {
        "saving_pct": float(100 * (1 - t.sum() / values.min())),
        "ci95_pct": np.quantile(
            100 * (1 - t[draws].sum(1) / by_draw), [0.025, 0.975]
        ).tolist(),
        "wins": int((t < control.min(1)).sum()),
    }


def panel(raw, names, case_ids, seed, rounds):
    # Controls are compared on whole elapsed time. Keep every round per prompt.
    result = {}
    times = {}
    for a in names:
        rows = [r for r in raw if r["case"] in case_ids and r["arm"] == a]
        assert len(rows) == rounds * len(case_ids)
        times[a] = np.array(
            [
                [
                    next(
                        r["wall_ns"]
                        for r in rows
                        if r["case"] == i and r.get("round", 0) == k
                    )
                    for k in range(rounds)
                ]
                for i in case_ids
            ]
        )
        tokens = sum(len(r["ids"]) for r in rows)
        total = sum(r["wall_ns"] for r in rows)
        result[a] = {
            "ms_per_output": total / tokens / 1e6,
            "output_per_second": tokens * 1e9 / total,
            "ms_per_prompt_p50_p95": np.quantile(times[a] / 1e6, [0.5, 0.95]).tolist(),
            "round_ms_per_output": (times[a].sum(0) * rounds / 1e6 / tokens).tolist(),
            "total_seconds": total / 1e9,
            "tokens_per_pass": tokens // rounds,
        }
        if "proposed" in rows[0]:
            for field in (
                "calls",
                "accepted",
                "proposed",
                "transfer_accepted",
                "transfer_proposed",
                "transfer_calls",
            ):
                result[a][field] = sum(r[field] for r in rows) / rounds
            result[a]["first_logits_ms"] = (
                sum(r["first_logits_ns"] for r in rows) / len(rows) / 1e6
            )
            result[a]["plan_ms_per_request"] = (
                sum(r["plan_ns"] for r in rows) / len(rows) / 1e6
            )
    out = {"arms": result}
    if "transfer" not in names:
        return out
    t = times["transfer"]
    others = [n for n in names if n != "transfer"]
    competitors = np.column_stack([times[n].sum(1) for n in others])
    draws = np.random.default_rng(seed).integers(0, len(t), size=(N, len(t)))
    effects = {}
    for i, a in enumerate(others):
        data = trial(t.sum(1), competitors[:, i : i + 1], draws)
        data["round_saving_pct"] = (100 * (1 - t.sum(0) / times[a].sum(0))).tolist()
        effects[a] = data
    out["vs"] = effects
    out["fastest"] = others[int(np.argmin(competitors.sum(0)))]
    out["vs_fastest"] = trial(t.sum(1), competitors, draws)
    out["vs_per_prompt_min"] = trial(t.sum(1), competitors.min(1, keepdims=True), draws)
    out["per_prompt"] = [
        {
            "case": i,
            "time_s": {a: float(times[a][k].mean() / 1e9) for a in names},
            "vs_best_pct": float(100 * (1 - t[k].sum() / competitors[k].min())),
        }
        for k, i in enumerate(case_ids)
    ]
    return out


def verify(root, include_arctic=True):
    if not __debug__:
        raise RuntimeError("enable assertions")
    cases = json.loads(CASES.read_text())
    assert len(cases) == 20 and len({p["name"] for p in cases}) == 20
    assert [p["group"] for p in cases] == ["transfer"] * 12 + ["other"] * 8
    stock = read(root / "stock.jsonl")
    paired = read(root / "paired.jsonl")

    def check_run(rows, tag, names, rounds, seed):
        env = json.loads((root / (tag + ".env.json")).read_text())
        assert env["cases_sha256"] == hashlib.sha256(CASES.read_bytes()).hexdigest()
        assert [(r["round"], r["case"], r["arm"]) for r in rows] == sequence(
            names, len(cases), rounds, seed
        )

    check_run(stock, "stock", ("stock", "hf_lookup"), 1, 50191)
    check_run(paired, "paired", ARMS, 2, 50192)
    ref = {r["case"]: r for r in stock if r["arm"] == "stock"}
    diffs = []
    for r in stock + paired:
        i = r["case"]
        assert r["wall_ns"] > 0 and r["input_tokens"] == ref[i]["input_tokens"]
        ids = r["ids"]
        assert len(ids) and all(0 <= j < 151936 for j in ids)
        if r["arm"] == "hf_lookup":
            baseline = ref[i]["ids"]
            mismatch = sum(u != v for u, v in zip(ids, baseline))
            if ids != baseline:
                diffs.append(
                    {
                        "case": i,
                        "prefix_mismatches": mismatch,
                        "length_delta": len(ids) - len(baseline),
                    }
                )
        else:
            assert len(ids) <= cases[i]["limit"] and (
                len(ids) == cases[i]["limit"] or ids[-1] in EOS
            )
            assert not EOS.intersection(ids[:-1])

    def check_matched(rows):
        errors = []
        for r in rows:
            a = r["arm"]
            i = r["case"]
            if (
                r["ids"] != ref[i]["ids"]
                or r["bf16_logits_sha256"] != ref[i]["bf16_logits_sha256"]
            ):
                errors.append([r.get("round", 0), i, a])
            assert len(ref[i]["bf16_logits_sha256"]) == 64
            assert r["calls"] + r["accepted"] == len(r["ids"])
            assert (
                0
                <= r["transfer_accepted"]
                <= r["accepted"]
                <= r["proposed"]
                <= 7 * (r["calls"] - 1)
            )
            assert r["transfer_accepted"] <= r["transfer_proposed"] <= r["proposed"]
            assert 0 < r["first_logits_ns"] <= r["wall_ns"]
            assert 0 <= r["plan_ns"] < r["wall_ns"]
            if a == "serial":
                assert r["proposed"] == 0
        return errors

    out = {
        "hf_differences": diffs,
        "parity_errors": check_matched(paired),
        "unique_outputs": sum(len(r["ids"]) for r in ref.values()),
    }
    for label, idx in [
        ("primary", range(12)),
        ("other", range(12, 20)),
        ("all", range(20)),
    ]:
        out[label] = panel(paired, ARMS, idx, 50193, 2)
        out[label]["external"] = panel(stock, ("stock", "hf_lookup"), idx, 50193, 1)[
            "arms"
        ]
    if include_arctic:
        extra = read(root / "arctic.jsonl")
        rng = np.random.default_rng(50194)
        orientation = rng.integers(2, size=12)
        assert [(r["case"], r["arm"]) for r in extra] == [
            (i, a)
            for i in rng.permutation(12).tolist()
            for a in (
                ("arctic", "transfer") if orientation[i] else ("transfer", "arctic")
            )
        ]
        out["arctic_errors"] = check_matched(extra)
        out["supplement"] = panel(extra, ("transfer", "arctic"), range(12), 50195, 1)
    out["primary_pass"] = (
        not out["parity_errors"] and out["primary"]["vs_fastest"]["ci95_pct"][0] > 0
    )
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path, nargs="?", default=HERE / "receipts")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--main-only", action="store_true")
    args = parser.parse_args()
    out = verify(args.directory, not args.main_only)
    result = args.directory / "results.json"
    if args.write:
        result.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    else:
        assert json.loads(result.read_text()) == out
    for tag in ("primary", "other", "all", "supplement"):
        if tag in out:
            print(tag, out[tag]["fastest"], out[tag]["vs_fastest"])
    print(
        "stock IDs",
        out["unique_outputs"],
        "parity failures",
        out["parity_errors"],
        "primary pass",
        out["primary_pass"],
    )


if __name__ == "__main__":
    main()
