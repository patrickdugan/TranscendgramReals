"""Pinned FG-RCO-01, inference-free schedule checks. Requires local NumPy/PyTorch."""

import argparse
from collections import Counter
from fractions import Fraction as F
from hashlib import sha1, sha256
import importlib.util
from itertools import product
import json
from pathlib import Path

from omega_bounds import require

DIR = Path(__file__).resolve().parents[1] / "research/TGR-OMEGA-02"
PIN = "8a16f389b0d6d352cf48c838d715b449ed747d19"
BLOBS = {"gym": "ae312e2c2014e116d888e2bfdb029477f61cce38",
         "curriculum": "bae7f4fb2eda4a4a494158697b91ae82ef858652"}


def pinned(folder, name):
    path = folder / (name + ".py")
    data = path.read_bytes().replace(b"\r\n", b"\n")
    require(sha1(f"blob {len(data)}\0".encode() + data).hexdigest() == BLOBS[name], "pin mismatch")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def grammar(gym):
    # The pinned truth function reads only the period and the last two tokens
    # for periods 1 and 2. Enumerate the entire reduced domain, including ties.
    require((gym.VOCAB, gym.PREFIX, gym.GENERATE) == (11, 8, 12), "different gym")
    ledger = {}
    counts = Counter()
    for control in range(11):
        period = 1 + control % 2
        behavior = []
        for x, y in product(range(11), repeat=2):
            prefix = [control] + [0]*5 + [x, y]
            got = gym.truth(dict(prefix=prefix, period=period))[8:]
            expected = [y]*12 if control % 2 == 0 else [x, y]*6
            require(got == expected, "incorrect continuation")
            behavior.append(tuple(got))
        signature = tuple(behavior)
        counts[signature] += 1
        ledger[f"{control:04b}"] = f"period:{period}"
    require(len(counts) == 2, "period classes collapsed")
    masses = {k: str(F(v, 16)) for k, v in sorted(Counter(ledger.values()).items())}
    return ledger, masses


def save(path, data, write):
    text = json.dumps(data, sort_keys=True, indent=2) + "\n"
    if write:
        path.write_text(text, encoding="utf-8", newline="\n")
    require(path.read_text(encoding="utf-8") == text, "mismatch " + path.name)
    return sha256(text.encode()).hexdigest()


def run(folder, write):
    gym, selector = (pinned(folder, k) for k in ("gym", "curriculum"))
    ledger, masses = grammar(gym)
    # Freeze both grammar and mapping before any schedule is drawn.
    mapping = save(DIR/"fg_class_masses.json", masses, write)
    cert = save(DIR/"fg_grammar.json", dict(pin=PIN, blobs=BLOBS, codes=ledger,
                tested=11**3, output_length=12, pending=0, mass_sha256=mapping), write)
    results = {}
    for size in ("smoke", "default", "balanced_fixture"):
        cfg = dict(gym.DEFAULT)
        if size == "smoke":
            cfg.update(base_steps=4, adapter_steps=4, batch=4, base_n=16, adapter_n=8, eval_n=4)
        gym.validate(cfg)
        worlds = ([dict(root=str(i), split="adapter_train", period=1+i%2) for i in range(96)]
                  if size == "balanced_fixture" else gym.partitions(cfg)["adapter_train"])
        if size != "balanced_fixture":
            require(all(w["period"] == 1 + w["prefix"][0] % 2 for w in worlds), "label mismatch")
        cuts, panel = None, {}
        for label, weights in (("uniform", None), ("rco_primitive", None),
                               ("rco_weighted", masses),
                               ("equal_total_control", {"period:1": "11/32", "period:2": "11/32"})):
            mode = label if weights is None else "rco_weighted"
            schedule = selector.build_schedule(worlds, cfg, 137, mode=mode, weights=weights)
            selector.validate_schedule(schedule, worlds, cfg)
            rows = schedule["rows"]
            actual = [row["cut"] for row in rows]
            if cuts is None:
                cuts = actual
            require(cuts == actual and schedule["replay_tokens"] == 0 and
                    schedule["supervised_tokens"] == cfg["adapter_steps"]*cfg["batch"]*4 and
                    schedule["max_expected_cardinality_drift"] < 1e-8, "schedule mismatch")
            panel[label] = {k: schedule[k] for k in ("pool_hash", "weights", "supervised_tokens",
                            "replay_tokens", "class_exposures", "root_cut_coverage")}
            panel[label]["rows_hash"] = selector.digest(rows)
        results[size] = panel
    save(DIR/"fg_schedules.json", dict(grammar_sha256=cert, seed=137,
         scope="schedule only", panels=results), write)
    for name, panel in results.items():
        print(name, {k: v["root_cut_coverage"] for k, v in panel.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gym", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--write", action="store_true")
    modes.add_argument("--check", action="store_true")
    args = parser.parse_args()
    run(args.gym, args.write)
