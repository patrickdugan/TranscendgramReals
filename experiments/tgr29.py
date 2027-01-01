"""Bracket the unrestricted Distillfall crossing and audit the template dual."""
import argparse
from fractions import Fraction as F
import gzip
import json
from pathlib import Path

from omega_bounds import require
from omega_phase import encode
from omega_rate import LN2_LO, SCALE
from tgr13_ingest import canonical, digest
from tgr14 import verify_sources
from tgr19_bank import read_pin
from tgr24 import setup
from tgr26 import load as load26
from tgr26_gibbs import evaluate
from tgr27_price import revised, separate
from tgr28 import DIR as PREV, integers_only
from tgr29_bound import lower
from tgr29_ceiling import ceiling

DIR = PREV.parent / "TGR-OMEGA-29"
PARENT = "92fa04fe7d8a28f8e4243aceeb16af55a0d55641"
PIN = "0ab27f4f6fbf873c8242ee861d1e26626eda5fcbcf78fbaf8f5710c7caf88b13"
RATE = F(7, 20)


def load(name):
    return json.loads(gzip.decompress((DIR/(name+".json.gz")).read_bytes()))


def study():
    prior = read_pin(PREV, PIN)
    prev, m = setup()
    keys = ("ledger", "support", "replay", "per_wave", "floors", "prompt_limit",
            "minimum_skill_tokens", "prompt_upper")
    require(all(prior[k] == prev[k] for k in keys), "ledger drift")
    require(prior["lottery"] == prev["certificates"]["lottery"] and
            prior["target"] == prev["deterministic"] == 3663 and
            F(prior["private"]) == m.respond(m.mu), "game drift")
    proof = load("proof")
    witness = load("witness")
    require(integers_only(proof["weights"]) and
            all(integers_only(v) for k in ("cycles", "boxes") for v in proof[k].values()),
            "noninteger certificate")
    lo, bounds, counts = lower(m, proof)
    require(counts == prior["feasible_counts"], "shared-root drift")
    old_channel = revised(m, load26("channel"))
    require(digest(canonical(old_channel)) == prior["certificates"]["inherited"]["channel"],
            "parent channel drift")
    probe = separate(m, old_channel, [witness["probe"]])
    require(probe["ratios"][0][0] > 1, "probe did not enter")
    attack = evaluate(m, witness["attack"])
    hi = attack["upper"]
    old = [F(prior[k]) for k in ("lower", "upper")]
    cap = ceiling(m, witness["relaxed"])
    require(old[0] < lo <= cap["upper"] < attack["lower"] <= hi < old[1],
            "certificate ordering")
    rate = F(proof["s"])
    gain = (lo-RATE)*LN2_LO/(SCALE*rate)
    return dict(schema="TGR29.v1", parent=PARENT, pin=PIN, **{k: prev[k] for k in keys},
                lottery=prior["lottery"], supervised_tokens=4*sum(prev["per_wave"]),
                templates=len(m.support), cycles=len(m.cycles), target=3663,
                private=prior["private"], old=old, lower=lo, upper=hi, exact=lo == hi,
                gap=hi-lo, closed_fraction=1-(hi-lo)/(old[1]-old[0]),
                tilt_s=proof["s"], moment_bounds=bounds, feasible_counts=counts,
                cells=sum(map(len, bounds.values())),
                leaves=sum(len(vals) for group in bounds.values() for vals in group),
                at_035=dict(budget=RATE, universal_excess_lower=F(gain*10**15//1, 10**15)),
                attack=attack, attack_tilt=witness["attack"]["tilt"],
                template_ceiling=cap, probe=probe,
                certificates=dict(proof=digest(canonical(proof)), witness=digest(canonical(witness))),
                neural_outcomes=None, updates=[])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    parser.add_argument("--resolve", type=Path)
    args = parser.parse_args()
    if args.resolve:
        verify_sources(args.resolve)
    report = study()
    raw = encode(report)
    path = DIR/"receipt.json"
    if args.write:
        path.write_text(raw, encoding="utf-8", newline="\n")
    require(path.read_text(encoding="utf-8") == raw, "receipt drift")
    print("Verified", digest(raw.encode()), float(report["lower"]), float(report["upper"]))
