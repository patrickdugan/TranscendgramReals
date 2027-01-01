"""Resolve the unrestricted 0.35-bit test for the pinned Distillfall draw."""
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
from tgr27 import DIR as PREV, load
from tgr27_budget import boundary
from tgr27_price import revised
from tgr28_bound import lower

DIR = PREV.parent / "TGR-OMEGA-28"
PARENT = "7b3334f23290144fd1e351cba9d9c934aa83273a"
PIN = "b478e48c395b780c8c6ef76c101410300998e015a1bf480b7dd4c0a6347a85c9"
RATE = F(7, 20)


def integers_only(value):
    if type(value) is list:
        return all(map(integers_only, value))
    return type(value) is int


def study():
    prior = read_pin(PREV, PIN)
    prev, m = setup()
    keys = ("ledger", "support", "replay", "per_wave", "floors", "prompt_limit",
            "minimum_skill_tokens", "prompt_upper")
    require(all(prior[k] == prev[k] for k in keys), "ledger drift")
    require(prior["lottery"] == prev["certificates"]["lottery"] and
            prior["target"] == prev["deterministic"] == 3663 and
            F(prior["private"]) == m.respond(m.mu), "game drift")
    parent = load("proof")
    require(digest(canonical(parent)) == prior["certificates"]["proof"], "price drift")
    proof = json.loads(gzip.decompress((DIR/"proof.json.gz").read_bytes()))
    require(all(map(integers_only, proof.values())), "noninteger certificate")
    lo, bounds, counts = lower(m, parent, proof)
    channel = revised(m, load26("channel"))
    require(digest(canonical(channel)) == prior["certificates"]["channel"], "channel drift")
    hi = evaluate(m, channel)["upper"]
    budget = boundary(m, channel)
    old = [F(prior[k]) for k in ("lower", "upper")]
    require(old[0] < RATE < lo <= hi == old[1], "crossing drift")
    require(budget["rate_upper"] <= RATE and
            budget["excess_upper"] == F(prior["at_035"]["excess_upper"]), "budget drift")
    gain = (lo-RATE)*LN2_LO/(SCALE*F(parent["s"]))
    floor = F(gain*10**15//1, 10**15)
    require(0 < floor <= budget["excess_upper"], "unresolved sign")
    return dict(schema="TGR28.v1", parent=PARENT, pin=PIN, **{k: prev[k] for k in keys},
                lottery=prior["lottery"], supervised_tokens=4*sum(prev["per_wave"]),
                templates=len(m.support), cycles=len(m.cycles), target=3663,
                private=prior["private"], old=old, lower=lo, upper=hi, exact=lo == hi,
                gap=hi-lo, closed_fraction=(lo-old[0])/(old[1]-old[0]),
                tilt_s=parent["s"], moment_bounds=bounds, peak=max(map(max, bounds.values())),
                cells=sum(map(len, bounds.values())), feasible_counts=counts,
                equivalent_reference={"2": 0}, resolved_at_035=True,
                at_035=dict(budget=RATE, universal_excess_lower=floor,
                            attack_excess_upper=budget["excess_upper"],
                            attack_rate_upper=budget["rate_upper"]),
                certificates=dict(proof=digest(canonical(proof)), inherited=prior["certificates"]),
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
