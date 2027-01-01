"""Leakage tolerance of the certified private Distillfall lottery, CPU only."""
import argparse
from fractions import Fraction as F
from pathlib import Path

from omega_bounds import require
from omega_phase import encode
from tgr13_controller import CAP, FLOOR, inputs
from tgr13_ingest import LEDGER, canonical, digest
from tgr14 import verify_sources
from tgr19_bank import read_pin
from tgr22_lp import instance
from tgr23 import DIR as PREV, load, validate
from tgr24_info import information
from tgr24_response import Response

PARENT = "58cee0abb26fe8215dd34e6f31ac1f54c45b6c78"
PIN = "1d16e4d48c74d5df17e2af216a436bc2f8fc3717de4e3acee1aadd16a4bddb56"
DIR = PREV.parent / "TGR-OMEGA-24"


def setup():
    prev = read_pin(PREV, PIN)
    data = instance()
    rows,replay,groups,rec,refs = data
    lot = load("lottery")
    require(prev["ledger"] == LEDGER and prev["support"] == inputs()[1]["support_sha256"]
            and prev["replay"] == digest(canonical(replay)) and prev["floors"] == FLOOR
            and prev["per_wave"] == list(CAP) and prev["certificates"]["lottery"] ==
            digest(canonical(lot)), "source drift")
    mu,support,stats = validate(rows,replay,prev["prompt_limit"],lot)
    require(all(prev[k] == v for k,v in stats.items()), "budget or mean drift")
    m = Response(data,mu,support,lot["cycles"])
    # Template identity is a statistic of the realized plan.
    fixed = sorted(m.active - m.index.keys())
    signatures = {(bytes(d[i] for i in fixed),
                   tuple(bytes(sorted(d[i] for i in ids)) for ids in m.cycles))
                  for _,d in support}
    require(len(signatures) == len(support), "hidden template alias")
    return prev, m


def frontier(m, private, target, rotate):
    # A midpoint optimizer attaining both endpoint values proves linearity.
    end = m.envelope(F(1), rotate)[1]
    prior,signal = m.envelope(F(1,2), rotate)
    require(prior == private and signal == end < target, "nonlinear disclosure curve")
    gap = private-end
    crossing = (private-target)/gap
    points = [F(0), F(1,10), F(1,5), F(11,50), F(1,4), F(1,2), F(1), crossing]
    return dict(full=end, loss=gap, critical_fraction=crossing,
                values={str(q):private-q*gap for q in points})


def study():
    prev,m = setup()
    private = m.respond(m.mu)
    target = prev["deterministic"]
    require(private == F(prev["lower"]) == F(prev["upper"]) > target == 3663, "parent value")
    full = frontier(m, private, target, True)
    template = frontier(m, private, target, False)
    info = information(m,private,target)
    require(0 < info["critical_bits_lower"] < info["critical_bits_upper"] <
            info["binary"]["critical_bits"]["lower"], "inconsistent information bounds")
    return dict(schema="TGR24.v1", parent=PARENT, pin=PIN, ledger=LEDGER,
                support=prev["support"], replay=prev["replay"], lottery=prev["certificates"]["lottery"],
                per_wave=CAP, floors=FLOOR, prompt_upper=prev["prompt_upper"],
                prompt_limit=prev["prompt_limit"], minimum_skill_tokens=prev["minimum_skill_tokens"],
                roots=prev["roots"], classes=prev["classes"], templates=len(m.support),
                cycles=len(m.cycles), active=len(m.active), shared=len(m.shared),
                private=private, target=target, draw=full, template=template, information=info,
                neural_outcomes=None, updates=[])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--check",action="store_true")
    parser.add_argument("--resolve",type=Path)
    args = parser.parse_args()
    if args.resolve:
        verify_sources(args.resolve)
    raw = encode(study())
    if args.write:
        DIR.mkdir(exist_ok=True)
        (DIR/"receipt.json").write_text(raw,encoding="utf-8",newline="\n")
    require((DIR/"receipt.json").read_text(encoding="utf-8") == raw, "receipt drift")
    print("Verified",digest(raw.encode()))
