"""Certify bounds on the unrestricted information threshold for the Ω-23 draw."""
import argparse
from fractions import Fraction as F
import gzip
import json
from pathlib import Path

from omega_bounds import require
from omega_phase import encode
from tgr13_ingest import canonical, digest
from tgr14 import verify_sources
from tgr19_bank import read_pin
from tgr24 import DIR as PREV, setup
from tgr25_bound import lower
from tgr25_channel import upper
from tgr25_exact import structure

DIR = PREV.parent / "TGR-OMEGA-25"
PARENT = "20f8ca26049cdf9bbb6fc40e2a92a9de1a6ac245"
PIN = "36e28b0ccbcc46d69781f16dc54a9a3e9b727496bb90ba28dd04b21fabb71809"


def load(name):
    return json.loads(gzip.decompress((DIR/(name+".json.gz")).read_bytes()))


def study():
    prior = read_pin(PREV,PIN)
    prev,m = setup()
    for key in ("ledger","support","replay","per_wave","floors","prompt_limit","prompt_upper"):
        require(prior[key]==prev[key],"ledger drift")
    require(prior["lottery"]==prev["certificates"]["lottery"] and
            prior["target"]==3663 and F(prior["private"])==m.respond(m.mu),"game drift")
    proof,channel = load("proof"), load("channel")
    lo,bounds = lower(m,proof)
    attack = upper(m,channel)
    hi = attack["rate"]
    old = [F(prior["information"]["critical_bits_"+side]) for side in ("lower","upper")]
    require(old[0]<lo<=hi<old[1] and attack["margin_upper"]<=3663,"crossing bounds")
    return dict(schema="TGR25.v1",parent=PARENT,pin=PIN,ledger=prior["ledger"],
                support=prior["support"],replay=prior["replay"],lottery=prior["lottery"],
                per_wave=prior["per_wave"],floors=prior["floors"],prompt_limit=prior["prompt_limit"],
                minimum_skill_tokens=prior["minimum_skill_tokens"],prompt_upper=prior["prompt_upper"],
                target=3663,private=prior["private"],old=old,lower=lo,upper=hi,
                gap=hi-lo,closed_fraction=1-(hi-lo)/(old[1]-old[0]),exact=lo==hi,
                algebraic_system=structure(m),moment_bounds=bounds,attack=attack,
                responses=len(channel["responses"]),certificates=dict(
                    proof=digest(canonical(proof)),channel=digest(canonical(channel))),
                neural_outcomes=None,updates=[])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--check",action="store_true")
    parser.add_argument("--resolve",type=Path)
    args=parser.parse_args()
    if args.resolve:
        verify_sources(args.resolve)
    report=study()
    raw=encode(report)
    path=DIR/"receipt.json"
    if args.write:
        path.write_text(raw,encoding="utf-8",newline="\n")
    require(path.read_text(encoding="utf-8")==raw,"receipt drift")
    print("Verified",digest(raw.encode()),float(report["lower"]),float(report["upper"]))
