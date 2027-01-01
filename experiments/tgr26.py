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
from tgr24 import setup
from tgr25 import DIR as PREV, load as load25
from tgr26_bound import lower
from tgr26_gibbs import evaluate
from tgr25_exact import structure

DIR = PREV.parent / "TGR-OMEGA-26"
PARENT = "e8b3dea7c41cb0a8344740ec12a57b3ebee00745"
PIN = "67b54befc8853f45426be1282cc3d78df659a4fffbd8624d4be153e309ba9b74"


def load(name):
    return json.loads(gzip.decompress((DIR/(name+".json.gz")).read_bytes()))


def original(prior):
    c = load25("channel")
    require(digest(canonical(c))==prior["certificates"]["channel"], "original responses")
    weights = [15500190769329,23542755068288,16597453066817,14243391587263,
               3522719843356,1356797612885,20194576687823,911568937862,4130546426377]
    for action,x in zip(c["responses"],weights,strict=True):
        action[0] = x
    c["tilt"] = "1.04104934976436"
    return c


def study():
    prior = read_pin(PREV,PIN)
    prev,m = setup()
    for key in ("ledger","support","replay","per_wave","floors","prompt_limit","prompt_upper"):
        require(prior[key]==prev[key],"ledger drift")
    require(prior["lottery"]==prev["certificates"]["lottery"] and
            prior["target"]==3663 and F(prior["private"])==m.respond(m.mu),"game drift")
    proof,channel = load("proof"), load("channel")
    lo,bounds = lower(m,proof)
    nine = original(prior)
    restricted = evaluate(m,nine)
    attack = evaluate(m,channel)
    hi = attack["upper"]
    old = [F(prior[key]) for key in ("lower","upper")]
    require(old[0]<lo<=hi<restricted["lower"]<=restricted["upper"]<old[1],"bound ordering")
    require(structure(m)==prior["algebraic_system"],"phase drift")
    return dict(schema="TGR26.v1",parent=PARENT,pin=PIN,ledger=prior["ledger"],
                support=prior["support"],replay=prior["replay"],lottery=prior["lottery"],
                per_wave=prior["per_wave"],floors=prior["floors"],prompt_limit=prior["prompt_limit"],
                minimum_skill_tokens=prior["minimum_skill_tokens"],prompt_upper=prior["prompt_upper"],
                target=3663,private=prior["private"],old=old,lower=lo,upper=hi,
                gap=hi-lo,closed_fraction=1-(hi-lo)/(old[1]-old[0]),exact=lo==hi,
                rows=structure(m)["rows"],moment_bounds=bounds,tilt_s=proof["s"],
                original_orbits=restricted,candidate_orbits=attack,
                responses=len(channel["responses"]),certificates=dict(
                    nine=digest(canonical(nine)),proof=digest(canonical(proof)),
                    channel=digest(canonical(channel))),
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
