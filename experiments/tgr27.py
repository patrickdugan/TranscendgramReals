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
from tgr26 import DIR as PREV, load as load26
from tgr27_bound import lower
from tgr27_budget import boundary
from omega_rate import LN2_HI, LN2_LO, SCALE
from tgr27_price import entering, revised, separate
from tgr26_gibbs import evaluate
from tgr25_exact import structure

DIR = PREV.parent / "TGR-OMEGA-27"
PARENT = "9ef246eec77663bcc10a9e002169cf6fdc7105c6"
PIN = "f9ef3821a6d7ddc641470a7974ce4d97bf41c364fe92b428cb04d6e4b4103ce7"


def load(name):
    return json.loads(gzip.decompress((DIR/(name+".json.gz")).read_bytes()))


def study():
    prior = read_pin(PREV,PIN)
    prev,m = setup()
    for key in ("ledger","support","replay","per_wave","floors","prompt_limit","prompt_upper"):
        require(prior[key]==prev[key],"ledger drift")
    require(prior["lottery"]==prev["certificates"]["lottery"] and
            prior["target"]==3663 and F(prior["private"])==m.respond(m.mu),"game drift")
    parent = load26("channel")
    require(digest(canonical(parent))==prior["certificates"]["channel"],"channel drift")
    proof = load("proof")
    lo,bounds = lower(m,proof)
    witness = separate(m,parent,[entering(m,parent)])
    ratio = witness["ratios"][0]
    require(1<ratio[0]<=ratio[1],"separation failure")
    channel = revised(m,parent)
    attack = evaluate(m,channel)
    hi = attack["upper"]
    old = [F(prior[key]) for key in ("lower","upper")]
    restricted = F(prior["candidate_orbits"]["lower"])
    require(old[0]<lo<=attack["lower"]<=hi<restricted<old[1],"bound ordering")
    require(structure(m)["rows"]==prior["rows"],"phase drift")
    budget = boundary(m,channel)
    gap = lo-F(7,20)
    guaranteed = gap*(LN2_HI if gap<0 else LN2_LO)/(SCALE*F(proof["s"]))
    budget["universal_excess_lower"] = F(guaranteed*10**15//1,10**15)
    return dict(at_035=budget,schema="TGR27.v1",parent=PARENT,pin=PIN,ledger=prior["ledger"],
                support=prior["support"],replay=prior["replay"],lottery=prior["lottery"],
                per_wave=prior["per_wave"],floors=prior["floors"],prompt_limit=prior["prompt_limit"],
                minimum_skill_tokens=prior["minimum_skill_tokens"],prompt_upper=prior["prompt_upper"],
                target=3663,private=prior["private"],old=old,lower=lo,upper=hi,
                gap=hi-lo,closed_fraction=1-(hi-lo)/(old[1]-old[0]),exact=lo==hi,
                rows=structure(m)["rows"],moment_bounds=bounds,tilt_s=proof["s"],
                old_family_lower=restricted,candidate_orbits=attack,
                improvement_floor=restricted-hi,probe=witness,item=3510,pattern_index=8,
                resolved_at_035=lo>F(7,20) or hi<=F(7,20),
                responses=len(channel["responses"]),certificates=dict(
                    proof=digest(canonical(proof)),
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
