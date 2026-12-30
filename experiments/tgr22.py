"""Recheck the pooled schedule and both upper bounds with integer arithmetic only."""
import argparse
import gzip
import json
from pathlib import Path
from fractions import Fraction

from omega_bounds import require
from omega_phase import encode
from tgr13_controller import CAP,FLOOR,inputs
from tgr13_ingest import LEDGER,digest,canonical
from tgr14 import schedule_summary,verify_sources
from tgr18_bounds import durations
from tgr19_bank import read_pin
from tgr20 import paired,references,exact,unrestricted
from tgr21 import DIR as PREV
from tgr21_bounds import joined,profile,certify
from tgr22_lp import instance,model,strengthen
from tgr22_cut import verify_tree,upper,SCALE
from tgr22_opt import verify as verify_opt,TARGET as OPT_TARGET,M_EX,L_EX,DM_EX,DL_EX

PARENT="8997082f20df96f89f83d9cd8a644a99151f01ca"
PIN="68c2ce7114d39b91b258a37571b8c707a49f20bb537f4f7fe5770c4d4b2fa0f1"
DIR=PREV.parent/"TGR-OMEGA-22"


def load(name):
    return json.loads(gzip.decompress((DIR/(name+".json.gz")).read_bytes()))


def validate(plan,rows,replay,games,limit):
    summary=schedule_summary(plan,rows)
    require([[i for i in wave if rows[i].replay] for wave in plan]==replay,"changed replay")
    require(summary["prompt"]<=limit,"prompt overrun")
    d=durations(plan,len(rows))
    groups,records=joined(games,True)
    results={}
    for f,(_,_,refs,prompts,_) in enumerate(games):
        for name,ref in refs.items():
            curve=profile(groups,records,d,ref)
            entry=certify(groups,records,d,refs,name,curve,0)
            entry.update(prompt_delta=summary["prompt"]-prompts[name],
                         unrestricted=unrestricted(groups,d,ref))
            results[str(f)+name]=entry
    return d,summary,results


def study(crosscheck=False):
    previous=read_pin(PREV,PIN)
    rows,replay,games=references()
    data=instance()
    groups,records=data[2:4]
    limit=min(cost for _,_,_,prompts,_ in games for cost in prompts.values())
    require(previous["prompt_limit"]==limit and previous["ledger"]==LEDGER
            and previous["support"]==inputs()[1]["support_sha256"],"pin mismatch")
    plan=load("schedule")["waves"]
    d,summary,cases=validate(plan,rows,replay,games,limit)
    lower=min(x["value"] for x in cases.values())
    print("Certified feasible",lower,flush=True)
    if crosscheck:
        for f,(_,_,refs,_,_) in enumerate(games):
            alt=exact(groups,records,refs,d)
            require(all(alt[r]["value"]==cases[str(f)+r]["value"] for r in refs),"DP disagreement")
    m=model(data,"lottery")
    cap=Fraction(upper(m.constraints,m.bounds,load("lottery"),SCALE),SCALE)
    m=model(data)
    nb=len(m.constraints)
    strengthen(m,data)
    proof=load("proof")
    integral=Fraction(verify_tree(m,proof),SCALE)
    opt_cert=load("proof_3663")
    require(verify_opt(opt_cert,m,nb),"exact optimality check failed")
    upper_exact=OPT_TARGET
    require(lower==upper_exact and upper_exact<=int(integral)<=cap,"bounds inconsistent")
    labels=inputs()[0]
    for f,(_,_,refs,_,_) in enumerate(games):
        for r,ref in refs.items():
            case=cases[str(f)+r]
            case["paired"]=paired(groups,labels,d,ref)
            require(case["paired"]["known"]>=case["value"],"replay below bound")
    def leaves(tree):
        return 1 if len(tree)==1 else leaves(tree[2])+leaves(tree[3])
    return dict(schema="TGR22.v2",parent=PARENT,pin=PIN,ledger=LEDGER,
                support=previous["support"],roots=len(groups),classes=len(records),
                summary=summary,per_wave=CAP,floors=FLOOR,prompt_limit=limit,
                replay=digest(canonical(replay)),cases=cases,lower=lower,
                tree_bound=integral,upper=upper_exact,opt_certified=True,
                lottery_bound=cap,
                leaves=leaves(proof["tree"]),cuts=len(proof["cuts"]),
                opt_summary=dict(
                    multipliers=dict(mu=list(M_EX),mu_den=DM_EX,lam=list(L_EX),lam_den=DL_EX),
                    shared_skill_proofs=len(opt_cert["skill_proofs"]),
                    lag_boxes=len(opt_cert["lag_boxes"]),
                    knap_boxes=len(opt_cert["knap_boxes"]),
                    knap_intervals=sum(len(sc["segs"]) for b in opt_cert["knap_boxes"].values() for sc in b["intervals"].values()),
                ),
                certificates={s:digest(canonical(load(s))) for s in ("schedule","proof","proof_3663","lottery")},
                neural_outcomes=None,updates=[])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--check",action="store_true")
    parser.add_argument("--crosscheck",action="store_true")
    parser.add_argument("--resolve",type=Path)
    args=parser.parse_args()
    raw=encode(study(args.crosscheck))
    if args.resolve:
        verify_sources(args.resolve)
    path=DIR/"receipt.json"
    if args.write:
        path.write_text(raw,encoding="utf-8",newline="\n")
    require(path.read_text(encoding="utf-8")==raw,"receipt drift")
    print("Verified",digest(raw.encode()))
