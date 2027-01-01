"""Freeze one neutral schedule before accessing any fold or calibration data."""
import argparse
from collections import Counter
import gzip
from pathlib import Path

from omega_bounds import require
from omega_phase import encode
from tgr13_controller import CAP, FLOOR, inputs
from tgr13_ingest import LEDGER, canonical, digest
from tgr14 import schedule_summary, verify_sources
from tgr18_bounds import durations
from tgr19_bank import read_pin
from tgr19_game import REFS
from tgr20 import DIR as PREV, references, paired
from tgr20_bounds import exact, unrestricted
from tgr21_bounds import joined, profile, breakpoint, certify, ceiling
from tgr21_plan import build

PARENT = "141f5c3bf5bc109bb6753efff2ced8c7372a2136"
PIN = "e678125e7426cb92cba6507a1019cbb300fda844f15abe351f3711511f7117ba"
DIR = PREV.parent/"TGR-OMEGA-21"
PLAN = "schedule.json.gz"


def freeze():
    labels,src = inputs()
    rows = tuple(r._replace(credit=None) for r in labels)
    plan,design = build(rows)
    summary = schedule_summary(plan,rows)
    data = canonical(dict(schema="TGR21.schedule.v1",support=src["support_sha256"],waves=plan))
    # Boost >= 4 strictly separates the chosen skill from all others.
    controls = {a:build(rows,a)[0] for a in (0,1,3,4)}
    require(controls[3]==controls[4]==plan,"boost saturation changed")
    print("Locked",summary["ordered_sha256"],flush=True)
    return rows,plan,design,summary,data,{a:controls[a] for a in (0,1)}


def scenarios(games):
    groups,records = joined(games,False)
    yield "separate",groups,records
    yield "pooled",*joined(games,True)
    for f in (0,1):
        loosened = {k:([v[0],0,0,0,v[0]] if k[0]==f else v) for k,v in records.items()}
        yield "free"+str(f),groups,loosened


def compare(rows,d,games,crosscheck):
    floors = {k:v for k,v in FLOOR.items() if not k.startswith("replay_")}
    reports = {}
    for mode,groups,records in scenarios(games):
        table = {}
        for f,(_,_,refs,_,_) in enumerate(games):
            other = exact(groups,records,refs,d) if crosscheck and mode in ("pooled","separate") else None
            for r,ref in refs.items():
                curve = profile(groups,records,d,ref)
                start = breakpoint(curve)
                require(start and curve[0]>0,"no positive margin or boundary")
                certs = {k:certify(groups,records,d,refs,r,curve,k)
                         for k in (0,start-1,start,len(curve[2]))}
                require(certs[start-1]["value"]>0>=certs[start]["value"] and
                        certs[len(curve[2])]["value"]==unrestricted(groups,d,ref),"bad boundary")
                if other is not None:
                    require(other[r]["value"]==curve[0],"count DP mismatch")
                line = dict(value=curve[0],loss_counts=dict(Counter(v for v,i in curve[2])),
                            first_nonpositive=start,witnesses=certs)
                if mode in ("pooled","separate"):
                    line["capacity"] = ceiling(rows,groups,records,refs,r,floors,CAP[0])
                    require(curve[0]<=line["capacity"]["upper"],"invalid capacity ceiling")
                table[str(f)+r] = line
        report = dict(floor=min(x["value"] for x in table.values()),
                      first_nonpositive=min(x["first_nonpositive"] for x in table.values()),cases=table)
        if mode in ("pooled","separate"):
            report["upper"] = min(x["capacity"]["upper"] for x in table.values())
        reports[mode] = report
    return reports


def study(crosscheck=False):
    rows,plan,design,summary,data,controls = freeze()
    parent = read_pin(PREV,PIN)
    masked,replay,games = references()
    require(rows==masked and design["replay"]==parent["replay"] and
            parent["ledger"]==LEDGER and parent["support"]==inputs()[1]["support_sha256"],
            "ledger or replay drift")
    limit = min(p for _,_,_,prices,_ in games for p in prices.values())
    for waves in [plan,*controls.values()]:
        require([[i for i in w if rows[i].replay] for w in waves]==replay and
                schedule_summary(waves,rows)["prompt"]<=limit,"unmatched budgets")
    d = durations(plan,len(rows))
    reports = compare(rows,d,games,crosscheck)
    ablations = {}
    groups,records = joined(games,True)
    for a,waves in controls.items():
        v = durations(waves,len(rows))
        values = {str(f)+r:profile(groups,records,v,ref)[0]
                  for f,(_,_,refs,_,_) in enumerate(games) for r,ref in refs.items()}
        info = schedule_summary(waves,rows)
        ablations[a] = dict(values=values,prompt=info["prompt"],order=info["ordered_sha256"])
    labels,src = inputs()
    observed = {}
    for f,(_,_,refs,prices,_) in enumerate(games):
        for r,ref in refs.items():
            case = paired(groups,labels,d,ref)
            key = str(f)+r
            require(case["known"]>=reports["separate"]["cases"][key]["value"],"invalid replay")
            observed[key] = dict(**case,prompt=prices[r],prompt_delta=summary["prompt"]-prices[r],
                                 unrestricted=unrestricted(groups,d,ref))
    report = dict(schema="TGR21.v1",parent=PARENT,pin=PIN,ledger=LEDGER,mask=parent["mask"],
                  support=src["support_sha256"],items=len(rows),roots=len(groups),classes=len(records),
                  schedule=digest(data),summary=summary,per_wave=CAP,floors=FLOOR,prompt_limit=limit,
                  design=design,models=reports,controls=ablations,observed=observed,
                  neural_outcomes=None,updates=[])
    return encode(report),data


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--check",action="store_true")
    parser.add_argument("--resolve",type=Path)
    parser.add_argument("--crosscheck",action="store_true")
    args = parser.parse_args()
    raw,data = study(args.crosscheck)
    if args.resolve:
        verify_sources(args.resolve)
    if args.write:
        DIR.mkdir(exist_ok=True)
        (DIR/"receipt.json").write_text(raw,encoding="utf-8",newline="\n")
        (DIR/PLAN).write_bytes(gzip.compress(data,mtime=0))
    require(raw==(DIR/"receipt.json").read_text(encoding="utf-8")
            and data==gzip.decompress((DIR/PLAN).read_bytes()),"receipt or plan drift")
    print("Verified",digest(raw.encode()),digest(data))
