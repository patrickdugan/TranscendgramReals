"""Direct Distillfall schedule minimax certificates. CPU and standard library only."""
import argparse
import gzip
from pathlib import Path

from omega_bounds import require
from omega_phase import encode
from tgr13_controller import CAP, FLOOR, inputs
from tgr13_ingest import LEDGER, canonical, digest
from tgr14 import schedule_summary, verify_sources
from tgr17_calibration import MASK
from tgr18_bounds import durations
from tgr19_bank import DIR as PREV, FILE, prepare, read_pin
from tgr19_game import REFS, column
from tgr20_bounds import exact, ideal, unrestricted
from tgr20_schedule import assign

PARENT = "4b54ec7ea8c4d35ed37a88b3951168c251c44d69"
PIN = "ac6c98d49f61f69b5b4046b3066600e3c2b2b4b9fb785c6765410cdde46db463"
DIR = PREV.parent/"TGR-OMEGA-20"
PLANS = "schedules.json.gz"


def references():
    parent = read_pin(PREV,PIN)
    rows,_,folds = prepare()
    raw = gzip.decompress((PREV/FILE).read_bytes())
    require(digest(raw)==parent["membership_sha256"] and parent["ledger"]==LEDGER
            and parent["mask"]==MASK, "bank drift")
    order = sorted(range(len(rows)),key=lambda i:digest(("TGR13/order/"+rows[i].uid).encode()))
    replay = None
    games = []
    for f,(prev,_,records,groups) in enumerate(folds):
        refs, prompts = {}, {}
        for name in REFS:
            j = 81*f+sorted(prev["candidates"]).index(name)
            part = raw[j*len(rows):(j+1)*len(rows)]
            waves = [[i for i in order if part[i]&bit] for bit in (1,2,4,8)]
            summary = schedule_summary(waves,rows)
            require(summary["ordered_sha256"]==prev["candidates"][name]["order"], "reference drift")
            anchor = [[i for i in wave if rows[i].replay] for wave in waves]
            require(replay is None or replay==anchor, "replay differs")
            replay = anchor
            refs[name] = durations(waves,len(rows))
            prompts[name] = summary["prompt"]
        games.append((groups,records,refs,prompts,parent["folds"][f]["conflict"]))
    return rows,replay,games


def paired(groups, rows, d, ref):
    """With fixed recorded flags, a sharp root endpoint needs at most one extra hit."""
    known = low = high = 0
    for block in groups:
        a = max((d[i] for i,k in block if rows[i].credit),default=0)
        b = max((ref[i] for i,k in block if rows[i].credit),default=0)
        values = [a-b]+[max(a,d[i])-max(b,ref[i]) for i,k in block if rows[i].credit is None]
        known += a-b
        low += min(values)
        high += max(values)
    return dict(known=known,low=low,high=high)


def lock(rows,game,other,replay,blind):
    groups,records,refs,prompts,conflict = game
    target,caps = ideal(groups,records,refs)
    direct = assign(rows,target,list(refs.values()),replay)
    result = dict(roots=len(groups),caps=caps,classes=len(records),
                  deadlines=[sum(rows[i].cost for i,x in enumerate(target) if x==t)
                             for t in (4,3,2,1)])
    for name,waves in (("direct",direct),("cost",blind)):
        summary = schedule_summary(waves,rows)
        d = durations(waves,len(rows))
        bounds = exact(groups,records,refs,d)
        for r,ref in refs.items():
            bound = bounds[r]
            require(bound["value"]<=caps[r]["value"],"exceeds ideal")
            if name=="direct":
                require(summary["prompt"] <= prompts[r], "exceeds reference prompt cost")
                require(bound["value"]==caps[r]["value"] and unrestricted(groups,d,ref)==0,
                        "failed to attain ceiling with item dominance")
            loss = unrestricted(other,d,ref)
            bound.update(other_unrestricted=loss,full_floor=bound["value"]+loss,
                         prompt_delta=summary["prompt"]-prompts[r],
                         delayed_other=sum(d[i]<ref[i] for b in other for i,k in b))
        items = [dict(**x,duration=d[x["index"]]) for x in conflict]
        result[name] = dict(summary=summary,comparison=bounds,obstruction=items,
                            value=min(v["value"] for v in bounds.values()))
    return direct,result


def study():
    rows,replay,games = references()
    # One control for all roots. No calibration, split, reference task scores or flags.
    zero = [0]*len(rows)
    plans = {"cost":assign(rows,zero,[zero],replay)}
    folds = []
    for f,game in enumerate(games):
        plans[str(f)],result = lock(rows,game,games[1-f][0],replay,plans["cost"])
        folds.append(result)
        print("Locked",f,result["direct"]["value"],result["cost"]["value"],flush=True)
    labels,src = inputs()
    for f,(groups,records,refs,_,_) in enumerate(games):
        positives = {i for b in groups for i,k in b if labels[i].credit}
        for name in ("direct","cost"):
            d = durations(plans[str(f) if name=="direct" else "cost"],len(rows))
            for r,ref in refs.items():
                bound = folds[f][name]["comparison"][r]
                held = paired(groups,labels,d,ref)
                observed = column({**refs,"candidate":d},groups,records,positives,r)
                require(observed["candidate"]==held["known"]>=bound["value"],"bad recorded bound")
                rest = paired(games[1-f][0],labels,d,ref)
                bound.update(held=held,other=rest,full={k:v+rest[k] for k,v in held.items()})
    pooled = {name:{r:{k:sum(f[name]["comparison"][r]["held"][k] for f in folds)
                       for k in ("known","low","high")} for r in REFS} for name in ("direct","cost")}
    data = canonical(dict(schema="TGR20.schedules.v1",support=src["support_sha256"],waves=plans))
    report = dict(schema="TGR20.v1",parent=PARENT,pin=PIN,ledger=LEDGER,mask=MASK,
                  support=src["support_sha256"],replay=digest(canonical(replay)),
                  per_wave=CAP,floors=FLOOR,folds=folds,pooled=pooled,schedules=digest(data),
                  updates=[],neural_outcomes=None)
    return encode(report),data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--check",action="store_true")
    parser.add_argument("--resolve",type=Path)
    args = parser.parse_args()
    if args.resolve:
        verify_sources(args.resolve)
    raw,data = study()
    if args.write:
        DIR.mkdir(exist_ok=True)
        (DIR/"receipt.json").write_text(raw,encoding="utf-8",newline="\n")
        (DIR/PLANS).write_bytes(gzip.compress(data,mtime=0))
    require(raw==(DIR/"receipt.json").read_text(encoding="utf-8")
            and data==gzip.decompress((DIR/PLANS).read_bytes()),"receipt or plan drift")
    print("Verified",digest(raw.encode()),digest(data))
