"""Direct profile optimization and exact constrained replay. CPU and standard library."""
import argparse
from fractions import Fraction as F
import json
from pathlib import Path

from omega_bounds import require
from omega_phase import encode
from tgr13_controller import CAP, FLOOR, inputs
from tgr13_ingest import LEDGER, canonical, digest
from tgr14 import verify_sources, schedule_summary, exposures
from tgr14_languages import dictionary, prior
from tgr15_game import from_lengths
from tgr16 import masked_plan
from tgr17 import DIR as PREV, suite, compare, pooled
from tgr17_calibration import MASK, ROOTS, audit, calibrate, counts, positives, split
from tgr17_game import curve
from tgr18_bounds import durations, indexing, minimum
from tgr18_search import TYPES, assignment, profile_options, search

DIR = PREV.parent/"TGR-OMEGA-18"
PARENT = "6c71c2db74994be1198c98df24a4e8a098abc2e5"
PIN = "c0bd17a35be5de52a16c08c3fa4cfcb4a6bc87d2be6914930b5f6d144ce502df"


def optimize(masked, labels, f, support, keys, cases, base, observed, previous):
    boxes, records = calibrate(keys, support, labels, f, observed)
    require(records == previous["calibration"], "calibration mismatch")
    groups = indexing(masked, labels, f, records)
    options = profile_options(cases, boxes, base)
    active, table, waves, winners = search(masked, options, groups, records)
    require(len(table) == len(TYPES)**len(active), "incomplete search")
    selected = {name:(name,)*len(options) for name in TYPES}
    for tag,(code,choice,order) in winners.items():
        selected[tag] = choice
        waves[tag] = order
    details = {}
    replayed = set()
    for tag,choice in selected.items():
        scores, value = assignment(options, choice)
        identifier = digest(canonical(waves[tag]))
        if identifier not in replayed:
            require(masked_plan(masked, scores) == waves[tag], "priority mismatch")
            replayed.add(identifier)
        if tag in ("zeta","linear"):
            require(identifier == previous["reports"][tag]["ordered_sha256"] and
                    value == F(previous["games"][tag]["value"]), "benchmark drift")
        details[tag] = dict(profile=dict(zip(options, choice)), value=value,
                            score_sha256=digest(canonical([str(scores[k]) for k in keys])))
    for length, block in options.items():
        require(min(v["value"] for v in block.values()) >= 0, "negative allocation guarantee")
    receipt = dict(active=active, candidates=table, selected=details,
                   winner_codes={tag:x[0] for tag,x in winners.items()},
                   certificates={l:{k:{a:v[a] for a in ("value","used","level")}
                                    for k,v in opts.items()} for l,opts in options.items()})
    return waves, receipt, groups, records


def evaluate(rows, labels, fold, waves, receipt, groups, records):
    held = {r for r,j in labels.items() if j == fold}
    observed = positives(r for r in rows if not r.replay and r.root in held)
    check = audit(records, labels, fold, observed)
    check.update(roots=len(held), credited=len({r for k,r in observed}))
    durations_by_root, d, reports = {}, {}, {}
    for tag,order in waves.items():
        table = {k:x for k,x in exposures(order,rows).items() if k in held}
        durations_by_root[tag] = table
        d[tag] = durations(order, len(rows))
        known = [max((v for i,v in root.items() if rows[i].credit),default=0)
                 for root in table.values()]
        summary = schedule_summary(order, rows)
        summary["heldout_credited"] = [sum(x >= j for x in known) for j in (4,3,2,1)]
        summary["worst_exposure"] = minimum(groups, records, d[tag])
        require(check["failures"] or sum(known) >= summary["worst_exposure"], "bad lower bound")
        reports[tag] = summary
    pairs = {}
    for tag in ("band","absolute","paired"):
        for ref in ("zeta","linear"):
            case = compare(waves,ref,tag,rows,durations_by_root)
            bounds = [minimum(groups,records,d[tag],d[ref]),-minimum(groups,records,d[ref],d[tag])]
            require(check["failures"] or bounds[0] <= case["known_delta"] <= bounds[1],
                    "calibrated bound failure")
            case["count_bounds"] = bounds
            pairs[tag+"_vs_"+ref] = case
    receipt.update(audit=check, reports=reports, pairs=pairs)


def study(source=None):
    raw = (PREV/"receipt.json").read_text(encoding="utf-8")
    require(digest(raw.encode()) == PIN, "OMEGA-17 drift")
    parent = json.loads(raw)
    rows, src = inputs()
    if source is not None:
        verify_sources(source)
    masked = tuple(r._replace(credit=None) for r in rows)
    words = dictionary(masked, family=True)
    keys = sorted(words)
    probs, book = prior(masked, "family")
    require(book["codebook_sha256"] == parent["codebook"] and src["logical"] == LEDGER
            and src["support_sha256"] == parent["support"] and digest(canonical(keys)) ==
            parent["class_order"] and parent["mask"] == MASK and parent["root_order"] == ROOTS,
            "changed ledger")
    labels = split(masked, PREV/"folds.txt")
    cases = suite(keys, words, probs)
    mid = from_lengths([len(words[k]) for k in keys],True)["z"]
    base = dict(zip(keys,mid))
    support = counts(masked)
    pending = []
    for f in (0,1):
        known = positives(r for r in rows if not r.replay and labels[r.root] != f)
        answer = optimize(masked, labels, f, support, keys, cases, base, known, parent["folds"][f])
        pending.append(answer)
        print("Locked fold", f, answer[1]["winner_codes"], flush=True)
    folds = []
    for f, (waves, outcome, groups, records) in enumerate(pending):
        evaluate(rows, labels, f, waves, outcome, groups, records)
        folds.append(outcome)
    combined = pooled(folds)
    for name, case in combined.items():
        case["count_bounds"] = [sum(v["pairs"][name]["count_bounds"][i] for v in folds)
                                for i in (0,1)]
    constraints = {l:dict(n=len(group), scale=scale, mass=sum(w["zeta"]),
                          variation=max(curve(w["zeta"]))) for l,(group,w,scale) in cases.items()}
    return dict(schema="TGR18.v1", parent=PARENT, pin=PIN, ledger=LEDGER, mask=MASK,
                support=src["support_sha256"], codebook=book["codebook_sha256"], constraints=constraints,
                per_wave=CAP, floors=FLOOR, folds=folds, pooled=combined,
                updates=[], neural_outcomes=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arg = parser.add_mutually_exclusive_group(required=True)
    arg.add_argument("--write", action="store_true")
    arg.add_argument("--check", action="store_true")
    parser.add_argument("--resolve", type=Path)
    args = parser.parse_args()
    raw = encode(study(args.resolve))
    path = DIR/"receipt.json"
    if args.write:
        DIR.mkdir(exist_ok=True)
        path.write_text(raw, encoding="utf-8", newline="\n")
    require(raw == path.read_text(encoding="utf-8"), "receipt drift")
    print("Verified", digest(raw.encode()))


if __name__ == "__main__":
    main()
