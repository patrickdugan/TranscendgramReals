"""TGR-OMEGA-17. Matched concentration and two-way holdout on the pinned ledger."""
import argparse
from fractions import Fraction as F
import json
from pathlib import Path

from omega_bounds import require
from omega_phase import encode
from tgr13_controller import CAP, FLOOR, inputs
from tgr13_ingest import LEDGER, canonical, digest
from tgr14 import exposures, paired, schedule_summary, verify_sources
from tgr14_languages import dictionary, prior
from tgr15_game import from_lengths
from tgr16 import DIR as PREV, feature_counts, masked_plan, signals
from tgr16_game import center, dot
from tgr17_calibration import MASK, ROOTS, audit, calibrate, counts, positives, split
from tgr17_game import curve, shapes, solve, tv_range, worst_gap

DIR = PREV.parent/"TGR-OMEGA-17"
PARENT = "c80a9b67b288e0562d70c9fc28e02050ce35683b"
PIN = "ddc44a41f1d70d545e88b6ac75af9954323ec386c8ea3819344aa844d6385803"


def suite(keys, words, probs):
    cases = {}
    for length in sorted(set(map(len, words.values()))):
        block = [k for k in keys if len(words[k]) == length]
        mass = sum(probs[k][0] for k in block)
        norm = sum(probs[k][1] for k in block)
        z = [probs[k][1]*mass/norm for k in block]
        arms = shapes(z)
        scale = max(max(map(abs, center(w))) for w in arms.values())
        cases[length] = block, arms, scale
    return cases


def spacing(cases):
    details = {}
    for length, (block, arms, scale) in cases.items():
        z = arms["zeta"]
        details[length] = dict(size=len(block), mass=sum(z), scale=scale, tv=max(curve(z)),
            shapes={name: dict(first=max(w), last=min(w), profile_hash=digest(canonical(list(map(str, w)))),
                               zeta_over=worst_gap(z, w), over_zeta=worst_gap(w, z))
                    for name, w in arms.items()})
    return details


def policies(cases, boxes, base):
    profiles, details, limits = {}, {}, {}
    for length, (group, arms, scale) in cases.items():
        lo, hi = zip(*(boxes[k] for k in group))
        limits[length] = tv_range(arms["zeta"], lo, hi)
        radius = F(len(group)-1, 2*(len(base)-1))
        for name, w in arms.items():
            sol = solve(w, lo, hi)
            rec = details.setdefault(name, dict(value=F(0), blocks={}))
            rec["value"] += sol["value"]
            rec["blocks"][length] = {k: sol[k] for k in ("value", "level", "used")}
            profile = profiles.setdefault(name, {})
            for k, x in zip(group, sol["policy"], strict=True):
                require(abs(x) <= scale and (boxes[k] != (0, 1) or not x), "out of band")
                profile[k] = base[k]+radius*x/scale
        val = {name: rec["blocks"][length]["value"] for name, rec in details.items()}
        require(val["chord"] <= val["zeta"] <= val["cap"], "envelope violation")
        require(limits[length]["lower"] <= min(val.values()) and
                max(val.values()) <= limits[length]["upper"], "TV violation")
    return profiles, details, limits


def compare(waves, first, second, rows, durations):
    a, b = (durations[name] for name in (first, second))
    charges = [sum(rows[i].cost for i in set(x)-set(y))
               for x, y in zip(waves[first], waves[second], strict=True)]
    def duration(table):
        return sum(max((d for i, d in root.items() if rows[i].credit), default=0)
                   for root in table.values())
    before, after = duration(a), duration(b)
    return dict(base=first, alternative=second, known_delta=after-before,
                paired=paired(a, b, rows), swapped=sum(charges),
                prompt_delta=sum(rows[i].prompt for w in waves[second] for i in w)-
                             sum(rows[i].prompt for w in waves[first] for i in w))


def evaluate(rows, assignment, f, waves, details, profiles, records, cases, base):
    """Held-out joins first enter here, after all scheduling decisions for this fold."""
    test = {r for r, j in assignment.items() if j == f}
    outcomes = positives(r for r in rows if r.root in test and not r.replay)
    stats = audit(records, assignment, f, outcomes)
    actual = {k: F(sum(i == k for i, _ in outcomes), n-m) for k, (n,m,*_) in records.items()}
    for name, profile in profiles.items():
        gain = F(0)
        for group, _, scale in cases.values():
            radius = F(len(group)-1, 2*(len(base)-1))
            u = [actual.get(k, F(0)) for k in group]
            gain += dot([(profile[k]-base[k])*scale/radius for k in group], u)
        details[name]["realized_linear_gain"] = gain
        require(stats["failures"] or gain >= details[name]["value"], "bound not achieved")
    stats.update(roots=len(test), credited_roots=len({r for _, r in outcomes}))
    durations = {arm: {k: v for k, v in exposures(w, rows).items() if k in test}
                 for arm, w in waves.items()}
    reports = {arm: schedule_summary(w, rows) for arm, w in waves.items()}
    for name, report in reports.items():
        known = [max((d for i,d in v.items() if rows[i].credit), default=0)
                 for v in durations[name].values()]
        report["heldout_credited"] = [sum(d >= j for d in known) for j in (4,3,2,1)]
        report["score_hash"] = digest(canonical([str(z) for _, z in sorted(
            (base if name == "mid" else profiles[name]).items())]))
    pairs = {}
    for ref in ("mid", "zeta"):
        for arm in profiles:
            if ref != arm:
                pairs[arm+"_vs_"+ref] = compare(waves, ref, arm, rows, durations)
    return dict(audit=stats, reports=reports, pairs=pairs, games=details, calibration=records)


def pooled(folds):
    """Pool held-out root durations. No concatenation of full training schedules."""
    size = sum(f["audit"]["roots"] for f in folds)
    result = {}
    for key in folds[0]["pairs"]:
        refs = [f["pairs"][key] for f in folds]
        interval = [sum(r["paired"][j]*f["audit"]["roots"] for r,f in zip(refs,folds))/size
                    for j in (0, 1)]
        known = sum(r["known_delta"] for r in refs)
        require(interval[0] <= F(known, 4*size) <= interval[1], "paired interval")
        result[key] = dict(known_delta=known, paired=interval)
    return result


def study(source=None):
    raw = (PREV/"receipt.json").read_text(encoding="utf-8")
    require(digest(raw.encode()) == PIN, "OMEGA-16 drift")
    previous = json.loads(raw)
    rows, src = inputs()
    words = dictionary(rows, family=True)
    keys = sorted(words)
    probs, book = prior(rows, "family")
    require(previous["codebook"] == book["codebook_sha256"] and src["logical"] == LEDGER
            and previous["support"] == src["support_sha256"]
            and digest(canonical(keys)) == previous["class_order"], "lineage drift")
    count = json.loads((PREV/"counts.json").read_text(encoding="utf-8"))
    if source is not None:
        verify_sources(source)
        require(count == feature_counts(source, keys), "primitive counts")
    old, _ = signals({r.cls:(r.skill,r.family) for r in rows}, src["evidence"]["dev"], count)
    cases = suite(keys, words, probs)
    base = dict(zip(keys, from_lengths([len(words[k]) for k in keys], True)["z"]))
    sensitivity = {}
    for name, g in old.items():
        boxes = {k: (max(0, x-F(1,8)), min(1, x+F(1,8))) for k,x in g.items()}
        _, games, _ = policies(cases, boxes, base)
        require(games["zeta"]["value"] == F(previous["bounds"][name]["totals"]["1/8"]["value"]),
                "common-radius regression")
        sensitivity[name] = {a: v["value"] for a,v in games.items()}
    assignment = split(rows, DIR/"folds.txt")
    masked = tuple(r._replace(credit=None) for r in rows)
    support = counts(masked)
    mid = masked_plan(masked, base)
    folds = []
    for f in (0,1):
        observed = positives(r for r in rows if not r.replay and assignment[r.root] != f)
        boxes, records = calibrate(keys, support, assignment, f, observed)
        profiles, details, limits = policies(cases, boxes, base)
        waves = {"mid":mid}
        for name, scores in profiles.items():
            print(f, name, float(details[name]["value"]), flush=True)
            waves[name] = masked_plan(masked, scores)
        folds.append(evaluate(rows, assignment, f, waves, details, profiles, records, cases, base))
        folds[-1]["tv_only"] = limits
    return dict(schema="TGR17.v1", parent=PARENT, pin=PIN, ledger=LEDGER,
                support=src["support_sha256"], class_order=previous["class_order"],
                codebook=previous["codebook"], root_order=ROOTS, mask=MASK,
                alpha=F(1,20), divisor=80*len(support), per_wave=CAP, floors=FLOOR,
                spacing=spacing(cases), sensitivity=sensitivity, folds=folds, pooled=pooled(folds),
                updates=[], neural_outcomes=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arg = parser.add_mutually_exclusive_group(required=True)
    arg.add_argument("--write", action="store_true")
    arg.add_argument("--check", action="store_true")
    parser.add_argument("--resolve", type=Path)
    args = parser.parse_args()
    raw = encode(study(args.resolve))
    dest = DIR/"receipt.json"
    if args.write:
        dest.write_text(raw, encoding="utf-8", newline="\n")
    require(dest.read_text(encoding="utf-8") == raw, "receipt mismatch")
    print("Verified", digest(raw.encode()))


if __name__ == "__main__":
    main()
