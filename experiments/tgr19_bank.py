"""Reconstruct all 162 pinned slates without training, then verify the compact bank."""
import argparse
import gzip
import json
from pathlib import Path

from omega_bounds import require
from tgr13_controller import inputs
from tgr13_ingest import LEDGER, canonical, digest
from tgr14 import schedule_summary, verify_sources
from tgr14_languages import dictionary, prior
from tgr15_game import from_lengths
from tgr17 import DIR as CAL, suite
from tgr17_calibration import MASK, ROOTS, calibrate, counts, positives, split
from tgr18 import DIR as PREV, PIN as CAL_PIN
from tgr18_bounds import indexing
from tgr18_search import TYPES, Planner, assignment, profile_options

DIR = PREV.parent/"TGR-OMEGA-19"
PARENT = "d269a31fb34ec9108a6f608dd2538cfc86d53423"
PIN = "2544e039daf5d82a9f947e5804da607754eb55f0e0aacdbe8ea73eb6bc374a24"
FILE = "membership.bin.gz"


def read_pin(directory, expected):
    raw = (directory/"receipt.json").read_text(encoding="utf-8")
    require(digest(raw.encode()) == expected, "parent drift")
    return json.loads(raw)


def prepare():
    prev = read_pin(PREV, PIN)
    cal = read_pin(CAL, CAL_PIN)
    rows, src = inputs()
    masked = tuple(r._replace(credit=None) for r in rows)
    words = dictionary(masked, family=True)
    keys = sorted(words)
    labels = split(masked, CAL/"folds.txt")
    require(prev["support"] == src["support_sha256"] and src["logical"] == prev["ledger"] == LEDGER
            and prev["mask"] == MASK and prev["pin"] == CAL_PIN and cal["root_order"] == ROOTS
            and digest(canonical(words)) == prev["codebook"], "ledger drift")
    folds = []
    for f in range(2):
        observed = positives(r for r in rows if not r.replay and labels[r.root] != f)
        boxes, records = calibrate(keys, counts(masked), labels, f, observed)
        require(records == cal["folds"][f]["calibration"], "class limits changed")
        groups = indexing(masked, labels, f, records)
        parent = prev["folds"][f]
        require(parent["active"] == [7,8,9,10] and len(parent["candidates"]) == 81, "bad menu")
        folds.append((parent, boxes, records, groups))
    return masked, words, folds


def pack(waves, count):
    out = bytearray(count)
    for j, wave in enumerate(waves):
        for i in wave:
            out[i] |= 1 << j
    return bytes(out)


def rebuild():
    rows, words, folds = prepare()
    keys = sorted(words)
    cases = suite(keys, words, prior(rows, "family")[0])
    base = dict(zip(keys, from_lengths([len(words[k]) for k in keys], True)["z"]))
    data = bytearray()
    for f, (parent, boxes, _, _) in enumerate(folds):
        options = profile_options(cases, boxes, base)
        planner = Planner(rows)
        for name, meta in sorted(parent["candidates"].items()):
            code = dict(zip(parent["active"], name, strict=True))
            choice = [next(t for t in TYPES if t[0] == code.get(k,"b")) for k in options]
            scores, _ = assignment(options, choice)
            order = planner.plan(scores)
            require(digest(canonical(order)) == meta["order"], "schedule reconstruction")
            data.extend(pack(order, len(rows)))
        print("Rebuilt fold", f, flush=True)
    return bytes(data)


def load_bank():
    masked, _, folds = prepare()
    order = sorted(range(len(masked)), key=lambda i: digest(("TGR13/order/"+masked[i].uid).encode()))
    raw = gzip.decompress((DIR/FILE).read_bytes())
    require(len(raw) == 162*len(masked), "size mismatch")
    offset = 0
    games = []
    for parent, _, records, groups in folds:
        actions = {}
        for name, meta in sorted(parent["candidates"].items()):
            part = raw[offset:offset+len(masked)]
            offset += len(masked)
            waves = [[i for i in order if part[i] & bit] for bit in (1,2,4,8)]
            summary = schedule_summary(waves, masked)
            require(summary["ordered_sha256"] == meta["order"] and summary["prompt"] == meta["prompt"]
                    and part == pack(waves, len(masked)), "schedule drift")
            actions[name] = bytes(5-(b & -b).bit_length() for b in part)
        games.append((actions, groups, records, parent))
    return games, digest(raw)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    p.add_argument("--resolve", type=Path)
    args = p.parse_args()
    if args.resolve:
        verify_sources(args.resolve)
    data = rebuild()
    if args.write:
        DIR.mkdir(exist_ok=True)
        (DIR/FILE).write_bytes(gzip.compress(data, mtime=0))
    require(gzip.decompress((DIR/FILE).read_bytes()) == data, "bank mismatch")
    print("Verified 162 schedules", load_bank()[1])
