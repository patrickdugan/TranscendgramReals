"""TGR-OMEGA-14. Deterministic CPU counterfactual schedules on the Omega-13 support."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction as F
import json
from pathlib import Path

from omega_bounds import require
from omega_phase import encode
from tgr13 import DIR as BASE, FILE
from tgr13_controller import CAP, FLOOR, inputs, masses, plan, robust_rank
from tgr13_ingest import (LEDGER, canonical, describe as frame_data, dev, digest,
                          key, ledger, read_training, utility)
from tgr14_languages import LANGUAGES, describe, prior, score_maps, dense

DIR = BASE.parent/"TGR-OMEGA-14"
PARENT = "c53832c82af423c25d460181ba5d585c01676d54"
PINS = {"receipt.json": "9eec591066f175474c54208c0b85a186ac167cfe4a27730e0dadac9198e45a91",
        FILE: "fb99a55cd7d9524c0b2e85251d83f69681232d274003966c3ce48c0908f6e1d1"}


def verify_sources(path):
    """Optional full verification of compact frames, utility joins and split."""
    rows, meta = inputs()
    data, loc, files, _, rev = read_training(path)
    ids, audit, train = ledger(path)
    require(rev == meta["revision"] and files == [k for k, _ in meta["files"]]
            and (audit, train) == (meta["audit_file_sha256"], meta["training_sha256"])
            and dev(path, data) == meta["evidence"], "source mismatch")
    for r, raw in zip(rows, data, strict=True):
        family, _, bits, ratio, code, rewrite = frame_data(raw)
        expected = (*loc[raw["item_id"]], key(raw["item_id"]), key(raw["root_id"]),
                    raw["class_id"], rewrite, code, raw["stratum"], family, raw["n_sup"],
                    raw["n_prompt"], bits, ratio, utility(raw, ids))
        require(expected == r[:-1], "source mismatch")
    print("Verified source frames, logical ledger, dev exclusions and credit joins.")


def schedule_summary(waves, rows):
    require(len(waves) == 4, "bad horizon")
    credited, roots, items = set(), set(), set()
    checkpoints = []
    prompt = 0
    for j, wave in enumerate(waves):
        require(len(set(wave)) == len(wave) and (not j % 2 or not set(wave) & set(waves[j-1])),
                "repeated exposure within half")
        amounts = Counter()
        for i in wave:
            require(type(i) is int and 0 <= i < len(rows), "bad index")
            r = rows[i]
            amounts[r.skill] += r.cost
            prompt += r.prompt
            if not r.replay:
                roots.add(r.root)
                if r.credit:
                    credited.add(r.root)
        require(all(amounts[s] >= v for s, v in FLOOR.items()) and sum(amounts.values()) == sum(CAP)
                and sum(rows[i].cost for i in wave if rows[i].replay) == CAP[1], "budget or floors")
        items.update(wave)
        checkpoints.append(dict(credited=len(credited), possible=len(roots), skill_tokens=dict(amounts),
                                count=len(wave), ordered_sha256=digest(canonical(wave))))
    require(len(items) == len(rows), "rotation missed items")
    return dict(waves=checkpoints, prompt=prompt, ordered_sha256=digest(canonical(waves)))


def exposures(waves, rows):
    """Number of checkpoints that have already seen each task item."""
    out = defaultdict(dict)
    for j, wave in enumerate(waves):
        for i in wave:
            if not rows[i].replay:
                out[rows[i].root].setdefault(i, len(waves)-j)
    return out


def paired(a, b, rows):
    """Sharp checkpoint-averaged exposure difference b-a, sharing unknown item labels."""
    lo = hi = 0
    require(a.keys() == b.keys() and a, "different task roots")
    for root, x in a.items():
        y = b[root]
        require(x.keys() == y.keys(), "different support")
        known_a = max((x[i] for i in x if rows[i].credit), default=0)
        known_b = max((y[i] for i in y if rows[i].credit), default=0)
        choices = [known_b-known_a]
        for i in x:
            if rows[i].credit is None:
                choices.append(max(known_b, y[i])-max(known_a, x[i]))
        lo += min(choices)
        hi += max(choices)
    return [F(v, 4*len(a)) for v in (lo, hi)]


def difference(base, alt, rows, cache):
    a, b = cache[base], cache[alt]
    diff = []
    for w, v in zip(a["order"], b["order"], strict=True):
        left, right = set(w)-set(v), set(v)-set(w)
        cost = sum(rows[i].cost for i in left)
        require(cost == sum(rows[i].cost for i in right), "unequal charge")
        diff.append(dict(out=len(left), added=len(right), replaced_supervised=cost))
    return dict(base=base, alternative=alt, by_wave=diff,
                replaced_supervised=sum(x["replaced_supervised"] for x in diff),
                paired_exposure_delta=paired(a["durations"], b["durations"], rows),
                prompt_delta=b["report"]["prompt"]-a["report"]["prompt"],
                credited_delta=[y["credited"]-x["credited"] for x, y in
                                zip(a["report"]["waves"], b["report"]["waves"], strict=True)])


def study():
    for file, expected in PINS.items():
        require(digest((BASE/file).read_text(encoding="utf-8").encode()) == expected, "parent drift")
    original = json.loads((BASE/FILE).read_text(encoding="utf-8"))
    rows, src = inputs()
    require(src["logical"] == LEDGER and not original["updates"], "wrong study")
    universe = sorted({r.cls for r in rows})
    cache, tables = {}, {}
    omega = {}
    for name in LANGUAGES:
        prob, meta = prior(rows, name)
        family = name.split("_")[0] if name.startswith(("semantic", "family")) else "frame"
        p = {k: row[0] for k, row in prob.items()}
        require(omega.setdefault(family, p) == p, "Omega changed in matched family")
        maps = score_maps(prob)
        if name == "frame":
            require(prob == masses() and maps["rank_joint"] == robust_rank(), "rank mismatch")
            maps["ties_only"] = dense({k: (maps["rank_o"][k], maps["rank_z"][k]) for k in p})
        diagnostics = describe(prob, meta, maps)
        refs = {}
        for kind, scores in maps.items():
            uid = digest(canonical([str(scores[k]) for k in universe]))
            if uid not in cache:
                waves = plan(class_scores=scores)
                cache[uid] = dict(order=waves, durations=exposures(waves, rows),
                                  report=schedule_summary(waves, rows))
            refs[kind] = uid
        if name == "frame":
            require(cache[refs["rank_joint"]]["order"] == original["waves"], "baseline mismatch")
        comparisons = {}
        for label, a, b in [("rank", "rank_o", "rank_z"), ("joint", "rank_o", "rank_joint"),
                            ("mass", "mass_o", "mass_z")]:
            comparisons[label] = difference(refs[a], refs[b], rows, cache)
        if name == "frame":
            comparisons["ties_only"] = difference(refs["rank_o"], refs["ties_only"], rows, cache)
            comparisons["beyond_ties"] = difference(refs["ties_only"], refs["rank_z"], rows, cache)
        tables[name] = dict(diagnostics=diagnostics, scores=refs, comparisons=comparisons)
        print(name, *(c["replaced_supervised"] for c in comparisons.values()), flush=True)
    return dict(schema="TGR14.v1", parent=PARENT, pins=PINS, ledger=LEDGER,
                support_sha256=src["support_sha256"], classes=len(universe), items=len(rows),
                frames=len({r.code for r in rows}), floors=FLOOR, task_replay_per_wave=CAP,
                outcomes=None, updates=[], languages=tables,
                schedules={k: v["report"] for k, v in cache.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arg = parser.add_mutually_exclusive_group(required=True)
    arg.add_argument("--write", action="store_true")
    arg.add_argument("--check", action="store_true")
    parser.add_argument("--resolve", type=Path, help="optional authorized local source directory")
    args = parser.parse_args()
    if args.resolve:
        verify_sources(args.resolve)
    raw = encode(study())
    path = DIR/"receipt.json"
    if args.write:
        DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(raw, encoding="utf-8", newline="\n")
    require(path.read_text(encoding="utf-8") == raw, "receipt mismatch")
    print("Verified", digest(raw.encode()))


if __name__ == "__main__":
    main()
