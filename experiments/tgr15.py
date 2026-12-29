"""TGR-OMEGA-15. Offline permutation stress and exact policy games on Distillfall."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction as F
import json
from pathlib import Path

from omega_bounds import require
from omega_phase import encode
from tgr13_controller import CAP, FLOOR, FROZEN, PLAN, inputs, plan
from tgr13_ingest import LEDGER, canonical, digest
from tgr14 import (DIR as PREV, difference, exposures, schedule_summary, verify_sources)
from tgr14_languages import dictionary, dense, prior, score_maps
from tgr15_game import arrange, band, combine, from_lengths, project, slots, solve, valid

DIR = PREV.parent/"TGR-OMEGA-15"
PARENT = "f91b9efaea295be8b69360bb4caca09ad98ef672"
PIN = "eb3788b7ca115cf53971f3e77498d146be38d2b437fde0b6689842806c75478e"


def values(rows, waves, keys):
    """Class-local root coverage. Uncredited rows, including replay, earn zero here."""
    counts = defaultdict(dict)
    for j, wave in enumerate(waves):
        for i in wave:
            r = rows[i]
            t = counts[r.cls]
            t.setdefault(r.root, 0)
            if r.credit:
                t[r.root] = max(t[r.root], 4-j)
    return [F(sum(counts[k].values()), 4*len(counts[k])) for k in keys]


def permutations(keys, labels, codes, rate):
    """Prespecified legal witnesses. Reversing rank uses exactly the original code set."""
    identity = tuple(range(len(keys)))
    perms = dict(identity=identity, reverse=arrange(codes, codes, labels),
                 credit_aligned=arrange(rate, codes, labels, True),
                 credit_opposed=arrange(rate, codes, labels))
    for seed in (0, 1):
        order = [digest(canonical(["TGR15", seed, k])) for k in keys]
        perms[f"shuffle_{seed}"] = arrange(order, codes, labels, True)
    require(all(valid(x, labels) for x in perms.values()), "illegal stress case")
    return perms


def matched(x, y, rows, cache):
    data = difference(x, y, rows, cache)
    del data["by_wave"]
    return data


def portfolio(options, cache, p, q, labels):
    """The same feasible actions are offered under every objective."""
    names = list(options)
    rows = [cache[options[k]]["utility"] for k in names]
    gap = [b-a for a, b in zip(p, q)]
    games = {}
    for name, weights in (("omega", p), ("zeta", q), ("difference", gap)):
        game = solve(rows, weights, labels)
        game["public_draw_value"] = max(band(r, weights, labels)[0] for r in rows)
        require(game["value"] >= game["public_draw_value"], "private draw")
        games[name] = game
    base = combine(rows, games["omega"]["selector"])
    alt = combine(rows, games["zeta"]["selector"])
    contrast = [x-y for x, y in zip(alt, base)]
    return dict(actions=options, action_order=names, games=games,
                omega_selector_under_zeta=band(base, q, labels),
                zeta_selector_under_omega=band(alt, p, labels),
                paired_policy_gain_under_zeta=band(contrast, q, labels),
                objective_gap_on_zeta_strategy=band(alt, gap, labels))


def study():
    data = (PREV/"receipt.json").read_text(encoding="utf-8")
    require(digest(data.encode()) == PIN, "OMEGA-14 drift")
    previous = json.loads(data)
    rows, src = inputs()
    require(src["logical"] == LEDGER and src["support_sha256"] == previous["support_sha256"],
            "ledger drift")
    words = dictionary(rows, family=True)
    keys = sorted(words)
    n = len(keys)
    prob, meta = prior(rows, "family")
    require(meta["codebook_sha256"] == previous["languages"]["family"]["diagnostics"]
            ["codebook_sha256"] and n == 543, "dictionary mismatch")
    p, q = ([prob[k][j] for k in keys] for j in (0, 1))
    maps = score_maps(prob)
    scores = {tag: [maps["rank_"+tag][k] for k in keys] for tag in ("o", "z", "joint")}
    size = Counter(r.cls for r in rows)
    positive = Counter(r.cls for r in rows if r.credit)
    rate = [F(positive[k], size[k]) for k in keys]
    density = dense(size)
    cache = {}

    def run(vector, arm=PLAN):
        require(len(vector) == n and min(vector) >= 0 and max(vector) <= 1, "invalid scores")
        uid = digest(canonical([arm, list(map(str, vector))]))
        if uid not in cache:
            order = plan(arm, class_scores=dict(zip(keys, vector, strict=True)))
            cache[uid] = dict(order=order, report=schedule_summary(order, rows),
                              utility=values(rows, order, keys), durations=exposures(order, rows))
        return uid

    neutral = [F(1, 2)]*n
    fixed = dict(neutral=run(neutral), frozen=run(neutral, FROZEN),
                 small_first=run([1-density[k] for k in keys]),
                 large_first=run([density[k] for k in keys]))
    modes = {}
    for mode, labels in (("all", [0]*n), ("length", [len(words[k]) for k in keys])):
        means = {tag: project(v, labels) for tag, v in scores.items()}
        control = from_lengths([len(words[k]) for k in keys], mode == "length")
        require(means == control, "length-only control differs")
        invariant = {tag: run(v) for tag, v in means.items()}
        if mode == "all":
            require(means["z"] == neutral, "uniform neutral")
        menu = dict(fixed)
        for name, uid in invariant.items():
            if uid not in menu.values():
                menu["mean_"+name] = uid
        portfolio_report = portfolio(menu, cache, p, q, labels)
        print(mode, "exact games solved", flush=True)
        pairs = {tag: matched(invariant["o"], invariant[tag], rows, cache)
                 for tag in ("z", "joint")}
        trials = {}
        for name, perm in permutations(keys, labels, q, rate).items():
            ids = {tag: run([v[j] for j in perm]) for tag, v in scores.items()}
            if name == "identity":
                for tag, uid in ids.items():
                    orig = previous["languages"]["family"]["scores"]["rank_"+tag]
                    require(cache[uid]["report"] == previous["schedules"][orig], "replay drift")
            trials[name] = dict(permutation=perm)
            for tag in ("joint", "z"):
                c = matched(ids["o"], ids[tag], rows, cache)
                c["guard"] = c["alternative"] if c["paired_exposure_delta"][0] > 0 else c["base"]
                trials[name][tag] = c
            print(mode, name, [str(v) for v in trials[name]["joint"]["paired_exposure_delta"]],
                  flush=True)
        # A fallback yields zero for all label completions on this witness, certifying tightness.
        witness = {tag: min(trials, key=lambda x: trials[x][tag]["paired_exposure_delta"][0])
                   for tag in ("joint", "z")}
        for tag, name in witness.items():
            c = trials[name][tag]
            require(c["guard"] == c["base"], "missing zero witness")
        modes[mode] = dict(block_sizes=dict(Counter(labels)), invariant=pairs,
                           portfolio=portfolio_report, revealed=trials,
                           length_only_scores_identical=True, guard_worst=0, zero_witness=witness)
    return dict(schema="TGR15.v1", parent=PARENT, parent_receipt=PIN, ledger=LEDGER,
                support=src["support_sha256"], codebook=meta["codebook_sha256"],
                class_order=digest(canonical(keys)), items=len(rows), classes=n,
                class_root_pairs=len({(r.cls, r.root) for r in rows}),
                task_roots=len({r.root for r in rows if not r.replay}), updates=[],
                neural_outcomes=None, per_wave=CAP, floors=FLOOR, modes=modes,
                slot_game=slots(p, q, n//2),
                schedules={uid: dict(report=entry["report"], utility_sha256=digest(
                    canonical(list(map(str, entry["utility"]))))) for uid, entry in cache.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arg = parser.add_mutually_exclusive_group(required=True)
    arg.add_argument("--write", action="store_true")
    arg.add_argument("--check", action="store_true")
    parser.add_argument("--resolve", type=Path, help="optional full audit of local source files")
    args = parser.parse_args()
    if args.resolve:
        verify_sources(args.resolve)
    raw = encode(study())
    dest = DIR/"receipt.json"
    if args.write:
        DIR.mkdir(parents=True, exist_ok=True)
        dest.write_text(raw, encoding="utf-8", newline="\n")
    require(dest.read_text(encoding="utf-8") == raw, "receipt mismatch")
    print("Verified", digest(raw.encode()))


if __name__ == "__main__":
    main()
