"""TGR-OMEGA-13. Generate, audit, or update a local curriculum proposal. Never trains."""
import argparse
from collections import Counter
from fractions import Fraction as F
import json
from pathlib import Path

from omega_bounds import require
from omega_phase import encode
from tgr13_controller import (ARMS, CAP, FLOOR, FROZEN, PLAN, SOURCES, coverage_interval,
                              inputs, masses, measurements, plan)
from tgr13_horizons import examples
from tgr13_ingest import DIR, canonical, digest, read_training, key
from tgr13_priors import fixtures

BANK = "a91e65f0f2e017a5196d2a068734159d4a43986e"
PREVIOUS = "b716f0e0b9d57b55835e574d7090899e1a7edf05e8bf2b374d63e4280eeb5dd1"
FILE = "curriculum.v1.json"


def summary(indices, universe):
    rows, _ = inputs()
    batch = [rows[i] for i in indices]
    known = {r.root for r in batch if r.credit}
    possible = {r.root for r in batch if not r.replay}
    require(known <= possible <= universe, "inconsistent utility scope")
    classes = {r.cls for r in batch}
    budgets = Counter()
    for r in batch:
        budgets[r.skill] += r.cost
    return dict(rows=len(indices), items=len(set(indices)), sup=sum(budgets.values()),
                prompt=sum(r.prompt for r in batch), by_skill=dict(budgets),
                replay=sum(r.cost for r in batch if r.replay), classes=len(classes),
                roots=len({r.root for r in batch}), rewrites=len({r.rewrite for r in batch}),
                unique_task_roots=len(possible), credited_roots=len(known),
                uniform_verified_exposure=[F(len(s), len(universe)) for s in (known, possible)],
                semantic_verified_exposure=coverage_interval({r.cls for r in batch if r.credit},
                                                            classes),
                ordered_indices_sha256=digest(canonical(indices)))


def evaluate(waves):
    rows, _ = inputs()
    universe = {r.root for r in rows if not r.replay}
    prior = set()
    credits, classes, possible = set(), set(), set()
    reports = []
    require(len(waves) == 4, "need four waves")
    for j, slate in enumerate(waves):
        require(all(type(i) is int and 0 <= i < len(rows) for i in slate)
                and len(set(slate)) == len(slate), "invalid or repeated item")
        require(not j % 2 or not set(waves[j-1]) & set(slate), "double spend within epoch")
        rec = summary(slate, universe)
        require(rec["sup"] == sum(CAP) and rec["replay"] == CAP[1], "budget mismatch")
        require(all(rec["by_skill"].get(s, 0) >= v for s, v in FLOOR.items()), "skill floor")
        roots = {rows[i].root for i in slate}
        rec.update(wave=j+1, new_roots=len(roots-prior))
        prior |= roots
        credits.update(rows[i].root for i in slate if rows[i].credit)
        possible.update(rows[i].root for i in slate if not rows[i].replay)
        classes.update(rows[i].cls for i in slate)
        rec["cumulative"] = dict(roots=len(prior), classes=len(classes),
                                 credited_roots=len(credits), task_roots=len(possible),
                                 verified_exposure=[F(len(s), len(universe)) for s in (credits, possible)])
        reports.append(rec)
    avg = [sum(rec["cumulative"]["verified_exposure"][j] for rec in reports)/4 for j in (0, 1)]
    return dict(waves=reports, total=summary(sum(waves, []), universe), mean_over_prefixes=avg)


def manifest(updates=()):
    _, source = inputs()
    waves = plan(PLAN, updates)
    check = evaluate(waves)
    return dict(schema="TGR13.curriculum.v1", status="offline_proposal_only",
                bank=BANK, sources_sha256=SOURCES, support_sha256=source["support_sha256"],
                source_revision=source["revision"], order="zero-based indices into support.jsonl.gz",
                policy=PLAN, conditional_propensity=dict(selected=1, omitted=0,
                        historical_logging_propensity=None, inverse_propensity_supported=False),
                per_wave_min_supervised=FLOOR, exposures=check,
                prefix_sha256=[digest(canonical(waves[:j])) for j in range(1, 5)],
                dev_passes_trials=measurements(source["evidence"], updates),
                updates=list(updates), neural_success_interval=[0, 1],
                future_counterfactual_outcome=None, waves=waves)


def prior_diagnostics():
    prior = masses()
    top = max(prior, key=lambda k: prior[k][0])
    low = sum(max(F(0), l-o, o-h) for o, l, h in prior.values())/2
    high = sum(max(abs(o-l), abs(o-h)) for o, l, h in prior.values())/2
    def enclose(a, b):
        scale = 10**20
        return [F(int(a*scale), scale), F(-(-b*scale//1), scale)]
    return dict(tv=enclose(low, high), largest_class=top,
                omega_share=enclose(prior[top][0], prior[top][0]),
                zeta_share=enclose(*prior[top][1:]))


def study(saved=None):
    raw = (DIR.parent/"TGR-OMEGA-12/receipt.json").read_text(encoding="utf-8")
    require(digest(raw.encode()) == PREVIOUS, "OMEGA-12 drift")
    rows, src = inputs()
    doc = manifest()
    comparisons = {a: evaluate(plan(a)) for a in ARMS+(FROZEN,)}
    comparisons[PLAN] = doc["exposures"]
    native = {a: summary([i for i, r in enumerate(rows) if r.flags & (1 << j)],
                         {r.root for r in rows if not r.replay}) for j, a in enumerate(ARMS)}
    result = dict(study="TGR-OMEGA-13", previous_sha256=PREVIOUS, bank=BANK,
                  support=summary(list(range(len(rows))), {r.root for r in rows if not r.replay}),
                  sources_sha256=SOURCES, ledger_sha256=src["logical"],
                  manifest_sha256=digest(encode(doc).encode()), native=native,
                  prior=prior_diagnostics(), comparisons=comparisons, synthetic=fixtures(),
                  historical_only=src["logged"], sequential_neural_outcome=None,
                  horizons=examples(None if saved is None else saved["horizons"]))
    return doc, result


def resolve(doc, directory):
    """Reopen authorized training slates and verify every reference, without emitting text."""
    rows, src = inputs()
    raw, loc, files, _, rev = read_training(directory)
    require(rev == doc["source_revision"] and files == [v[0] for v in src["files"]], "wrong bundle")
    for slate in doc["waves"]:
        for i in slate:
            r, item = rows[i], raw[i]
            require(key(item["item_id"]) == r.uid and loc[item["item_id"]] == (r.file, r.line)
                    and item["n_sup"] == r.cost and item["class_id"] == r.cls and
                    key(item["root_id"]) == r.root, "locator mismatch")
    print("Resolved every planned training row and supervised cost.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    actions = p.add_mutually_exclusive_group(required=True)
    for tag in ("write", "check", "replay"):
        actions.add_argument("--"+tag, action="store_true")
    actions.add_argument("--updates", type=Path, help="JSON array of fresh, verified development bits")
    p.add_argument("--output", type=Path, help="new file for an updated proposal")
    p.add_argument("--resolve", type=Path, help="authorized local source directory")
    args = p.parse_args()
    if args.updates:
        require(args.output is not None, "supply a new output filename")
        updates = json.loads(args.updates.read_text(encoding="utf-8"))
        doc = manifest(updates)
        with args.output.open("x", encoding="utf-8", newline="\n") as f:
            f.write(encode(doc))
    else:
        rec, out = DIR/"receipt.json", DIR/FILE
        saved = json.loads(rec.read_text(encoding="utf-8")) if args.replay else None
        doc, evidence = study(saved)
        for path, obj in ((rec, evidence), (out, doc)):
            if args.write:
                path.write_text(encode(obj), encoding="utf-8", newline="\n")
            require(path.read_text(encoding="utf-8") == encode(obj), "mismatch in "+path.name)
        for arm, result in evidence["comparisons"].items():
            row = result["total"]
            print(arm, row["sup"], row["classes"], row["roots"], row["credited_roots"])
    if args.resolve:
        resolve(doc, args.resolve)
    print("Offline proposal SHA-256", digest(encode(doc).encode()))


if __name__ == "__main__":
    main()
