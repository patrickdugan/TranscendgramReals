"""TGR-OMEGA-02 matched conditional-transfer panel. No fitting or network access."""

import argparse
import json
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
from random import Random

import omega
import omega_fixture as f
import omega_sequential as seq
from omega_bounds import ONE, ZERO, Source, dot, require

DIR = Path(__file__).resolve().parents[1] / "research/TGR-OMEGA-02"
OLD_HASH = "72eea41ef5548109e6b9f4d2211d5c81865ce4eaca58df162a4cdb354c891d85"
FRESH = range(7200, 7212)
SEEDS = (*f.SEEDS, *FRESH)
RADII = (ZERO, F(1, 64), F(1, 16), F(1, 4))
PAIRS = ("rco", "qubo_sa", "exact", "ties")
ATOMIC = tuple(F(len(word) == 1, 8) for word in f.WORDS)


def prior():
    lo, eps, _ = f.ledger(f.grammar(), f.T)
    hi, pending, _ = f.ledger(f.grammar(), 7)
    # Derive the allowed caps at the cutoff from declared output types alone.
    slow = [p for p in f.grammar() if p.run(f.T)[0] == "pending"]
    require(tuple(p.word for p in slow) == f.WORDS and {len(p.bits) for p in slow} == {12},
            "expected one pending typed spelling per class")
    unit = F(1, 4096)
    src = Source(lo, tuple(x+unit for x in lo), eps, unit)
    require(hi == src.upper and not pending and len(slow)*unit == eps, "completion mismatch")
    return src


def old_receipt():
    text = omega.RECEIPT.read_text(encoding="utf-8")
    require(sha256(text.encode()).hexdigest() == OLD_HASH, "OMEGA-01 receipt has changed")
    return json.loads(text)["decisions"]


def select(src):
    # Proposal generation sees only training rows and the T=4 lower masses.
    frozen = {}
    for seed in SEEDS:
        rows = f.pack(seed)
        frozen[str(seed)] = {name: omega.propose(weights, rows, seed)
                             for name, weights in (("prefix", src.lower), ("atomic_only", ATOMIC))}
    return frozen


def normalize(masses):
    return tuple(x / sum(masses, ZERO) for x in masses)


def average(vectors):
    return tuple(sum(column, ZERO)/len(vectors) for column in zip(*vectors, strict=True))


def grouping(tests):
    return tuple(tuple(j for j, (w, _) in enumerate(tests) if w[:len(v)] == v)
                 for v in f.WORDS)


def rates(masks, groups, indices):
    chosen = sum(1 << j for j in indices)
    counts = [(mask & chosen).bit_count() for mask in masks]
    return tuple(F(sum(counts[j] for j in g), len(g)*len(indices)) for g in groups)


def pack_results(seed, decisions, src, tests, groups, paths):
    rows = f.pack(seed)
    supports = [f.covered(rows, ids) for ids in omega.STATES]
    masks = tuple(omega.solution_masks(supports, paths))
    scores = {"uniform_mean": rates(masks, groups, range(len(supports)))}
    tie_counts, schedules, optima = {}, {}, {}

    def record(key, ids):
        ids = tuple(ids)
        require(f.budget(ids) == f.BUDGET and ids == tuple(sorted(ids)), "bad schedule")
        ix = omega.STATES.index(ids)
        # Verify actual table composition against the segmentation count.
        tables = {f.WORDS[c]: f.TABLES[c] for c in supports[ix]}
        outcomes = [f.predict(tables, w) == target for w, target in tests]
        require(all(bool(m & (1 << ix)) == ok for m, ok in zip(masks, outcomes, strict=True)),
                "table execution mismatch")
        scores[key] = rates(masks, groups, [ix])
        schedules[key] = ids

    record("uniform", Random(seed + 10000).choice(omega.STATES))
    for name, weights in (("prefix", src.lower), ("atomic_only", ATOMIC)):
        _, ties = omega.optimum(weights, supports)
        optima[name] = set(ties)
        tie_counts[name] = len(ties)
        require(tuple(decisions[name]["exact"]) == omega.STATES[ties[0]], "optimum mismatch")
        scores[name + "/ties"] = rates(masks, groups, ties)
        for method in omega.SOLVERS:
            record(name + "/" + method, decisions[name][method])
    require(optima["prefix"] <= optima["atomic_only"], "primitive optimum lost")
    # Independent of the response panel. Count solver departures from maximum
    # primitive coverage before interpreting their transfer differences.
    primitive_counts = {name: len(f.covered(rows, ids) & set(range(8)))
                        for name, ids in schedules.items()}

    # Three consecutive batches, two records each. The first consumes all replay.
    # Measure how the replay batch changes the value of the first fresh batch.
    def solved(ids):
        hit = f.covered(rows, ids)
        return [any(path <= hit for path in alternatives) for alternatives in paths]

    interactions = {}
    for name, ids in schedules.items():
        left, right, both = map(solved, (ids[:2], ids[2:4], ids[:4]))
        require(all(z or not (x or y) for x, y, z in zip(left, right, both)), "nonmonotone")
        unlock = [z and not x and not y for x, y, z in zip(left, right, both)]
        overlap = [x and y for x, y in zip(left, right)]
        interactions[name] = dict(unlocked=sum(unlock), displaced=sum(overlap),
                                  change=seq.difference(rates(unlock, groups, [0]),
                                                        rates(overlap, groups, [0])))
    return dict(seed=seed, schedules=schedules, tie_counts=tie_counts, scores=scores,
                shared_optima=len(optima["prefix"] & optima["atomic_only"]),
                primitive_counts=primitive_counts,
                interactions=interactions)


def compare(src, d):
    nominal = dot(normalize(src.lower), d)
    completed = dot(normalize(src.upper), d)
    radius = src.reversal(d)
    if radius is not None:
        value = src.lower_value(d, radius)
        require(value == 0 if radius else value <= 0, "incorrect break-even")
    bounds = {}
    for r in RADII:
        proof = src.minimize(d, r)
        lower = proof["result"]["value"]
        crude_radius = min(ONE, r + src.pending / (src.total + src.pending))
        crude = nominal - crude_radius * (max(d)-min(d))
        upper = -src.lower_value([-x for x in d], r)
        require(crude <= lower <= completed <= upper, "bound failed")
        bounds[str(r)] = dict(crude=crude, lower=lower, upper=upper)
    return dict(advantage=d, nominal=nominal, completed=completed, first_nonpositive=radius,
                bounds=bounds, certificate=src.minimize(d, RADII[1]))


def summarize(packs, src):
    means = {arm: average([p["scores"][arm] for p in packs]) for arm in packs[0]["scores"]}
    scenarios = dict(prefix=normalize(src.lower), completed=normalize(src.upper),
                     uniform_class=(F(1, 20),)*20, triples=(ZERO,)*16 + (F(1, 4),)*4)
    values = {arm: {name: dot(q, d) for name, q in scenarios.items()} for arm, d in means.items()}
    comparisons = {}
    for method in PAIRS:
        w, b = "prefix/" + method, "atomic_only/" + method
        d = seq.difference(means[w], means[b])
        row = compare(src, d)
        # One fixed adverse distribution across packs vs a pack-aware adversary.
        per_pack = [src.lower_value(seq.difference(p["scores"][w], p["scores"][b]), RADII[1])
                    for p in packs]
        row["pack_aware_lower"] = sum(per_pack)/len(packs)
        row["strict_pack_wins"] = sum(x > 0 for x in per_pack)
        require(row["pack_aware_lower"] <= row["bounds"][str(RADII[1])]["lower"],
                "ambiguity order reversed")
        comparisons[method] = row
    changes = {}
    for arm in packs[0]["interactions"]:
        parts = [p["interactions"][arm] for p in packs]
        d = average([p["change"] for p in parts])
        changes[arm] = dict(unlocked=sum(p["unlocked"] for p in parts),
                            displaced=sum(p["displaced"] for p in parts),
                            interval=src.interval(d, RADII[1]))
    failures = {arm: sum(p["primitive_counts"][arm] < p["primitive_counts"]["atomic_only/exact"]
                         for p in packs) for arm in packs[0]["primitive_counts"]}
    return dict(values=values, comparisons=comparisons, interactions=changes,
                primitive_shortfalls=failures,
                strict_refinements=sum(p["tie_counts"]["atomic_only"] > p["shared_optima"]
                                       for p in packs))


def audit(src, frozen):
    old = old_receipt()
    require(set(frozen) == set(map(str, SEEDS)), "unexpected packs")
    for seed, choice in frozen.items():
        require(set(choice) == {"prefix", "atomic_only"} and
                all(set(v) == set(omega.SOLVERS) for v in choice.values()), "unexpected arms")
        if seed in old:
            require(all(tuple(ids) == tuple(old[seed][arm][solver])
                        for arm in choice for solver, ids in choice[arm].items()), "replication mismatch")
    tests = list(f.holdout(f.calibration()))
    groups = grouping(tests)
    require(len(tests) == len(set(y for _, y in tests)) == 1608 and all(groups), "holdout")
    paths = [f.segmentations(w) for w, _ in tests]
    require(len(set(src.lower[:8])) == 1, "unequal primitive masses")
    refinement_margin = src.lower[0] - sum(src.lower[8:]) - src.pending
    require(refinement_margin > 0, "prefix prior need not refine primitive coverage")
    packs = [pack_results(s, frozen[str(s)], src, tests, groups, paths) for s in SEEDS]
    return dict(study="TGR-OMEGA-02", base_receipt_sha256=OLD_HASH, budget=f.BUDGET,
                feasible=len(omega.STATES), class_sizes=list(map(len, groups)),
                lower=src.lower, upper=src.upper, pending=src.pending, atom=src.atom,
                primitive_refinement_margin=refinement_margin,
                replication=summarize(packs[:len(f.SEEDS)], src),
                fresh=summarize(packs[len(f.SEEDS):], src), all=summarize(packs, src),
                sequential=seq.run(), packs=packs)


def encode(report):
    return json.dumps(report, sort_keys=True, default=str, separators=(",", ":")) + "\n"


def split_report(report):
    # Store rows separately so a single pack can be inspected or diffed.
    rows = report.pop("packs")
    return {"packs.jsonl": "".join(map(encode, rows)),
            "receipt.json": json.dumps(report, default=str, sort_keys=True, indent=2) + "\n"}


def replay():
    rows = [json.loads(s) for s in (DIR/"packs.jsonl").read_text(encoding="utf-8").splitlines()]
    frozen = {str(p["seed"]): {name: {k: p["schedules"][name+"/"+k] for k in omega.SOLVERS}
                                for name in ("prefix", "atomic_only")} for p in rows}
    return frozen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true")
    group.add_argument("--check", action="store_true")
    args = parser.parse_args()
    src = prior()
    report = audit(src, select(src) if args.write else replay())
    files = split_report(report)
    for name, contents in files.items():
        if args.write:
            DIR.mkdir(exist_ok=True, parents=True)
            (DIR/name).write_text(contents, encoding="utf-8", newline="\n")
        else:
            require((DIR/name).read_text(encoding="utf-8") == contents, f"mismatch in {name}")
    print("24 packs checked, 96 supervised slots including 32 replay.")
    for group in ("replication", "fresh", "all"):
        for method, row in report[group]["comparisons"].items():
            bounds = row["bounds"]["1/64"]
            print(group, method, *(round(100*float(x), 6) for x in
                  [row["nominal"], bounds["crude"], bounds["lower"], bounds["upper"]]),
                  "break-even", None if row["first_nonpositive"] is None
                  else round(100*float(row["first_nonpositive"]), 6))


if __name__ == "__main__":
    main()
