"""TGR-OMEGA-16. Frozen semantic signals, conditional certificates and masked replay."""
import argparse
from collections import defaultdict
from fractions import Fraction as F
import json
from pathlib import Path

from omega_bounds import require
from omega_phase import encode
from tgr13_controller import CAP, FLOOR, PLAN, SKILLS, allocate, inputs, plan, priority
from tgr13_ingest import LEDGER, canonical, digest, read_training
from tgr14 import difference, exposures, schedule_summary, verify_sources
from tgr14_languages import dictionary, prior
from tgr15 import DIR as PREV
from tgr15_game import from_lengths
from tgr16_game import center, game, tie_mean

DIR = PREV.parent/"TGR-OMEGA-16"
PARENT = "5c303e507fe58369686f28dbed9cec8f6d7d263d"
PIN = "03e442cb6d08f481b6f6559538ae2c6a593dcf80393156a448b2a4858c86a487"
FEATURES = "4bbb6ac4cab7cd5d109634288ac0ed40edfabe2291a33f49cc37b766bb691b77"
RADII = (F(0), F(1, 8), F(1, 4), F(1, 2))


def feature_counts(source, keys):
    records = read_training(source)[0]
    counts = {}
    flags = {"compacted=1", "ev_cite=1", "abstain=1", "swap_invariant=1",
             "has_code_or_proof=1", "has_math=1"}
    for r in records:
        active = {x for x in r["primitive_tuple"] if x in flags or
                  (x.startswith("op=") and x != "op=none")}
        require(counts.setdefault(r["class_id"], len(active)) == len(active), "inconsistent tags")
    require(set(counts) == set(keys), "incomplete codebook")
    return [counts[k] for k in keys]


def signals(meta, dev, counts):
    """Inputs restricted to (skill, family), historic dev bits and primitive counts."""
    require(digest(canonical(counts)) == FEATURES and len(meta) == len(counts), "feature pin")
    panel = defaultdict(list)
    for name, records in dev.items():
        for root, family, passed in records:
            require(passed in (0, 1), "invalid bit")
            panel[SKILLS[name], family].append(1-passed)
    matched, covered = set(), set()
    dev_score, structural = {}, {}
    observed = 0
    for k, count in zip(sorted(meta), counts):
        skill, family = meta[k]
        if skill in ("lmcb_rule_switching", "mrmb_superseded_scope"):
            family = family.split("_", 1)[1]
        key = skill, family
        misses = panel.get(key, [])
        if misses:
            matched.add(key)
            covered.add(k)
            observed += 1
        dev_score[k] = F(1+sum(misses), 2+len(misses))
        structural[k] = F(count, 1+count)
    return dict(dev=dev_score, structure=structural), dict(matched_keys=sorted(covered),
                matched_classes=observed,
                matched_families=len(matched), matched_bits=sum(len(panel[k]) for k in matched),
                total_bits=sum(map(len, panel.values())), positive_counts=sum(c > 0 for c in counts))


def shape(signal, weights, robust):
    """Return three matched contrast shapes plus a shrinkage policy."""
    n = len(signal)
    order = sorted(range(n), key=signal.__getitem__)
    g = [signal[i] for i in order]
    z = center(sorted(weights))
    ordinal = tie_mean(center(list(range(n))), g)
    actual = tie_mean(z, g)
    slope = center(g)
    require(ordinal == [F(g.index(v)-g[::-1].index(v), 2) for v in g],
            "midrank control")
    inv = sorted(range(n), key=order.__getitem__)

    def scale(a, norm=None):
        if norm is None:
            norm = max(map(abs, a))
        return [v/norm if norm else F(0) for v in a]
    def restore(a):
        return [a[i] for i in inv]
    # A second, evenly spaced slot dictionary removes all dependence on zeta spacing.
    evenly = [F(i+1, n*(n+1)//2) for i in range(n)]
    direct = game(evenly, signal, F(1, 8))["policy"]
    return dict(rank=restore(scale(ordinal)), linear=restore(scale(slope)),
                zeta=restore(scale(actual)), robust=scale(robust, max(map(abs, z))),
                robust_rank=scale(direct, max(map(abs, center(evenly)))))


def grounded(keys, words, prob, signal):
    groups = defaultdict(list)
    for k in keys:
        groups[len(words[k])].append(k)
    maps = defaultdict(dict)
    certs = {}
    totals = {str(e): dict(value=F(0), pure_value=F(0), tier_value=F(0)) for e in RADII}
    for length, group in sorted(groups.items()):
        n = len(group)
        mass = sum(prob[k][0] for k in group)
        denom = sum(prob[k][1] for k in group)
        w = [prob[k][1]*mass/denom for k in group]
        g = [signal[k] for k in group]
        require(sum(w) == mass, "changed Omega length mass")
        certs[length] = {}
        for e in RADII:
            sol = game(w, g, e)
            if e == F(1, 8):
                robust = sol["policy"]
            for tag in totals[str(e)]:
                totals[str(e)][tag] += sol[tag]
            certs[length][str(e)] = {tag: sol[tag] for tag in
                                      ("value", "pure_value", "tier_value", "cap", "level")}
        maps_here = shape(g, w, robust)
        for tag, v in maps_here.items():
            for k, x in zip(group, v):
                maps[tag][k] = x
        permutation = sorted(group, key=lambda k: digest(canonical(["TGR16", k])))
        for k, j in zip(group, permutation):
            maps["shuffle"][k] = maps["zeta"][j]
            maps["reverse"][k] = -maps["zeta"][k]
            maps["robust_reverse"][k] = -maps["robust"][k]
        # Change only within lengths. All contrasts have the same zero block mean.
        a = sum(len(words[k]) > length for k in keys)
        mid = F(2*a+n-1, 2*(len(keys)-1))
        radius = F(n-1, 2*(len(keys)-1))
        for vector in maps.values():
            require(sum(vector[k] for k in group) == 0, "block shift")
            for k in group:
                require(abs(vector[k]) <= 1, "rank band")
                vector[k] = mid+radius*vector[k]
    return dict(maps), dict(blocks=certs, totals=totals)


def masked_plan(rows, scores):
    """Same Omega-13 budget and rotation with no utility joins or development inputs."""
    require(all(r.credit is None for r in rows), "credit leakage")
    history, waves = [], []
    for t in range(4):
        exclude = set(waves[-1]) if t % 2 else set()
        eligible = [i for i in range(len(rows)) if i not in exclude]
        order = priority(rows, eligible, PLAN, {}, history, class_scores=scores)
        if t >= 2:
            used = set(history)
            order.sort(key=lambda i: i in used)
        wave = allocate(rows, order, not t % 2)
        history.extend(wave)
        waves.append(wave)
    return waves


def calibration(rows, signals_by_name, dev_keys):
    """Post-selection check for a specific possible utility, the root credit fraction."""
    roots, known = defaultdict(set), defaultdict(set)
    for r in rows:
        if not r.replay:
            roots[r.cls].add(r.root)
            if r.credit:
                known[r.cls].add(r.root)
    result = {}
    for name, signal in signals_by_name.items():
        domain = dev_keys if name == "dev" else roots
        gaps = [F(len(known[k]), len(roots[k]))-signal[k] for k in domain]
        result[name] = dict(task_classes=len(gaps), necessary_radius=max(F(0), max(gaps)),
                            incompatible_at_eighth=sum(x > F(1, 8) for x in gaps))
    return result


def study(source=None):
    raw = (PREV/"receipt.json").read_text(encoding="utf-8")
    require(digest(raw.encode()) == PIN, "OMEGA-15 drift")
    prev = json.loads(raw)
    rows, src = inputs()
    words = dictionary(rows, family=True)
    keys = sorted(words)
    prob, book = prior(rows, "family")
    require(prev["codebook"] == book["codebook_sha256"] and src["logical"] == LEDGER
            and prev["support"] == src["support_sha256"] and
            digest(canonical(keys)) == prev["class_order"], "support drift")
    counts = json.loads((DIR/"counts.json").read_text(encoding="utf-8"))
    if source is not None:
        verify_sources(source)
        require(counts == feature_counts(source, keys), "primitive counts")
    meta = {r.cls: (r.skill, r.family) for r in rows}
    signals_by_name, coverage = signals(meta, src["evidence"]["dev"], counts)
    mid = from_lengths([len(words[k]) for k in keys], True)["z"]
    baseline = dict(zip(keys, mid))
    profiles, bounds = {}, {}
    for label, s in signals_by_name.items():
        profiles[label], bounds[label] = grounded(keys, words, prob, s)
    dev_keys = set(coverage["matched_keys"])
    for tag in ("robust", "robust_rank"):
        changed = {k for k in keys if profiles["dev"][tag][k] != baseline[k]}
        require(changed <= dev_keys, "unobserved class moved")
        coverage[tag+"_changed"] = len(changed)
    masked = tuple(r._replace(credit=None) for r in rows)
    cache, comparisons = {}, {}
    for mode in ("masked", "inherited"):
        def run(scores):
            uid = digest(canonical([mode, [str(scores[k]) for k in keys]]))
            if uid not in cache:
                waves = masked_plan(masked, scores) if mode == "masked" else plan(class_scores=scores)
                cache[uid] = dict(order=waves, durations=exposures(waves, rows),
                                  report=schedule_summary(waves, rows))
            return uid
        base = run(baseline)
        if mode == "inherited":
            old = prev["modes"]["length"]["portfolio"]["actions"]["mean_z"]
            require(cache[base]["report"] == prev["schedules"][old]["report"], "midrank drift")
        comparisons[mode] = {}
        for label, m in profiles.items():
            arms = {tag: run(scores) for tag, scores in m.items()}
            trials = {tag: difference(base, v, rows, cache) for tag, v in arms.items()}
            for tag in ("linear", "rank"):
                trials["zeta_vs_"+tag] = difference(arms[tag], arms["zeta"], rows, cache)
            for tag in ("robust_rank", "robust_reverse"):
                trials["robust_vs_"+tag] = difference(arms[tag], arms["robust"], rows, cache)
            comparisons[mode][label] = trials
            print(mode, label, {k: [int(x*47660) for x in t["paired_exposure_delta"]]
                                for k, t in trials.items()}, flush=True)
    return dict(schema="TGR16.v1", parent=PARENT, pin=PIN, ledger=LEDGER,
                support=src["support_sha256"], class_order=prev["class_order"],
                codebook=prev["codebook"], counts=FEATURES, coverage=coverage,
                calibration=calibration(rows, signals_by_name, dev_keys),
                signal_values=signals_by_name, bounds=bounds, comparisons=comparisons,
                schedules={k: v["report"] for k, v in cache.items()}, per_wave=CAP,
                floors=FLOOR, updates=[], neural_outcomes=None)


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
