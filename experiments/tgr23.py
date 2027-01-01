"""Certify the optimal private Distillfall lottery and optionally sample a plan."""
import argparse
import gzip
import json
from collections import defaultdict
from fractions import Fraction as F
from math import lcm
from pathlib import Path
from random import Random, SystemRandom

from omega_bounds import require
from omega_phase import encode
from tgr13_controller import CAP, FLOOR, inputs
from tgr13_ingest import LEDGER, canonical, digest
from tgr14 import schedule_summary, verify_sources
from tgr18_bounds import durations
from tgr19_bank import read_pin
from tgr19_game import REFS, pack_hits
from tgr21_bounds import profile, deviation
from tgr22 import DIR as PREV
from tgr22_lp import instance
from tgr23_bound import upper

DIR = PREV.parent / "TGR-OMEGA-23"
PARENT = "621828b45f1ce954b36ae13e742a955a99ee8ca5"
PIN = "9d11a45fc4621a83f0872eb7d3de1841d065c569a89130b78720dfd7a7b7fa0b"


def load(name):
    return json.loads(gzip.decompress((DIR / (name+".json.gz")).read_bytes()))


def order(rows):
    return sorted(range(len(rows)), key=lambda i:digest(("TGR13/order/"+rows[i].uid).encode()))


def waves(mask, indices):
    return [[i for i in indices if mask[i] & bit] for bit in (1, 2, 4, 8)]


def tickets(plans):
    weights = [F(p) for p,_ in plans]
    require(sum(weights) == 1 and min(weights) > 0, "invalid lottery")
    total = lcm(*(p.denominator for p in weights))
    return total, [int(p*total) for p in weights]


def draw(rows, lottery, rng):
    total, weights = tickets(lottery["plans"])
    ticket = rng.randrange(total)
    for j, weight in enumerate(weights):
        if ticket < weight:
            break
        ticket -= weight
    mask = bytearray.fromhex(lottery["plans"][j][1])
    for ids in lottery["cycles"]:
        shift = rng.randrange(len(ids))
        values = [mask[i] for i in ids]
        for k, i in enumerate(ids):
            mask[i] = values[(k+shift) % len(ids)]
    return waves(mask, order(rows))


def check_schedule(plan, rows, replay, limit):
    summary = schedule_summary(plan, rows)
    require([[i for i in wave if rows[i].replay] for wave in plan] == replay, "changed replay")
    require(summary["prompt"] <= limit, "prompt overrun")
    return summary


def validate(rows, replay, limit, lottery):
    cycles = lottery["cycles"]
    seen = set()
    for ids in cycles:
        require(len(ids) >= 2 and len(set(ids)) == len(ids) and seen.isdisjoint(ids), "bad cycle")
        require(all(type(i) is int and 0 <= i < len(rows) and not rows[i].replay for i in ids)
                and len({(rows[i].skill, rows[i].cost) for i in ids}) == 1, "unsafe exchange")
        seen.update(ids)
    total, weights = tickets(lottery["plans"])
    indices = order(rows)
    sums = [0]*len(rows)
    max_prompt = 0
    minima = dict.fromkeys(FLOOR, sum(CAP))
    support = []
    for weight, (_, raw) in zip(weights, lottery["plans"]):
        mask = bytes.fromhex(raw)
        require(len(mask) == len(rows) and max(mask) < 16, "bad membership")
        plan = waves(mask, indices)
        report = check_schedule(plan, rows, replay, limit)
        for wave in report["waves"]:
            for s in minima:
                minima[s] = min(minima[s], wave["skill_tokens"][s])
        # Rearrangement bounds even arbitrary permutations inside each cycle.
        cost = report["prompt"]
        for ids in cycles:
            prompts = [rows[i].prompt for i in ids]
            counts = [mask[i].bit_count() for i in ids]
            cost += sum(a*b for a,b in zip(sorted(prompts), sorted(counts)))
            cost -= sum(a*b for a,b in zip(prompts, counts))
        require(cost <= limit, "rotation could exceed prompt limit")
        max_prompt = max(max_prompt, cost)
        d = durations(plan, len(rows))
        support.append((F(weight, total), bytes(d)))
        for i, value in enumerate(d):
            sums[i] += weight*value
    means = [F(v, total) for v in sums]
    for ids in cycles:
        avg = F(sum(sums[i] for i in ids), total*len(ids))
        for i in ids:
            means[i] = avg
    stats = dict(templates=len(weights), cycles=len(cycles), rotated_items=len(seen),
                 prompt_upper=max_prompt, minimum_skill_tokens=minima,
                 mean_sha256=digest(canonical(list(map(str, means)))))
    return means, support, stats


def check_ties(groups, hits, means, support, cycles, ref, rec):
    """Verify E max = max E on this attack, including correlated cyclic shifts."""
    index = {i:(j,k) for j,ids in enumerate(cycles) for k,i in enumerate(ids)}
    count = 0
    for block in groups:
        items = [i for i,k in block if i in hits]
        if len(items) < 2:
            continue
        count += 1
        parts = defaultdict(list)
        fixed = []
        for i in items:
            if i in index:
                j,k = index[i]
                parts[j].append(k)
            else:
                fixed.append(i)
        expected = F(0)
        for p,d in support:
            base = max((d[i] for i in fixed), default=0)
            expected += p*base
            for t in range(base+1, 5):
                miss = F(1)
                for j, offsets in parts.items():
                    ids = cycles[j]
                    n = len(ids)
                    miss *= F(sum(all(d[ids[(k+s)%n]] < t for k in offsets)
                                  for s in range(n)), n)
                expected += p*(1-miss)
        if expected != max(means[i] for i in items):
            # A singleton realizing the reference maximum preserves the surrogate cost.
            keep = max(items, key=ref.__getitem__)
            require(means[keep] == max(means[i] for i in items), "nonminimal attack")
            hits.difference_update(set(items)-{keep})
            count -= 1
    require(deviation(groups, rec, hits) == 0, "replacement violates counts")
    return count


def study():
    prev = read_pin(PREV, PIN)
    data = instance()
    rows, replay, groups, rec, refs = data
    require(prev["ledger"] == LEDGER and prev["support"] == inputs()[1]["support_sha256"]
            and prev["replay"] == digest(canonical(replay)), "pin drift")
    limit = prev["prompt_limit"]
    lottery, proof = load("lottery"), load("proof")
    means, support, stats = validate(rows, replay, limit, lottery)
    cases = {}
    for j,ref in enumerate(refs):
        value, hits, _ = profile(groups, rec, means, ref)
        multi = check_ties(groups, hits, means, support, lottery["cycles"], ref, rec)
        realized = sum(max((means[i] for i,k in block if i in hits), default=0)
                       - max((ref[i] for i,k in block if i in hits), default=0)
                       for block in groups)
        require(realized == value, "attack value mismatch")
        cases[str(j//2)+REFS[j%2]] = dict(value=value, multi=multi, hits=pack_hits(hits, len(rows)))
    lower = min(case["value"] for case in cases.values())
    bound, peak = upper(data, proof)
    require(prev["upper"] == prev["lower"] < lower == bound <= F(prev["lottery_bound"]),
            "optimality gap or inconsistent parent")
    return dict(schema="TGR23.v1", parent=PARENT, pin=PIN, ledger=LEDGER, support=prev["support"],
                replay=prev["replay"], roots=len(groups), classes=len(rec), rows=len(rows),
                per_wave=CAP, floors=FLOOR, prompt_limit=limit, **stats, cases=cases,
                lower=lower, upper=bound, deterministic=prev["upper"], gain=lower-prev["upper"],
                previous_upper=prev["lottery_bound"], price_peak=peak, cuts=len(proof["cuts"]),
                certificates=dict(lottery=digest(canonical(lottery)), proof=digest(canonical(proof))),
                neural_outcomes=None, updates=[])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    parser.add_argument("--resolve", type=Path)
    parser.add_argument("--draw", type=Path)
    parser.add_argument("--seed", type=int, help="reproducible demo only")
    args = parser.parse_args()
    if args.resolve:
        verify_sources(args.resolve)
    report = study()
    raw = encode(report)
    path = DIR / "receipt.json"
    if args.write:
        path.write_text(raw, encoding="utf-8", newline="\n")
    require(path.read_text(encoding="utf-8") == raw, "receipt drift")
    if args.draw:
        rows, replay, *_ = instance()
        rng = SystemRandom() if args.seed is None else Random(args.seed)
        plan = draw(rows, load("lottery"), rng)
        check_schedule(plan, rows, replay, report["prompt_limit"])
        with args.draw.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(encode(dict(schema="TGR23.draw.v1", support=report["support"], waves=plan)))
    print("Verified", digest(raw.encode()))
