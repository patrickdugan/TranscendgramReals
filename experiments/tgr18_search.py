"""Finite profile-product search through the unmodified budget and floor allocator."""
from collections import Counter
from fractions import Fraction as F
from itertools import product

from omega_bounds import require
from tgr13_controller import allocate
from tgr14 import schedule_summary
from tgr17_game import curve, solve
from tgr18_bounds import durations, envelope, minimum

TYPES = ("zeta", "linear", "band")


def profile_options(cases, boxes, base):
    options = {}
    for length, (keys, arms, scale) in cases.items():
        z = arms["zeta"]
        family = dict(zeta=z, linear=arms["linear"], band=envelope(z, scale))
        lo, hi = zip(*(boxes[k] for k in keys))
        options[length] = {}
        for name, w in family.items():
            require(max(curve(w)) == max(curve(z)) and sum(w) == sum(z), "mass mismatch")
            require(all(x <= y for x,y in zip(curve(w),curve(family["band"]))), "not dominated")
            sol = solve(w, lo, hi)
            radius = F(len(keys)-1, 2*(len(base)-1))
            scores = {k:base[k]+radius*x/scale for k,x in zip(keys,sol["policy"])}
            require(all(abs(scores[k]-base[k]) <= radius for k in keys), "rank band")
            options[length][name] = dict(scores=scores, value=sol["value"], used=sol["used"],
                                         level=sol["level"], weights=w)
        require(all(v["value"] <= options[length]["band"]["value"]
                    for v in options[length].values()), "profile optimum")
    return options


def assignment(options, choices):
    scores, value = {}, F(0)
    for group, name in zip(options.values(), choices, strict=True):
        scores.update(group[name]["scores"])
        value += group[name]["value"]
    return scores, value


class Planner:
    """Exact specialization of masked_plan. Only integer sort buckets are cached."""
    def __init__(self, rows):
        require(all(r.credit is None for r in rows), "labels in scheduler")
        self.rows = rows
        self.order = sorted(range(len(rows)), key=lambda i:(-rows[i].cost, rows[i].uid),
                            reverse=True)
        self.cache = {}

    def rank(self, history, excluded, scores):
        rows = self.rows
        roots = {rows[i].root for i in history}
        rewrites = {rows[i].rewrite for i in history}
        counts = Counter(rows[i].cls for i in history)
        buckets = [[],[],[],[]]
        for i in self.order:
            if i not in excluded:
                r = rows[i]
                buckets[2*(r.root not in roots)+(r.rewrite not in rewrites)].append(i)
        # In the masked rule, 4 times the exact priority is
        # (8 + novel roots + novel rewrites + class score) * (count+5)/(count+1).
        # Fixed-point buckets preserve strict order. Every collision uses full rationals.
        groups = {}
        cache = self.cache
        ids = {k:(x.numerator, x.denominator) for k,x in scores.items()}
        for bucket in reversed(buckets):
            for i in bucket:
                r = rows[i]
                c = counts[r.cls]
                m = 8+(r.root not in roots)+(r.rewrite not in rewrites)
                p,q = ids[r.cls]
                key = (p,q,c,m)
                if key not in cache:
                    cache[key] = (((m*q+p)*(c+5)) << 48)//(q*(c+1))
                h = cache[key]
                groups.setdefault(h, []).append((i,key))
                counts[r.cls] += 1
                roots.add(r.root)
                rewrites.add(r.rewrite)
        def resolve(item):
            i,(p,q,c,m) = item
            return -F((m*q+p)*(c+5),q*(c+1)),rows[i].uid
        order = []
        for h in sorted(groups, reverse=True):
            items = groups[h]
            if len(items) > 1:
                items.sort(key=resolve)
            order.extend(i for i,_ in items)
        return order

    def plan(self, scores):
        history, waves = [], []
        for t in range(4):
            excluded = set(waves[-1]) if t % 2 else set()
            order = self.rank(history, excluded, scores)
            if t >= 2:
                old = set(history)
                order.sort(key=lambda i:i in old)
            wave = allocate(self.rows, order, not t % 2)
            history.extend(wave)
            waves.append(wave)
        return waves


def search(rows, options, groups, records):
    """No held-out labels enter. Maximize the lesser of the two paired lower bounds."""
    planner = Planner(rows)
    active = [length for length,o in options.items()
              if any(o[t]["scores"] != o["band"]["scores"] for t in TYPES)]
    def expand(names):
        m = dict(zip(active,names,strict=True))
        return tuple(m.get(length, "band") for length in options)
    def label(names):
        return "".join(name[0] for name in names)
    fixed, refs = {}, {}
    for name in TYPES:
        scores, _ = assignment(options, (name,)*len(options))
        fixed[name] = planner.plan(scores)
        refs[name] = durations(fixed[name], len(rows))
    results, winners = {}, {}
    best = None
    for names in product(TYPES, repeat=len(active)):
        choice = expand(names)
        scores, value = assignment(options, choice)
        waves = planner.plan(scores) if len(set(names)) != 1 else fixed[names[0]]
        d = durations(waves, len(rows))
        summary = schedule_summary(waves, rows)
        prompt = summary["prompt"]
        absolute = minimum(groups, records, d)
        worst = {name:minimum(groups, records, d, refs[name]) for name in TYPES[:2]}
        margin = min(worst.values())
        key = label(names)
        results[key] = dict(absolute=absolute, worst=worst, margin=margin, prompt=prompt,
                            value=value, order=summary["ordered_sha256"])
        # Lower prompt load and then lexicographic enumeration settle remaining ties.
        objective = margin, absolute, value, -prompt
        if best is None or objective > best:
            best = objective
            winners["paired"] = (key, choice, waves)
        objective2 = absolute, margin, value, -prompt
        if "absolute" not in winners or objective2 > best2:
            best2 = objective2
            winners["absolute"] = (key, choice, waves)
    return active, results, fixed, winners
