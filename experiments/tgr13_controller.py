"""Deterministic finite-ledger planning. No model or optimizer is imported."""
from collections import Counter, defaultdict
from fractions import Fraction as F
from functools import lru_cache
import gzip
import json
from typing import NamedTuple

from omega_bounds import require
from tgr13_ingest import DIR, ARMS, canonical, digest
from tgr13_priors import box

PLAN = "sequential"
FROZEN = "frozen_order"
CAP = (307200, 204800)
FLOOR = dict(agonist_budget=25000, distill_bench=14000, hs2_pairwise_swap=12000,
             lmcb_rule_switching=20000, mrmb_superseded_scope=10000,
             replay_formal_math_code=40000, replay_general_lang=120000,
             terminal_bash=32000, terminal_tool_replay=20000, thematic_graphwalks=11000,
             tool_error_recovery=10500, uncertainty_bench=21000, west_abstention_cal=12000,
             west_custody=5000, west_evidence_cite=1300)
SKILLS = {"practice_dev_14": "terminal_bash", "distillbench_dev_16": "distill_bench",
          "lmcb_dev_16": "lmcb_rule_switching", "mrmb_dev_18": "mrmb_superseded_scope",
          "account_inky_dev_8": "accounting_unavailable"}
SOURCES = "f23dd77e3af81cf2620dd1eb86a4ef8b6185ac78a2d214750fdb63d4f83d255b"


class Item(NamedTuple):
    file: int
    line: int
    uid: str
    root: str
    cls: str
    rewrite: str
    code: str
    skill: str
    family: str
    cost: int
    prompt: int
    bits: int
    ratio: int
    credit: int | None
    flags: int

    @property
    def replay(self):
        return self.skill.startswith("replay_")


@lru_cache(None)
def inputs():
    text = (DIR/"sources.json").read_text(encoding="utf-8")
    require(digest(text.encode()) == SOURCES, "source file changed")
    src = json.loads(text)
    data = gzip.decompress((DIR/"support.jsonl.gz").read_bytes())
    require(digest(data) == src["support_sha256"], "training metadata changed")
    rows = tuple(Item(*json.loads(s)) for s in data.splitlines())
    require(len(rows) == len({r.uid for r in rows}) == 14606 and
            {r.skill for r in rows} == set(FLOOR) and
            not {r.root for r in rows}.intersection(src["evidence"]["exclusions"]),
            "support or split drift")
    for j, arm in enumerate(ARMS):
        idx = [i for i, r in enumerate(rows) if (r.flags >> j) & 1]
        require(digest(canonical(idx)) == src["native"][arm]["index_sha256"], "RCO mask")
    return rows, src


def measurements(meta, updates=()):
    """Only the five historical development panels or new, individually verified dev roots."""
    stats = defaultdict(lambda: [0, 0])
    seen = set(meta["exclusions"])
    for panel, rows in meta["dev"].items():
        for root, family, passed in rows:
            skill = SKILLS[panel]
            for label in ([skill, skill+"/"+family] if skill == "terminal_bash" else [skill]):
                stats[label][0] += passed
                stats[label][1] += 1
    train = {r.root for r in inputs()[0]}
    for r in updates:
        require(r["split"] == "dev" and r["verified"] is True and r["panel"] in SKILLS
                and type(r["passed"]) is bool and r["root_key"] not in seen | train
                and len(r["root_key"]) == 24 and all(c in "0123456789abcdef" for c in r["root_key"])
                and len(r["adapter_sha256"]) == 64 and
                all(c in "0123456789abcdef" for c in r["adapter_sha256"]),
                "invalid or reused development event")
        seen.add(r["root_key"])
        skill = SKILLS[r["panel"]]
        labels = [skill]
        if skill == "terminal_bash":
            label = skill+"/"+r["family"]
            require(label in stats, "unmapped practice family")
            labels.append(label)
        for label in labels:
            stats[label][0] += int(r["passed"])
            stats[label][1] += 1
    return dict(stats)


@lru_cache(None)
def masses():
    """Per-class exact dyadic mean, and outward zeta enclosures on distinct frames."""
    rows, _ = inputs()
    classes = defaultdict(dict)
    shift = max(r.bits for r in rows)
    for row in rows:
        classes[row.cls][row.code] = (1 << (shift-row.bits), row.ratio)
    weights = {}
    for k, codes in classes.items():
        total = sum(x for x, z in codes.values())
        a = sum(x*z for x, z in codes.values())
        weights[k] = (F(total, len(codes)), F(a, len(codes)), F(a+total, len(codes)))
    totals = tuple(sum(col) for col in zip(*weights.values()))
    # Exact sums and no floating conversion, even for codes thousands of bits long.
    return {k: (o/totals[0], l/totals[2], h/totals[1]) for k, (o, l, h) in weights.items()}


@lru_cache(None)
def robust_rank():
    # Soft, bounded prior contribution. Take the worse rank across both reference families.
    prior = masses()
    ranks = []
    for j in (0, 1):
        values = sorted(set(row[j] for row in prior.values()))
        table = {v: F(i, len(values)-1) for i, v in enumerate(values)}
        ranks.append({k: table[row[j]] for k, row in prior.items()})
    return {k: min(a, ranks[1][k]) for k, a in ranks[0].items()}


def deficit(stats, item):
    label = item.skill
    if label == "terminal_bash":
        label += "/"+item.family
    passed, n = stats.get(label, (0, 0))
    return F(n-passed+1, n+2)  # Laplace smoothing, unmeasured is neutral


def priority(rows, available, arm, stats, history, *, class_scores=None):
    """Score once per wave. Within each class discount successive equivalent examples."""
    tie = lambda i: rows[i].uid
    if arm in ARMS:
        mask = 1 << ARMS.index(arm)
        return sorted(available, key=lambda i: (not rows[i].flags & mask, tie(i)))
    roots = {rows[i].root for i in history}
    rewrites = {rows[i].rewrite for i in history}
    counts = Counter(rows[i].cls for i in history)
    rank = robust_rank() if class_scores is None else class_scores
    def novel(i):
        r = rows[i]
        return (r.root not in roots, r.rewrite not in rewrites, bool(r.credit))
    order = sorted(available, key=lambda i: (novel(i), -rows[i].cost, tie(i)), reverse=True)
    score = {}
    for i in order:
        r = rows[i]
        a, b, v = novel(i)
        signal = (1+2*deficit(stats, r)+F(v, 2)+F(a+b, 4)+rank[r.cls]/4)
        score[i] = signal*(1+F(4, 1+counts[r.cls]))
        counts[r.cls] += 1
        roots.add(r.root)
        rewrites.add(r.rewrite)
    return sorted(order, key=lambda i: (-score[i], tie(i)))


def exact_tail(rows, items, target):
    """First feasible subset in priority order via integer bitset knapsack."""
    if not target:
        return []
    mask = (1 << (target+1))-1
    trace = []
    possible = 1
    for i in items:
        trace.append((i, possible))
        possible |= (possible << rows[i].cost) & mask
        if possible >> target:
            result = []
            for j, earlier in reversed(trace):
                if not ((earlier >> target) & 1):
                    result.append(j)
                    target -= rows[j].cost
            require(target == 0, "broken backtrace")
            return result[::-1]
    raise ValueError("infeasible exact supervised-token tail")


def allocate(rows, order, reserve):
    """Separate task and anchor purses. Reserve enough rows for the next wave's floors."""
    by_skill = defaultdict(list)
    for i in order:
        by_skill[rows[i].skill].append(i)
    chosen = []
    room = {}
    for skill, floor in FLOOR.items():
        seq = by_skill[skill]
        cost = 0
        for i in seq:
            chosen.append(i)
            cost += rows[i].cost
            if cost >= floor:
                break
        require(cost >= floor, "infeasible skill floor")
        room[skill] = sum(rows[i].cost for i in seq)-cost
        if reserve:
            room[skill] -= floor+max(rows[i].cost for i in seq)
        require(room[skill] >= 0, "insufficient floor reserve")
    required = set(chosen)
    for replay, target in enumerate(CAP):
        left = target-sum(rows[i].cost for i in chosen if rows[i].replay == replay)
        candidates = []
        for i in order:
            r = rows[i]
            if i in required or r.replay != replay or r.cost > room[r.skill]:
                continue
            candidates.append(i)
            room[r.skill] -= r.cost
        for size in (2400, 6400, 16000, 40000):
            used = []
            rem = left
            for i in candidates:
                if rem-rows[i].cost < size:
                    break
                used.append(i)
                rem -= rows[i].cost
            try:
                tail = exact_tail(rows, candidates[len(used):], rem)
            except ValueError:
                continue
            chosen.extend(used+tail)
            break
        else:
            raise ValueError("no exact budget closure")
    # Independent stable interleaving avoids emitting one continuous skill run.
    return sorted(chosen, key=lambda i: digest(("TGR13/order/"+rows[i].uid).encode()))


def plan(arm=PLAN, updates=(), *, class_scores=None):
    rows, src = inputs()
    require(arm in ARMS+(PLAN, FROZEN), "unknown policy")
    require(all(type(u["after_wave"]) is int and 1 <= u["after_wave"] <= 3 for u in updates),
            "development update outside refresh window")
    fixed = (priority(rows, range(len(rows)), PLAN, measurements(src["evidence"]), [],
                      class_scores=class_scores)
             if arm == FROZEN else None)
    history, waves = [], []
    parent = src["evidence"]["adapter"]
    for t in range(4):
        events = [u for u in updates if u["after_wave"] == t]
        if events:
            prefix = digest(canonical(waves))
            child = events[0]["adapter_sha256"]
            required = {"after_wave", "prefix_sha256", "adapter_sha256", "parent_sha256",
                        "root_key", "panel", "passed", "split", "verified"}
            for event in events:
                fields = required | ({"family"} if event["panel"] == "practice_dev_14" else set())
                require(set(event) == fields and event["parent_sha256"] == parent
                        and event["prefix_sha256"] == prefix and event["adapter_sha256"] == child,
                        "outcome has different history or lineage")
            parent = child
        exclude = set(waves[-1]) if t % 2 else set()
        eligible = [i for i in range(len(rows)) if i not in exclude]
        stats = measurements(src["evidence"], [u for u in updates if u["after_wave"] <= t])
        order = ([i for i in fixed if i not in exclude] if fixed is not None else
                 priority(rows, eligible, arm, stats, history, class_scores=class_scores))
        # Common rotation. A static slate can do this in advance, with no feedback.
        if t >= 2:
            exposed = set(history)
            order.sort(key=lambda i: i in exposed)
        slate = allocate(rows, order, not t % 2)
        waves.append(slate)
        history.extend(slate)
    return waves


def coverage_interval(covered, possible, overhead=1, radius=F(1, 32)):
    """Probability of a class with credited exposure, under a per-class recoding envelope."""
    weights = masses()
    lo = min(sum((weights[k][j] for k in covered), F(0)) for j in (0, 1))
    hi = min(F(1), max(sum((weights[k][j] for k in possible), F(0)) for j in (0, 2)))
    ratio = 2**(2*overhead)
    lo = box(lo, ratio, radius)[0] if covered else F(0)
    hi = box(hi, ratio, radius)[1] if possible else F(0)
    return [F(int(lo*10**12), 10**12), F(-(-hi*10**12//1), 10**12)]
