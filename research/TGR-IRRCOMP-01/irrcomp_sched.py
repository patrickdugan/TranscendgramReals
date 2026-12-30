"""irrcomp_sched: fold-independent scheduler port (TGR-OMEGA-21 pattern).

Synthetic toy port of the omega-21 selector structure: masked rows (skill, root,
replay, credit hidden), family dictionary, neutral planner reference, deferred
skill detection, priority = depth + advance * skill-bonus, greedy wave assign,
credited root-checkpoints vs linear reference. CPU toy only -- not Distillfall.
"""
import math
from collections import Counter


class Row:
    def __init__(self, skill, root, replay=False, credit=None, cost=1.0, exposure=1.0):
        self.skill = skill
        self.root = root
        self.replay = replay
        self.credit = credit
        self.cost = cost
        self.exposure = exposure


class FoldIndepScheduler:
    def __init__(self, rows, advance=2, waves_budget=None):
        self.rows = rows
        self.advance = advance
        self.waves_budget = waves_budget or len(rows)

    def _neutral_plan(self):
        """neutral reference: order by (skill, root) stable."""
        order = sorted(range(len(self.rows)), key=lambda i: (self.rows[i].skill, self.rows[i].root, i))
        waves = []
        for i in order:
            placed = False
            for w in waves:
                if sum(self.rows[j].cost for j in w) + self.rows[i].cost <= self.waves_budget / max(len(waves), 1) + 1e-9:
                    w.append(i); placed = True; break
            if not placed:
                waves.append([i])
        return waves

    def _depth(self, waves, i):
        for wi, w in enumerate(waves):
            if i in w:
                return wi
        return len(waves)

    def plan(self):
        rows = self.rows
        neutral = self._neutral_plan()
        replay = [[i for i in w if rows[i].replay] for w in neutral]
        depth = {i: self._depth(neutral, i) for i in range(len(rows))}
        size = Counter(r.root for r in rows if not r.replay)
        deferred = Counter()
        for i, r in enumerate(rows):
            if not r.replay and size[r.root] == 1 and depth[i] < 3:
                deferred[r.skill] += 1
        skill = min(deferred, key=lambda k: (-deferred[k], k)) if deferred else None
        priority = []
        for i, r in enumerate(rows):
            bonus = self.advance * int(r.skill == skill) if skill else 0
            priority.append(depth[i] + bonus)
        # greedy wave assign by priority then unseen-first
        order = sorted(range(len(rows)), key=lambda i: (priority[i], rows[i].replay, i))
        waves = []
        for i in order:
            placed = False
            for w in waves:
                if sum(rows[j].cost for j in w) + rows[i].cost <= 2.0:
                    w.append(i); placed = True; break
            if not placed:
                waves.append([i])
        credited = set()
        seen_roots = Counter()
        for wi, w in enumerate(waves):
            for i in w:
                r = rows[i]
                if not r.replay and wi >= 2 and r.root not in seen_roots:
                    credited.add(r.root)
                seen_roots[r.root] += 1
        return waves, {"credited_roots": len(credited), "skill_bonus": skill}
