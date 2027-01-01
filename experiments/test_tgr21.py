"""Exhaustive finite checks and direct verification of stored Distillfall attacks."""
from collections import Counter
import gzip
from itertools import product
import json
from random import Random
import unittest

from tgr13_ingest import digest
from tgr14 import schedule_summary
from tgr18_bounds import durations
from tgr19_game import column, unpack_hits
from tgr20 import references
from tgr21 import DIR, PLAN, scenarios
from tgr21_bounds import at_budget, breakpoint, deviation, first_capacity, joined, profile
from tgr21_plan import build


class Small(unittest.TestCase):
    def check_curve(self,groups,records,d,ref):
        curve = profile(groups,records,d,ref)
        values = []
        for z in product((0,1),repeat=len(d)):
            count = Counter(c for b in groups for c in {k for i,k in b if z[i]})
            u = sum(max(l-count[k],0,count[k]-h) for k,(_,_,_,l,h) in records.items())
            gain = sum(max(z[i]*d[i] for i,k in b)-max(z[i]*ref[i] for i,k in b) for b in groups)
            values.append((u,gain))
        first = None
        for t in range(len(d)+1):
            best = min(x for u,x in values if u<=t)
            actual,hits = at_budget(curve,t)
            self.assertEqual(best,actual)
            self.assertLessEqual(deviation(groups,records,hits),t)
            if best<=0 and first is None:
                first=t
        self.assertEqual(first,breakpoint(curve))

    def test_all_radii(self):
        rng = Random(21)
        for _ in range(100):
            groups,sizes,n = [],Counter(),0
            for j in range(rng.randint(1,4)):
                k = rng.randrange(3)
                size = rng.randint(1,2)
                groups.append([(i,k) for i in range(n,n+size)])
                sizes[k] += 1
                n += size
            rec = {k:(m,0,0,*sorted([rng.randrange(m+1),rng.randrange(m+1)]))
                   for k,m in sizes.items()}
            d,ref = [[rng.randint(1,4) for i in range(n)] for j in range(2)]
            self.check_curve(groups,rec,d,ref)

    def test_mixed_root_guard(self):
        b = [[(0,0),(1,1)]]
        required = {k:(1,0,0,1,1) for k in (0,1)}
        self.check_curve(b,required,[1,1],[3,3])
        self.assertRaises(ValueError,profile,b,required,[4,1],[1,3])

    def test_pooled_relocation(self):
        games = [([[(0,0)]],{0:(2,1,0,1,1)}),([[(1,0)]],{0:(2,1,1,0,0)})]
        self.assertEqual(profile(*joined(games,False),[4,1],[1,4])[0],3)
        self.assertEqual(profile(*joined(games,True),[4,1],[1,4])[0],-3)

    def test_relaxed_capacity(self):
        rng = Random(212)
        for _ in range(80):
            costs = {k:[rng.randrange(1,10) for j in range(3)] for k in range(3)}
            floors = {k:rng.randrange(10) for k in costs}
            cap = sum(floors.values())+rng.randrange(30)
            count = max(sum(t) for t in product(range(4),repeat=3) if
                        sum(max(floors[k],sum(sorted(costs[k])[:t[k]])) for k in costs)<=cap)
            self.assertEqual(count,first_capacity(costs,floors,cap))


class Distillfall(unittest.TestCase):
    def test_locked_plan(self):
        rows,replay,games = references()
        raw = gzip.decompress((DIR/PLAN).read_bytes())
        receipt = json.loads((DIR/"receipt.json").read_text(encoding="utf-8"))
        self.assertEqual(digest(raw),receipt["schedule"])
        plan = json.loads(raw)["waves"]
        self.assertEqual((plan,receipt["design"]),build(rows))
        self.assertEqual([[i for i in w if rows[i].replay] for w in plan],replay)
        summary = schedule_summary(plan,rows)
        self.assertEqual(summary,receipt["summary"])
        self.assertLess(summary["prompt"],min(v for game in games for v in game[3].values()))
        self.assertRaises(ValueError,build,[rows[0]._replace(credit=1)])

    def test_attacks(self):
        rows,_,games = references()
        plan = json.loads(gzip.decompress((DIR/PLAN).read_bytes()))["waves"]
        d = durations(plan,len(rows))
        receipt = json.loads((DIR/"receipt.json").read_text(encoding="utf-8"))
        models = receipt["models"]
        for mode,g,rec in scenarios(games):
            model = models[mode]
            self.assertEqual(model["floor"],dict(pooled=2707,separate=2708,free0=1005,free1=1054)[mode])
            free = {k:(n,0,0,0,n) for k,(n,*_) in rec.items()}
            for key,case in model["cases"].items():
                refs = games[int(key[0])][2]
                name = key[1:]
                for t,cert in case["witnesses"].items():
                    hits = unpack_hits(cert["hits"],len(rows))
                    self.assertEqual(deviation(g,rec,hits),int(t))
                    pay = column({**refs,"schedule":d},g,free,hits,name)
                    self.assertEqual(pay["schedule"],cert["value"])
                if "capacity" in case:
                    cap = case["capacity"]
                    hits = unpack_hits(cap["hits"],len(rows))
                    pay = column({**refs,"ideal":[4]*len(rows)},g,rec,hits,name)
                    self.assertEqual(pay["ideal"],cap["ideal"])
                    self.assertLessEqual(case["value"],cap["upper"])
        self.assertEqual(models["pooled"]["first_nonpositive"],1558)


if __name__ == "__main__":
    unittest.main()
