"""Exhaustive checks and verification of the exported schedules and label witnesses."""
from collections import Counter
import gzip
from itertools import permutations, product
import json
from random import Random
import unittest

from tgr13_ingest import digest
from tgr14 import schedule_summary
from tgr18_bounds import durations
from tgr19_game import REFS, column, unpack_hits
from tgr20 import DIR, PLANS, paired, references
from tgr20_bounds import exact, ideal, unrestricted
from tgr20_schedule import assign

Z,L = REFS


def brute(groups,records,d,ref):
    costs = []
    for z in product((0,1),repeat=len(d)):
        counts = Counter(k for b in groups for k in {k for i,k in b if z[i]})
        if all(l<=counts[k]<=h for k,(_,_,_,l,h) in records.items()):
            costs.append(sum(max(z[i]*d[i] for i,k in b)-max(z[i]*ref[i] for i,k in b)
                             for b in groups))
    return min(costs)


class Small(unittest.TestCase):
    def test_exact_and_unrestricted(self):
        rng = Random(20)
        for _ in range(100):
            groups,n,sizes = [],0,Counter()
            for j in range(rng.randint(1,4)):
                b = []
                for t in range(rng.randint(1,2)):
                    b.append((n,rng.randrange(3)))
                    n += 1
                sizes.update({k for i,k in b})
                groups.append(b)
            rec = {k:(m,0,0,*sorted([rng.randrange(m+1),rng.randrange(m+1)]))
                   for k,m in sizes.items()}
            free = {k:(m,0,0,0,m) for k,m in sizes.items()}
            d,a,b = [[rng.randint(1,4) for i in range(n)] for j in range(3)]
            refs = {Z:a,L:b}
            out = exact(groups,rec,refs,d)
            for k,ref in refs.items():
                self.assertEqual(out[k]["value"],brute(groups,rec,d,ref))
                self.assertEqual(unrestricted(groups,d,ref),brute(groups,free,d,ref))

    def test_threshold(self):
        groups = [[(0,0),(1,0)],[(2,0)],[(3,0)],[(4,1)]]
        refs = {Z:[3,1,2,1,3],L:[2,2,1,3,2]}
        for lo in range(4):
            rec = {0:(3,0,0,lo,3),1:(1,0,0,0,1)}
            target,caps = ideal(groups,rec,refs)
            for k,ref in refs.items():
                self.assertEqual(brute(groups,rec,target,ref),caps[k]["value"])
                self.assertEqual(brute(groups,rec,[4]*5,ref),caps[k]["value"])

    def test_joint_root_and_infeasible_witness(self):
        g = [[(0,0),(1,1)]]
        rec = {0:(1,0,0,1,1),1:(1,0,0,1,1)}
        refs = {Z:[4,1],L:[2,4]}
        target,caps = ideal(g,rec,refs)
        self.assertEqual(target,[4,4])
        self.assertEqual(caps[Z]["value"],0)
        self.assertRaises(ValueError,ideal,g,rec,{Z:[3,1],L:[2,4]})

    def test_schedule_gap(self):
        # Four unit jobs, one slot per wave. No plan can match both first jobs.
        g = [[(i,0)] for i in range(4)]
        rec = {0:(4,0,0,0,4)}
        refs = {Z:[4,3,2,1],L:[3,4,2,1]}
        target,caps = ideal(g,rec,refs)
        self.assertEqual(caps[L]["value"],0)
        plans = list(permutations(range(1,5)))
        self.assertEqual(max(min(brute(g,rec,d,r) for r in refs.values()) for d in plans),-1)
        self.assertFalse(any(all(x>=y for x,y in zip(d,target)) for d in plans))

    def test_paired_completions(self):
        from types import SimpleNamespace
        rows = [SimpleNamespace(credit=v) for v in (None,None,1,0)]
        g = [[(i,0) for i in range(4)]]
        for d in permutations(range(1,5)):
            ref = [2,4,1,3]
            costs = [max(d[i]*z[i] for i in range(4))-max(ref[i]*z[i] for i in range(4))
                     for z in ((x,y,1,0) for x,y in product((0,1),repeat=2))]
            self.assertEqual(paired(g,rows,d,ref),dict(known=costs[0],low=min(costs),high=max(costs)))


class Distillfall(unittest.TestCase):
    def test_export(self):
        rows,replay,games = references()
        rec = json.loads((DIR/"receipt.json").read_text(encoding="utf-8"))
        data = gzip.decompress((DIR/PLANS).read_bytes())
        self.assertEqual(digest(data),rec["schedules"])
        plans = json.loads(data)["waves"]
        n = len(rows)
        zero = [0]*n
        self.assertEqual(assign(rows,zero,[zero],replay),plans["cost"])
        self.assertRaises(ValueError,assign,[rows[0]._replace(credit=1)],zero,[zero],replay)
        for f,(groups,records,refs,_,conflict) in enumerate(games):
            entry = rec["folds"][f]
            target,caps = ideal(groups,records,refs)
            self.assertEqual(caps,entry["caps"])
            self.assertEqual(entry["direct"]["value"],[2748,2709][f])
            self.assertEqual(entry["cost"]["value"],[612,577][f])
            for name,idx in (("direct",str(f)),("cost","cost")):
                waves = plans[idx]
                self.assertEqual(schedule_summary(waves,rows),entry[name]["summary"])
                self.assertEqual([[i for i in a if rows[i].replay] for a in waves],replay)
                d = durations(waves,n)
                if name=="direct":
                    self.assertTrue(all(x>=y for x,y in zip(d,target)))
                    for x in conflict:
                        self.assertGreaterEqual(d[x["index"]],max(x["linear"],x["zeta"]))
                for r in REFS:
                    comp = entry[name]["comparison"][r]
                    for report,vec in ((comp,d),(caps[r],[4]*n)):
                        z = unpack_hits(report["hits"],n)
                        pay = column({**refs,"test":vec},groups,records,z,r)
                        self.assertEqual(pay["test"],report["value"])
                    if name=="direct":
                        self.assertEqual(comp["value"],caps[r]["value"])
                        self.assertLess(comp["prompt_delta"],0)
                        self.assertGreater(comp["full_floor"],0)


if __name__ == "__main__":
    unittest.main()
