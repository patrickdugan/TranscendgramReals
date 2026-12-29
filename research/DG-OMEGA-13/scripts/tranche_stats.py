
import sys, json, pickle
sys.path.insert(0,'C:/Users/patri/work/dg13/tgr13/experiments')
import tgr13_controller as C
from tgr13_ingest import DIR, canonical, digest, key
from collections import Counter, defaultdict
from fractions import Fraction as F
rows0,src=C.inputs()
acct_raw=pickle.load(open('C:/Users/patri/work/dg13/acct_items.pkl','rb'))
from tgr13_controller import Item
acct=tuple(Item(file=a['file'],line=a['line'],uid=a['uid'],root=a['root'],cls=a['cls'],rewrite=a['rewrite'],code=a['code'],skill=a['skill'],family=a['family'],cost=a['cost'],prompt=a['prompt'],bits=a['bits'],ratio=a['ratio'],credit=a['credit'],flags=a['flags']) for a in acct_raw)
rows=rows0+acct
waves=pickle.load(open('C:/Users/patri/work/dg13/waves_ext.pkl','rb'))
C.FLOOR=dict(C.FLOOR); C.FLOOR['accounting']=10000
def summary(indices, universe):
    batch=[rows[i] for i in indices]
    known={r.root for r in batch if r.credit}
    possible={r.root for r in batch if not r.replay}
    assert known<=possible<=universe
    classes={r.cls for r in batch}
    budgets=Counter()
    for r in batch: budgets[r.skill]+=r.cost
    return dict(rows=len(indices), items=len(set(indices)), sup=sum(budgets.values()),
                prompt=sum(r.prompt for r in batch), by_skill=dict(budgets),
                replay=sum(r.cost for r in batch if r.replay), classes=len(classes),
                roots=len({r.root for r in batch}), rewrites=len({r.rewrite for r in batch}),
                unique_task_roots=len(possible), credited_roots=len(known))
universe={r.root for r in rows if not r.replay}
reports=[]
prior=set(); credits=set(); poss=set(); classes=set()
for j,slate in enumerate(waves):
    rec=summary(slate, universe)
    assert rec['sup']==512000 and rec['replay']==204800
    roots={rows[i].root for i in slate}
    rec.update(wave=j+1, new_roots=len(roots-prior))
    prior|=roots
    credits.update(rows[i].root for i in slate if rows[i].credit)
    poss.update(rows[i].root for i in slate if not rows[i].replay)
    classes.update(rows[i].cls for i in slate)
    rec['cumulative']=dict(roots=len(prior), classes=len(classes), credited_roots=len(credits), task_roots=len(poss))
    reports.append(rec)
tot=summary(sum(waves,[]), universe)
print(json.dumps(tot, indent=0)[:1200])
json.dump(dict(waves=[ [int(i) for i in w] for w in waves], reports=reports, total=tot), open('C:/Users/patri/work/dg13/tranche_stats.json','w'))
