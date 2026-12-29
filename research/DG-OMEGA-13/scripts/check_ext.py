
import sys, json, pickle
sys.path.insert(0,'C:/Users/patri/work/dg13/tgr13/experiments')
import tgr13_controller as C
from tgr13_ingest import canonical, digest
from collections import Counter, defaultdict
from fractions import Fraction as F
rows0, src = C.inputs()
acct_raw = pickle.load(open('C:/Users/patri/work/dg13/acct_items.pkl','rb'))
from tgr13_controller import Item
acct=tuple(Item(file=a['file'],line=a['line'],uid=a['uid'],root=a['root'],cls=a['cls'],rewrite=a['rewrite'],code=a['code'],skill=a['skill'],family=a['family'],cost=a['cost'],prompt=a['prompt'],bits=a['bits'],ratio=a['ratio'],credit=a['credit'],flags=a['flags']) for a in acct_raw)
rows=rows0+acct
waves=pickle.load(open('C:/Users/patri/work/dg13/waves_ext.pkl','rb'))
C.FLOOR=dict(C.FLOOR); C.FLOOR['accounting']=10000
ok=True
for j,w in enumerate(waves):
    rec_sup=sum(rows[i].cost for i in w)
    rec_rep=sum(rows[i].cost for i in w if rows[i].replay)
    floors={s: sum(rows[i].cost for i in w if rows[i].skill==s) for s in C.FLOOR}
    miss=[(s,v) for s,v in floors.items() if v< C.FLOOR[s]]
    disj = (not j%2) or not (set(waves[j-1])&set(w))
    print('wave',j+1,'sup',rec_sup,'replay',rec_rep,'floormiss',miss[:3],'disjoint_prev',disj,'dup',len(w)-len(set(w)))
    if rec_sup!=512000 or rec_rep!=204800: ok=False
print('OK',ok)
# credited roots trajectory
credits=set(); possible=set(); prior=set()
universe={r.root for r in rows if not r.replay}
for j,w in enumerate(waves):
    credits.update(rows[i].root for i in w if rows[i].credit)
    possible.update(rows[i].root for i in w if not rows[i].replay)
    print('after wave',j+1,'credited',len(credits),'task roots',len(possible))
