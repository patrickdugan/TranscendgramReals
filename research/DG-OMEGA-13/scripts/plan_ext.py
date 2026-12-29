
import sys, json, pickle
sys.path.insert(0,'C:/Users/patri/work/dg13/tgr13/experiments')
import tgr13_controller as C
from tgr13_ingest import DIR, canonical, digest, key
from collections import Counter, defaultdict
from fractions import Fraction as F

rows0, src = C.inputs()
acct_raw = pickle.load(open('C:/Users/patri/work/dg13/acct_items.pkl','rb'))
from tgr13_controller import Item
acct = tuple(Item(file=a['file'],line=a['line'],uid=a['uid'],root=a['root'],cls=a['cls'],rewrite=a['rewrite'],
                  code=a['code'],skill=a['skill'],family=a['family'],cost=a['cost'],prompt=a['prompt'],
                  bits=a['bits'],ratio=a['ratio'],credit=a['credit'],flags=a['flags']) for a in acct_raw)
rows = rows0 + acct
print('pool rows', len(rows), 'skills', sorted({r.skill for r in rows}))

ACCT_FLOOR = 10000
C.FLOOR = dict(C.FLOOR); C.FLOOR['accounting']=ACCT_FLOOR
C.SKILLS = dict(C.SKILLS); C.SKILLS['account_inky_dev_8']='accounting'
print('floor accounting', C.FLOOR['accounting'])

def measurements_meta(meta, updates=()):
    stats = defaultdict(lambda: [0,0])
    seen=set(meta['exclusions'])
    SK=C.SKILLS
    for panel, rws in meta['dev'].items():
        for root, family, passed in rws:
            skill = SK[panel]
            for label in ([skill, skill+'/'+family] if skill=='terminal_bash' else [skill]):
                stats[label][0]+=passed; stats[label][1]+=1
    return dict(stats)
stats = measurements_meta(src['evidence'])
print('accounting stats', stats.get('accounting'))

# frozen order over extended pool
_orig=C.robust_rank
def _rr():
    from collections import defaultdict as _dd
    from fractions import Fraction as _F
    base=_orig()
    return _dd(lambda: _F(0), base)
C.robust_rank=_rr
fixed = C.priority(rows, range(len(rows)), C.PLAN, stats, [])
waves=[]
history=[]
parent=src['evidence']['adapter']
for t in range(4):
    exclude = set(waves[-1]) if t%2 else set()
    eligible=[i for i in range(len(rows)) if i not in exclude]
    order=[i for i in fixed if i not in exclude]
    if t>=2:
        exposed=set(history)
        order.sort(key=lambda i: i in exposed)
    slate = C.allocate(rows, order, not t%2)
    waves.append(slate)
    history.extend(slate)
tot=sum(rows[i].cost for w in waves for i in w)
rep=sum(rows[i].cost for w in waves for i in w if rows[i].replay)
print('total sup',tot,'replay',rep, 'waves', [len(w) for w in waves])
bys=Counter()
for w in waves:
    for i in w: bys[rows[i].skill]+=rows[i].cost
print('accounting sup', bys.get('accounting'))
for k in sorted(bys): print(' ',k,bys[k])
pickle.dump(waves, open('C:/Users/patri/work/dg13/waves_ext.pkl','wb'))
