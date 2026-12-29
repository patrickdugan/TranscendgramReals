
import sys, json, gzip, hashlib
sys.path.insert(0,'C:/Users/patri/work/dg13/tgr13/experiments')
from tgr13_controller import (ARMS, CAP, FLOOR, FROZEN, PLAN, SOURCES, coverage_interval,
                              inputs, masses, measurements, plan as _plan, priority, allocate, exact_tail)
from tgr13_ingest import DIR, canonical, digest, key
from collections import Counter, defaultdict
from fractions import Fraction as F

rows0, src = inputs()
# accounting rows
docs=[json.loads(l) for l in open('C:/Users/patri/work/dg13/inky_docs.jsonl',encoding='utf-8')]
import json as _jj
_pt=_jj.load(open('C:/Users/patri/work/dg13/acct_prompt_tokens.json'))
def c16(x): return digest(canonical(x))[:16]
acct=[]
for i,d in enumerate(docs):
    fam=d['family']
    domain='annot:'+fam
    prim=[f"fam={fam}", f"mode={d['mode']}", f"src={d['trace_source']}"]
    uid=digest(canonical(dict(domain=domain,primitives=prim)))[:16]
    cls=uid
    # class_id per ingest describe convention
    cls2=c16(dict(cls='acctfam:'+fam,domain=domain,p=[f'fam={fam}']))
    rid=key(d['root_id'])
    rew=digest(canonical(dict(r=d['root_id'],m=d['mode'],c=d.get('closing'))))[:24]
    code=digest(canonical(dict(cls=cls2,d=domain,p=prim)))[:24]
    acct.append(dict(file=12,line=i+1,uid='inky:'+d['root_id']+':'+d['mode']+':'+str(i),root=rid,cls=cls2,rewrite=rew,code=code,
                     skill='accounting',family=fam,cost=d['n_sup'],prompt=_pt[i],bits=0,ratio=0,credit=None,flags=0))
import pickle
pickle.dump(acct, open('C:/Users/patri/work/dg13/acct_items.pkl','wb'))
print('acct items', len(acct), 'sup', sum(a['cost'] for a in acct))
