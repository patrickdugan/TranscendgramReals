
import sys, json, pickle, gzip
import numpy as np
sys.path.insert(0,'C:/Users/patri/work/dg13/tgr13/experiments')
import tgr13_controller as C
rows0,src=C.inputs()
acct_raw=pickle.load(open('C:/Users/patri/work/dg13/acct_items.pkl','rb'))
from tgr13_controller import Item
acct=tuple(Item(file=a['file'],line=a['line'],uid=a['uid'],root=a['root'],cls=a['cls'],rewrite=a['rewrite'],code=a['code'],skill=a['skill'],family=a['family'],cost=a['cost'],prompt=a['prompt'],bits=a['bits'],ratio=a['ratio'],credit=a['credit'],flags=a['flags']) for a in acct_raw)
rows=rows0+acct
waves=pickle.load(open('C:/Users/patri/work/dg13/waves_ext.pkl','rb'))
w2best=pickle.load(open('C:/Users/patri/work/dg13/w2best.pkl','rb'))
allrows=[json.loads(l) for l in open('C:/Users/patri/work/dg13/allrows.jsonl',encoding='utf-8')]
supby={x['_i']:x for x in allrows}
docs=[json.loads(l) for l in open('C:/Users/patri/work/dg13/inky_docs.jsonl',encoding='utf-8')]
acctmap={a.uid:i for i,a in enumerate(acct)}
SEQ=8192
uses=[]
for wi,w in enumerate(waves):
    for i in w: uses.append((wi,i,rows[i]))
packs=[]; meta=[]; ledger=[]
cur=[]; curlanes={}
import re as _re
def emit(final):
    global cur,curlanes
    if not cur: return
    pad=SEQ-sum(len(doc[0]) for doc in cur)
    ids=[t for doc in cur for t in doc[0]]+[0]*pad
    msk=[t for doc in cur for t in doc[1]]+[0]*pad
    packs.append((ids,msk))
    meta.append(dict(lanes_sup=dict(curlanes)))
    cur=[];curlanes={}
for wi,i,r in uses:
    if r.skill=='accounting':
        d=docs[acctmap[r.uid]]
        ids=d['ids'];mask=d['mask'];lane='accounting:'+d['family'];rawroot=d['root_id'];rep=0;think=False;charged=r.cost
        assert sum(mask)==charged
    else:
        w1=supby[i]; w2=w2best[w1['item_id']]
        ids=w2['input_ids'];mask=w2['loss_mask'];lane=str(w2.get('lane') or r.skill);rawroot=w1['root_id']
        rep=1 if (w2['is_replay'] in (True,'True',1)) else 0
        charged=r.cost
        assert w2['n_sup']==charged and sum(mask)==charged,(r.uid,charged)
        think=bool(_re.search(r'</?think>', (w1.get('user') or '')+(w1.get('assistant') or ''), _re.I))
    doclen=len(ids)
    if cur and sum(len(x[0]) for x in cur)+doclen>SEQ:
        emit(False)
    cur.append((ids,mask))
    curlanes[lane]=curlanes.get(lane,0)+charged
    ledger.append(dict(lane=lane,root_id=rawroot,n_sup=charged,rep=rep,think=think))
emit(True)
arr=np.array([p[0] for p in packs],dtype=np.uint16)
msk=np.array([p[1] for p in packs],dtype=np.uint8)
print('packs',arr.shape)
np.save('C:/Users/patri/work/dg13/pack_input_ids.npy',arr)
np.save('C:/Users/patri/work/dg13/pack_loss_mask.npy',msk)
json.dump(meta,open('C:/Users/patri/work/dg13/pack_bin_meta.json','w'))
with gzip.open('C:/Users/patri/work/dg13/consumed.jsonl.gz','wt') as f:
    for rr in ledger: f.write(json.dumps(rr)+"\n")
print('uses',len(uses))
print('sup raw',int(msk.sum()),'shifted',int((msk[:,1:]>0).sum()),'pad',int((arr==0).sum()))
tot=sum(sum(p['lanes_sup'].values()) for p in meta)
print('meta total',tot)
