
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
FLOOR=C.FLOOR
def summary(indices,universe):
    batch=[rows[i] for i in indices]
    known={r.root for r in batch if r.credit}; possible={r.root for r in batch if not r.replay}
    budgets=Counter()
    for r in batch: budgets[r.skill]+=r.cost
    return dict(rows=len(indices),items=len(set(indices)),sup=sum(budgets.values()),
                prompt=sum(r.prompt for r in batch),by_skill=dict(budgets),
                replay=sum(r.cost for r in batch if r.replay),classes=len({r.cls for r in batch}),
                roots=len({r.root for r in batch}),rewrites=len({r.rewrite for r in batch}),
                unique_task_roots=len(possible),credited_roots=len(known),
                ordered_indices_sha256=digest(canonical(indices)))
universe={r.root for r in rows if not r.replay}
reports=[];prior=set();credits=set();poss=set();classes=set()
for j,slate in enumerate(waves):
    rec=summary(slate,universe)
    roots={rows[i].root for i in slate}
    rec.update(wave=j+1,new_roots=len(roots-prior)); prior|=roots
    credits.update(rows[i].root for i in slate if rows[i].credit)
    poss.update(rows[i].root for i in slate if not rows[i].replay)
    classes.update(rows[i].cls for i in slate)
    rec['cumulative']=dict(roots=len(prior),classes=len(classes),credited_roots=len(credits),task_roots=len(poss))
    reports.append(rec)
tot=summary(sum(waves,[]),universe)
avg=[sum(r['cumulative']['credited_roots'] for r in reports)/4]
doc=dict(schema='DG-OMEGA-13.curriculum.v2',status='staged_ready_to_run',
         bank='a91e65f0f2e017a5196d2a068734159d4a43986e',
         handoff='c53832c5fd553580ff6a0a68bf268f4d58357a49',
         sources_sha256='f23dd77e3af81cf2620dd1eb86a4ef8b6185ac78a2d214750fdb63d4f83d255b',
         support_sha256=src['support_sha256'],
         source_revision=src['revision'],
         order='zero-based indices into support.jsonl.gz; accounting rows continue at 14606..15836 keyed research/DG-OMEGA-13/accounting_items.json',
         policy='frozen_deficit_accounting',
         conditional_propensity=dict(selected=1,omitted=0,historical_logging_propensity=None,inverse_propensity_supported=False),
         per_wave_min_supervised=dict(FLOOR),
         exposures=dict(waves=reports,total=tot,mean_credited_roots=avg[0]),
         prefix_sha256=[digest(canonical(sum(waves[:j],[]))) for j in range(1,5)],
         dev_passes_trials={'accounting':[0,8],'distill_bench':[5,16],'lmcb_rule_switching':[12,16],'mrmb_superseded_scope':[5,18],'terminal_bash':[5,14],'terminal_bash/data_processing':[0,4],'terminal_bash/debugging':[0,2],'terminal_bash/file_transform':[3,4],'terminal_bash/workflow_repair':[2,4]},
         updates=[],neural_success_interval=[0,1],future_counterfactual_outcome=None,
         waves=[[int(i) for i in w] for w in waves],
         accounting=dict(source='ACCOUNT-INKY-01',commit='4b0d31a0a54115c92114a88b01d236a502aa4313',floor_per_wave=10000,sup_total=296456,rows=1139))
json.dump(doc,open('C:/Users/patri/work/dg13/curriculum.v2.json','w'),indent=1)
print('written', tot['sup'], tot['replay'])
print([r['cumulative']['credited_roots'] for r in reports])
