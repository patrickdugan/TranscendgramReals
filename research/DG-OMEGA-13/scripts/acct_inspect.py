
import sys, pickle
sys.path.insert(0,'C:/Users/patri/work/dg13/tgr13/experiments')
import tgr13_controller as C
rows0,src=C.inputs()
acct_raw=pickle.load(open('C:/Users/patri/work/dg13/acct_items.pkl','rb'))
from tgr13_controller import Item
acct=tuple(Item(file=a['file'],line=a['line'],uid=a['uid'],root=a['root'],cls=a['cls'],rewrite=a['rewrite'],code=a['code'],skill=a['skill'],family=a['family'],cost=a['cost'],prompt=a['prompt'],bits=a['bits'],ratio=a['ratio'],credit=a['credit'],flags=a['flags']) for a in acct_raw)
rows=rows0+acct
waves=pickle.load(open('C:/Users/patri/work/dg13/waves_ext.pkl','rb'))
for j,w in enumerate(waves):
    a=[i for i in w if rows[i].skill=='accounting']
    roots=[rows[i].root for i in a]
    print('wave',j+1,'acct rows',len(a),'sup',sum(rows[i].cost for i in a),'unique roots',len(set(roots)))
allac=[i for w in waves for i in w if rows[i].skill=='accounting']
print('total acct uses',len(allac),'unique items',len({rows[i].uid for i in allac}))
from collections import Counter
c=Counter(rows[i].uid for i in allac)
print('max repeats', c.most_common(3))
