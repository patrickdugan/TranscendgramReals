
import json,sys,pickle
sys.path.insert(0,'C:/Users/patri/work/dg13/tgr13/experiments')
from tgr13_controller import inputs
rows,src=inputs()
base='C:/Recovered_C_projects/Spiral_target/projects/Spiral/tmp/omega13-sources/df/'
files=[f[0] for f in src['files']]
out=open('C:/Users/patri/work/dg13/allrows.jsonl','w',encoding='utf-8')
need={}
for i,r in enumerate(rows):
    need.setdefault(r.file,{})[r.line]=i
cnt=0
for fi,d in need.items():
    path=base+files[fi]
    with open(path,encoding='utf-8') as f:
        for ln,line in enumerate(f,1):
            if ln in d:
                j=json.loads(line); j['_i']=d[ln]; j['_f']=fi; j['_l']=ln
                out.write(json.dumps(j,ensure_ascii=False)+'\n'); cnt+=1
out.close(); print('all',cnt)
