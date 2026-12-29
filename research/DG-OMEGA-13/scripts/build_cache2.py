
import json, sys, pickle
sys.path.insert(0,'C:/Users/patri/work/dg13/tgr13/experiments')
from tgr13_controller import plan, FROZEN, inputs
rows, src = inputs()
waves = pickle.load(open('C:/Users/patri/work/dg13/waves.pkl','rb'))
need={}
for wi,w in enumerate(waves):
    for i in w:
        r=rows[i]
        need.setdefault(r.file,{}).setdefault(r.line,[]).append((wi,i))
out=open('C:/Users/patri/work/dg13/cache_rows2.jsonl','w',encoding='utf-8')
base='C:/Recovered_C_projects/Spiral_target/projects/Spiral/tmp/omega13-sources/df/'
files=[f[0] for f in src['files']]
cnt=0
for fi, lines in need.items():
    path=base+files[fi]
    with open(path,encoding='utf-8') as f:
        for ln,line in enumerate(f,1):
            if ln in lines:
                d=json.loads(line)
                d['_file']=fi; d['_line']=ln; d['_uses']=lines[ln]
                out.write(json.dumps(d,ensure_ascii=False)+"\n")
                cnt+=len(lines[ln])
out.close()
print('ok',cnt)
