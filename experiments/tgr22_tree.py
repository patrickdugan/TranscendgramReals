from tgr22_lp import *
from tgr22_cut import mir,upper,SCALE,verify_tree
import gzip,sys
from time import perf_counter
from fractions import Fraction
import json

def separate(h,m,rows,sol):
    basic=h.getBasicVariables()[1]
    flip={j for j,x in enumerate(sol) if x*2>sum(m.bounds[j])}
    out=[]
    for r,j in enumerate(basic):
        if j<0 or abs(sol[j]-round(sol[j]))<1e-5:continue
        _,vec,count,idx=h.getBasisInverseRowSparse(r)
        if count>1800:continue
        sel={int(i):float(vec[i]) for i in idx[:count] if abs(vec[i])>1.e-9}
        opts=Counter(Fraction(abs(x)).limit_denominator(1500).denominator for x in sel.values())
        if not opts:continue
        ds=[d for d,_ in opts.most_common(3) if d>1]
        if len(sel)<120:
            ds+= [2,3,4,5,10,100,1000]
        best=.00001
        cur=None
        for D in set(ds):
            weights={i:round(D*x)%D for i,x in sel.items() if round(D*x)%D}
            if not weights:continue
            cut=mir(rows,m.bounds,weights,D,flip)
            if not cut:continue
            a,b=cut
            if len(a)>1800 or max(map(abs,a.values()))>100000:continue
            gap=sum(x*sol[i] for i,x in a.items())-b
            eff=gap/(sum(x*x for x in a.values())**.5)
            if eff>best:
                best=eff
                used={i for r0 in weights for i in rows[r0][0]}
                cur=(a,b,[list(weights.items()),D,sorted(flip&used)])
        if cur:out.append(cur)
    return out


def generate(target,output):
    import highspy as hp
    t=perf_counter()
    data=instance()
    m=model(data)
    strengthen(m,data)
    h=m.solve()
    rows=list(m.constraints)
    bounds=m.bounds.copy()
    cuts=[]
    nodes=0
    def branch(path):
        nonlocal nodes
        nodes+=1
        h.run()
        for round_id in range(4):
            if h.getModelStatus()!=hp.HighsModelStatus.kOptimal:
                raise ValueError("LP failure")
            p=h.getSolution()
            sol=p.col_value
            if sol[0]<target+1-1.e-7:
                dual=[(i,round(SCALE*d)) for i,d in enumerate(p.row_dual) if d>0 and round(SCALE*d)]
                cap=upper(rows,bounds,dual,SCALE)
                if cap<(target+1)*SCALE:
                    print('leaf',path,round(cap/SCALE,6),nodes,len(cuts),round(perf_counter()-t,1),flush=True)
                    return [dual]
            if round_id==3 or len(cuts)>850:break
            found=separate(h,m,rows,sol)
            if not found:break
            for a,b,item in found:
                cuts.append(item)
                rows.append((a,b))
                h.addRow(-float('inf'),b,len(a),list(a),list(a.values()))
            h.run()
        cand=[]
        for i,x in enumerate(sol):
            dist=abs(x-round(x))
            if i and dist>1.e-5:
                s=m.names[i]
                weight=data[3][s[3]][0]*1000 if s[0]=='threshold' else (1 if s[0]=='item' else .2)
                cand.append((weight*dist,i))
        if not cand or len(path)>35 or nodes>220:
            json.dump(sol,open('../omega22-tools/open.json','w'))
            raise ValueError("unclosed node")
        i=max(cand)[1]
        t0=int(sol[i])
        print('split',path,round(sol[0],5),i,m.names[i],round(sol[i],4),len(cuts),flush=True)
        pair=[]
        lo,hi=bounds[i]
        for bit,bb in enumerate([(lo,t0),(t0+1,hi)]):
            bounds[i]=bb
            h.changeColBounds(i,*bb)
            pair.append(branch(path+str(bit)))
        bounds[i]=(lo,hi)
        h.changeColBounds(i,lo,hi)
        return [i,t0,*pair]
    tree=branch('')
    proof=dict(cuts=cuts,tree=tree)
    print('verified',verify_tree(m,proof),len(cuts),nodes)
    with gzip.open(output,'wt') as f: json.dump(proof,f,separators=(',',':'))

if __name__=='__main__':generate(int(sys.argv[1]),sys.argv[2])
