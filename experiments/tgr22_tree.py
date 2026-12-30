"""Optional CPU proof generation with HiGHS. The verifier needs no solver."""
import gzip
import json
from pathlib import Path
import sys

from tgr22_cut import upper, verify_tree, TREE_SCALE, SCALE
from tgr22_lp import instance, model
from tgr22_project import collect, agonist, project


def multipliers(values,scale):
    return [(i,round(scale*d)) for i,d in enumerate(values) if d>0 and round(scale*d)]


def generate(folder):
    import highspy as hp
    data=instance()
    relaxation=model(data,"lottery")
    lottery=multipliers(relaxation.solve().getSolution().row_dual,SCALE)
    m=project(data,collect(data),agonist(data))
    h=m.solve()
    bounds=m.bounds.copy()

    def branch(path):
        if path=="011":
            return ["dp"]
        h.run()
        if h.getModelStatus()==hp.HighsModelStatus.kInfeasible:
            dual=[(i,round(-TREE_SCALE*x*10**8)) for i,x in enumerate(h.getDualRay()[2]) if x<0]
        elif h.getModelStatus()==hp.HighsModelStatus.kOptimal:
            p=h.getSolution()
            dual=multipliers(p.row_dual,TREE_SCALE)
        else:
            raise ValueError("LP failure")
        if upper(m.constraints,bounds,dual,TREE_SCALE)<3664*TREE_SCALE:
            return [dual]
        if h.getModelStatus()!=hp.HighsModelStatus.kOptimal or len(path)>50:
            raise ValueError("unclosed branch")
        sol=p.col_value
        # Fixed order for the pinned project() matrix.
        i={"":852,"0":2173,"01":13409}.get(path)
        if i is None:
            i=next((j for j in (844,1736,2173,2074,13409,840,848)
                    if bounds[j]==(0,1)),None)
        if i is None:
            def priority(j):
                name=m.names[j]
                weight={"common":80000,"flag":8000,"west":50000,"item":1}.get(name[0],.2)
                if name[0]=="block":
                    weight=9500 if name[1]=="lmcb_rule_switching" else 1700
                if name[0]=="threshold":
                    weight=min(80,data[3][name[3]][0])*200
                return weight*abs(sol[j]-round(sol[j])),j
            i=max((j for j in range(1,len(sol)) if abs(sol[j]-round(sol[j]))>1.e-5),
                  key=priority)
        lo,hi=bounds[i]
        t=min(hi-1,int(sol[i]//1))
        pair=[]
        for bit,bb in enumerate(((lo,t),(t+1,hi))):
            bounds[i]=bb
            h.changeColBounds(i,*bb)
            pair.append(branch(path+str(bit)))
        bounds[i]=(lo,hi)
        h.changeColBounds(i,lo,hi)
        return [i,t,*pair]
    proof=dict(cuts=[],tree=branch(""))
    assert verify_tree(m,proof)<3664*TREE_SCALE
    folder.mkdir(parents=True,exist_ok=True)
    for name,cert in (("proof",proof),("lottery",lottery)):
        raw=json.dumps(cert,separators=(",",":")).encode()
        (folder/(name+".json.gz")).write_bytes(gzip.compress(raw,mtime=0))


if __name__=="__main__":
    generate(Path(sys.argv[1]))
