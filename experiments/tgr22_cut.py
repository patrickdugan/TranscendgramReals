"""Integer verification of both the continuous and branch certificates."""
from omega_bounds import require

SCALE=10**12
TREE_SCALE=10**15


def upper(rows,bounds,dual,scale):
    """Exact weak-duality certificate. Use column boxes to absorb every residual."""
    residual=[0]*len(bounds)
    residual[0]=scale
    value=0
    for i,w in dual:
        if not 0<=i<len(rows) or type(w) is not int or w<0:
            raise ValueError("invalid multiplier")
        a,rhs=rows[i]
        value+=w*rhs
        for j,c in a.items():residual[j]-=w*c
    return value+sum(r*b[int(r>0)] for r,b in zip(residual,bounds))


def verify_tree(m,proof):
    """Check every multiplier and require the precise state of the DP leaf."""
    require(not proof["cuts"],"unexpected cuts")
    bounds=m.bounds.copy()
    marker=[]
    def walk(node):
        if node==["dp"]:
            required=[(('threshold','lmcb_rule_switching',3,'c5d335bccbfe7fe2',2),0),
                      (('threshold','uncertainty_bench',3,'62fb93e8ce4a9127',1),1),
                      (('flag',0),1)]
            for name,v in required:
                require(bounds[m.names.index(name)]==(v,v),"wrong residual branch")
            marker.append(1)
            return 3663*TREE_SCALE
        if len(node)==1:
            return upper(m.constraints,bounds,node[0],TREE_SCALE)
        i,t,left,right=node
        lo,hi=bounds[i]
        if type(t) is not int or not lo<=t<hi:
            raise ValueError("invalid split")
        bounds[i]=(lo,t)
        a=walk(left)
        bounds[i]=(t+1,hi)
        b=walk(right)
        bounds[i]=(lo,hi)
        return max(a,b)
    result=walk(proof["tree"])
    require(len(marker)==1,"missing residual branch")
    return result
