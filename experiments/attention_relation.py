"""Opaque-state tied attention, support extraction and independent task audit."""
import argparse
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

PERIODS = (5, 7, 11)
NUISANCE = 3
N = sum(PERIODS) * NUISANCE
OPS = 3
WIDTH = 48


def environment(seed):
    states = [(b,p,u) for b,L in enumerate(PERIODS) for p in range(L) for u in range(NUISANCE)]
    enc = np.random.default_rng(seed).permutation(N)
    ids = {s:int(i) for s,i in zip(states,enc)}
    decode = [None]*N
    for s,i in ids.items(): decode[i] = s
    relation = []
    for op in range(OPS):
        rows = []
        for b,p,u in decode:
            L = PERIODS[b]
            ps = [(p+(2 if op == 1 else 1))%L]
            if op == 2 and b == 0 and p == 0: ps.append(2%L)
            rows.append(sorted(ids[b,v,z] for v in ps for z in range(NUISANCE)))
        relation.append(rows)
    q = torch.zeros(OPS,N,N)
    for op,rows in enumerate(relation):
        for i,js in enumerate(rows): q[op,i,js] = 1/len(js)
    return relation,q,decode


class Core(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(N,WIDTH)
        self.mem = nn.Embedding(OPS,2*WIDTH)
        self.anchor = nn.Parameter(torch.randn(1,1,WIDTH)*.1)
        self.attn = nn.MultiheadAttention(WIDTH,4,batch_first=True)
        self.n1,self.n2 = nn.LayerNorm(WIDTH),nn.LayerNorm(WIDTH)
        self.ff = nn.Sequential(nn.Linear(WIDTH,2*WIDTH),nn.GELU(),nn.Linear(2*WIDTH,WIDTH))
        self.read = nn.Linear(WIDTH,N)

    def memory(self,op):
        return torch.cat((self.mem(op).reshape(-1,2,WIDTH),self.anchor.expand(len(op),-1,-1)),1)

    def step(self,h,mem):
        v,_ = self.attn(h[:,None],mem,mem,need_weights=False)
        h = self.n1(h+v[:,0])
        return self.n2(h+self.ff(h))


def train(seed,q,steps):
    torch.manual_seed(seed)
    m = Core(); opt = torch.optim.AdamW(m.parameters(),lr=.002)
    rng = torch.Generator().manual_seed(seed+190)
    for i in range(steps):
        x = torch.randint(N,(96,),generator=rng); op = torch.randint(OPS,(96,),generator=rng)
        h = m.emb(x); y = F.one_hot(x,N).float(); loss = 0.
        for j in range(4):
            if j and i >= steps//3 and i%2: op = torch.randint(OPS,(96,),generator=rng)
            h = m.step(h,m.memory(op)); y = (y[:,None]@q[op]).squeeze(1)
            loss = loss-(y*m.read(h).log_softmax(-1)).sum(-1).mean()/4
        opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(),1.); opt.step()
    return m.eval(),float(loss.detach())


def supports(p,rule):
    if rule.startswith('top'):
        k = int(rule[3:]); return p.argsort(dim=-1,descending=True,stable=True)[:,:k].sort(-1).values.tolist()
    t = float(rule[3:]); return [torch.where(row>=t*row.max())[0].tolist() for row in p]


def compile_relation(rows,labels):
    """Universal reversible quotient and eventual observable minimization."""
    n=len(rows); p=list(range(n))
    def find(x):
        while p[x]!=x: p[x]=p[p[x]]; x=p[x]
        return x
    def union(x,y):
        x,y=find(x),find(y)
        if x==y:return False
        p[max(x,y)]=min(x,y); return True
    for row in rows:
        for z in row: union(row[0],z)
    while True:
        changed=False; fw={};bw={}
        for x,row in enumerate(rows):
            u,v=find(x),find(row[0])
            if u in fw: changed=union(fw[u],v) or changed
            else: fw[u]=v
            if v in bw: changed=union(bw[v],u) or changed
            else: bw[v]=u
        if not changed:break
    def ids(a):
        m={};return [m.setdefault(x,len(m)) for x in a]
    q=ids([find(x) for x in range(n)]); m=max(q)+1; g=[None]*m
    for x,row in enumerate(rows):
        for z in row:
            assert g[q[x]] in (None,q[z]);g[q[x]]=q[z]
    assert sorted(g)==list(range(m))
    C=set(range(n))
    for _ in range(n): C={z for x in C for z in rows[x]}
    v=[None]*m
    for x in C:
        if v[q[x]] not in (None,labels[x]):return None
        v[q[x]]=labels[x]
    assert None not in v
    b=ids(v)
    while True:
        z=ids([(b[i],b[g[i]]) for i in range(m)])
        if z==b:break
        b=z
    G=[None]*(max(b)+1); Y=G.copy()
    for i in range(m):G[b[i]]=b[g[i]];Y[b[i]]=v[i]
    Q=[b[i] for i in q]
    return Q,G,Y


def verify_truth(c,truth,labels):
    # These tasks are recurrent from every state; demand exact observable parity now.
    if c is None:return False
    q,g,y=c
    return sorted(g)==list(range(len(g))) and all(y[q[x]]==labels[x] and all(q[z]==g[q[x]] for z in row) for x,row in enumerate(truth))


@torch.no_grad()
def audit(m,truth,decode):
    labels=[int(p==0) for b,p,u in decode]; label=torch.tensor(labels)
    result=[]
    for op in range(OPS):
        h=m.emb.weight.clone(); mem=m.memory(torch.full((N,),op)); first=m.read(m.step(h,mem)).softmax(-1)
        rules={}
        for rule in ('top1','top3','top6','rel0.25','rel0.5','rel0.75'):
            rows=supports(first,rule); c=compile_relation(rows,labels)
            true_edges=sum(len(a) for a in truth[op]); missing=sum(len(set(a)-set(b)) for a,b in zip(truth[op],rows)); extra=sum(len(set(b)-set(a)) for a,b in zip(truth[op],rows))
            rules[rule]=dict(edges=sum(map(len,rows)),true_edges=true_edges,missing=missing,extra=extra,factor=None if c is None else len(c[1]),verified=verify_truth(c,truth[op],labels))
        S=torch.eye(N,dtype=torch.bool); A=torch.zeros(N,N,dtype=torch.bool)
        for x,row in enumerate(truth[op]): A[x,row]=True
        full={}; transitions=0; old=torch.arange(N)
        for t in range(1,33):
            h=m.step(h,mem); pred=m.read(h).argmax(-1);S=(S.int()@A.int())>0
            transitions+=int((~A[old,pred]).sum());old=pred
            if t in (1,2,4,8,16,32):
                ix=torch.arange(N); allowed=S[ix,pred]
                pos=(S & label.bool()[None,:]).any(1); neg=(S & ~label.bool()[None,:]).any(1)
                uniform=pos != neg
                full[t]=dict(allowed=int(allowed.sum()),unanimous=int(uniform.sum()),observable_correct=int((uniform & (label[pred].bool()==pos)).sum()),total=N)
        result.append(dict(op=op,rules=rules,full=full,invalid_decoded_edges=transitions,decoded_edges=32*N))
    return result


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--steps',type=int,default=480);ap.add_argument('--roots',type=int,default=2);ap.add_argument('--output',required=True);a=ap.parse_args();torch.set_num_threads(2)
    rows=[]
    for seed in range(5900,5900+a.roots):
        truth,q,decode=environment(seed);m,loss=train(seed,q,a.steps)
        r=dict(seed=seed,parameters=sum(p.numel() for p in m.parameters()),loss=loss,audit=audit(m,truth,decode));rows.append(r);print(seed,loss,[(x['op'],x['rules']['rel0.5'],x['full'][32]) for x in r['audit']],flush=True)
    with open(a.output,'w') as f:json.dump(dict(torch=torch.__version__,config=vars(a),periods=PERIODS,rows=rows),f,indent=2)

if __name__=='__main__':main()
