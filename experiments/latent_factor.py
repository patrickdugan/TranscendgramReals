"""Learn an opaque-state instruction interpreter and audit finite abstractions."""
import argparse, json
from itertools import product
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

N, OPS, L = 16, 8, 4
HORIZONS = (1, 2, 4, 8, 16, 32)


def primitives(seed):
    rng = np.random.default_rng(seed)
    enc = rng.permutation(N)
    fs = [lambda p,n: ((p+1)%4,n), lambda p,n: ((p+2)%4,n),
          lambda p,n: (p,(n+1)%4), lambda p,n: (p,n^(2 if p%2 else 0)),
          lambda p,n: (n,p), lambda p,n: (p,0),
          lambda p,n: (p,n%2), lambda p,n: (p%2,n)]
    table = np.empty((OPS,N),dtype=np.int64)
    for k,f in enumerate(fs):
        for x in range(N):
            a,b=f(*divmod(x,4)); table[k,enc[x]]=enc[4*a+b]
    obs=np.empty(N,dtype=np.int64)
    for x in range(N): obs[enc[x]]=x//4%2
    return torch.tensor(table), obs.tolist()


def pools(seed):
    rng=np.random.default_rng(seed+20); out={}
    for family in ('rev','mixed'):
        a=[x for x in product(range(OPS),repeat=L) if (max(x)<5)==(family=='rev')]
        rng.shuffle(a)
        for name,start,stop in [('train',0,350),('dev',350,400),('test',400,600)]:
            out[family,name]=torch.tensor(a[start:stop])
    assert len({tuple(x) for a in out.values() for x in a.tolist()})==sum(len(a) for a in out.values())
    return out


class Core(nn.Module):
    def __init__(self,d=48):
        super().__init__(); self.emb=nn.Embedding(N,d); self.op=nn.Embedding(OPS,d)
        self.net=nn.Sequential(nn.Linear(2*d,2*d),nn.GELU(),nn.Linear(2*d,d),nn.LayerNorm(d))
        self.read=nn.Linear(d,N)
    def step(self,h,op): return self.net(torch.cat((h,self.op(op)),dim=-1))


def train(seed,table,words,steps):
    torch.manual_seed(seed); m=Core(); opt=torch.optim.AdamW(m.parameters(),lr=.003)
    gen=torch.Generator().manual_seed(seed+101)
    for s in range(steps):
        w=words[torch.randint(len(words),(128,),generator=gen)]
        x=torch.randint(N,(128,),generator=gen); h=m.emb(x); loss=0.
        for i in range(2*L):
            o=w[:,i%L]; h=m.step(h,o); x=table[o,x]; loss=loss+F.cross_entropy(m.read(h),x)/(2*L)
        opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(),1.); opt.step()
    return m.eval(),float(loss.detach())


def mapping(w,table):
    x=torch.arange(N).expand(len(w),-1)
    for o in w.T: x=table[o[:,None],x]
    return x


def power(f,k):
    x=list(range(len(f))); f=list(f)
    while k:
        if k&1: x=[f[v] for v in x]
        k//=2
        if k: f=[f[v] for v in f]
    return x


def factor(f,a):
    n=len(f); fn=power(f,n); C=sorted(set(fn)); inv={f[x]:x for x in C}
    assert len(inv)==len(C) and set(inv)==set(C)
    r=fn[:]
    for _ in range(n): r=[inv[v] for v in r]
    assert all(r[f[x]]==f[r[x]] for x in range(n)) and all(r[c]==c for c in C)
    def ids(keys):
        d={}; return [d.setdefault(k,len(d)) for k in keys]
    b=dict(zip(C,ids([a[c] for c in C])))
    while True:
        new=dict(zip(C,ids([(b[c],b[f[c]]) for c in C])))
        if new==b: break
        b=new
    m=len(set(b.values())); g=[None]*m; y=[None]*m
    for c in C:
        j=b[c]; assert g[j] in (None,b[f[c]]) and y[j] in (None,a[c]);g[j]=b[f[c]];y[j]=a[c]
    assert sorted(g)==list(range(m))
    q=[b[r[x]] for x in range(n)]; T=[]
    for x in range(n):
        v=x; j=q[x]; last=-1
        for t in range(n):
            if a[v]!=y[j]: last=t
            v=f[v];j=g[j]
        assert v in C and b[v]==j; T.append(last+1)
    return dict(stable=len(C),quotient=m,g=g,y=y,q=q,T=T,r=r)


@torch.no_grad()
def audit(m,w,table,obs):
    truth=mapping(w,table); B=len(w); op=w.repeat_interleave(N,0)
    h=m.emb(torch.arange(N).repeat(B)); rows={}; learned=None
    for j in range(1,max(HORIZONS)+1):
        for k in range(L): h=m.step(h,op[:,k])
        z=m.read(h).argmax(-1).reshape(B,N)
        if j==1: learned=z.clone()
        if j in HORIZONS:
            want=torch.tensor([power(f,j) for f in truth.tolist()]); pred=torch.tensor([power(f,j) for f in learned.tolist()])
            rows[j]=dict(full_correct=int((z==want).sum()),compiled_correct=int((pred==want).sum()),compiled_mismatch=int((pred!=z).sum()),total=z.numel())
    h=m.emb(torch.arange(N).repeat(B))
    for k in range(L): h=m.step(h,op[:,k])
    z=m.read(h).argmax(-1); patched=m.emb(z)
    for k in range(L): h=m.step(h,op[:,k]);patched=m.step(patched,op[:,k])
    patch_mismatch=int((m.read(h).argmax(-1)!=m.read(patched).argmax(-1)).sum())
    exact=(learned==truth).all(1); fac=[]; checks=0
    for f in learned[exact].tolist():
        c=factor(f,obs); g,y,q,T=c['g'],c['y'],c['q'],c['T']
        for j in (*HORIZONS,10**12):
            target=power(f,j); u=power(g,j)
            for x in range(N):
                if j>=T[x]: assert obs[target[x]]==y[u[q[x]]];checks+=1
        fac.append(dict(stable=c['stable'],quotient=c['quotient'],g=g,y=y,q=q,T=T,max_T=max(T),mean_T=sum(T)/N,eligible={j:sum(t<=j for t in T) for j in (0,1,2,4,8,16)}))
    return dict(words=B,verified=int(exact.sum()),patch_mismatch=patch_mismatch,rows=rows,factors=fac,checks=checks)


def run(seed,steps):
    t,obs=primitives(seed); p=pools(seed)
    m,loss=train(seed,t,torch.cat([p[k,'train'] for k in ('rev','mixed')]),steps)
    dev={k:audit(m,p[k,'dev'],t,obs) for k in ('rev','mixed')}
    qual=all(v['full_correct']/v['total']>=.98 for d in dev.values() for v in d['rows'].values())
    test={k:audit(m,p[k,'test'],t,obs) for k in ('rev','mixed')} if qual else {}
    return dict(seed=seed,parameters=sum(x.numel() for x in m.parameters()),loss=loss,qualified=qual,dev=dev,test=test)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);ap.add_argument('--steps',type=int,default=600);ap.add_argument('--roots',type=int,default=2);a=ap.parse_args();torch.set_num_threads(2)
    rows=[]
    for s in range(4300,4300+a.roots):
        r=run(s,a.steps);rows.append(r); print(s,r['qualified'],r['loss'],{k:v['rows'] for k,v in r['dev'].items()},flush=True)
    with open(a.output,'w') as f:json.dump(dict(config=vars(a),torch=torch.__version__,numpy=np.__version__,rows=rows),f,indent=2,allow_nan=False)

if __name__=='__main__': main()
