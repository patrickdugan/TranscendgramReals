"""Offline tied attention pointer-chasing gym; no downloads or checkpoints."""
import argparse, json, math, time
import torch
from torch import nn
from torch.nn import functional as F
from scipy.stats import binom
N, K, CUT = 8, 8, 4

def data(seed, n, family):
    g = torch.Generator().manual_seed(seed)
    e = torch.rand(n,N,generator=g).argsort(1) if family == 'perm' else torch.randint(N,(n,N),generator=g)
    p = [torch.randint(N,(n,),generator=g)]
    for _ in range(K): p.append(e.gather(1,p[-1][:,None]).squeeze(1))
    return e, torch.stack(p,1)

class Core(nn.Module):
    def __init__(self,d):
        super().__init__(); assert d%8==0; self.d=d
        self.emb=nn.Embedding(N,d)
        self.key,self.val,self.query,self.out=[nn.Linear(d,d,bias=False) for _ in range(4)]
        self.ff=nn.Sequential(nn.Linear(d,2*d),nn.GELU(),nn.Linear(2*d,d))
        self.n1,self.n2=nn.LayerNorm(d),nn.LayerNorm(d)
        self.read=nn.Linear(d,N)
        self.omega=nn.Parameter(torch.linspace(0,math.pi,d//2))
        self.decay=nn.Parameter(torch.full((d//2,),-4.))
    def memory(self,e):
        d=self.d
        return self.key(self.emb.weight).reshape(N,4,d//4).transpose(0,1), self.val(self.emb(e)).reshape(len(e),N,4,d//4).transpose(1,2)
    def step(self,h,m):
        k,v=m; d=self.d
        q=self.query(h).reshape(len(h),4,1,d//4)
        a=(q@k.transpose(-1,-2)/math.sqrt(d//4)).softmax(-1)
        h=self.n1(.2*h+self.out((a@v).reshape(len(h),d)))
        return self.n2(h+self.ff(h))
    def evolve(self,e,start,depth=K):
        m=self.memory(e); h=[self.emb(start)]
        for _ in range(depth): h.append(self.step(h[-1],m))
        return torch.stack(h,1),m
    def predict(self,h,j):
        x,y=h[...,0::2],h[...,1::2]; a=self.omega*j; r=torch.exp(-F.softplus(self.decay)*j)
        return torch.stack((r*(a.cos()*x-a.sin()*y),r*(a.sin()*x+a.cos()*y)),-1).flatten(-2)

def train(seed,d,steps,batch,spectral,device):
    torch.manual_seed(seed); m=Core(d).to(device); opt=torch.optim.AdamW(m.parameters(),lr=.002 if d<=128 else .0003,weight_decay=.001)
    t=time.perf_counter(); losses=[]
    for s in range(steps):
        e,p=data(seed*10000+s,batch,'perm' if s%2==0 else 'map'); e,p=e.to(device),p.to(device)
        opt.zero_grad(set_to_none=True); h,_=m.evolve(e,p[:,0]); loss=F.cross_entropy(m.read(h[:,1:]).flatten(0,1),p[:,1:].flatten())
        if spectral:
            z=torch.stack([m.predict(h[:,CUT],j) for j in range(1,K-CUT+1)],1)
            loss=loss+.15*F.mse_loss(z,h[:,CUT+1:].detach())+.25*F.cross_entropy(m.read(z).flatten(0,1),p[:,CUT+1:].flatten())
        loss.backward(); nn.utils.clip_grad_norm_(m.parameters(),1.); opt.step(); losses.append(float(loss.detach()))
    if device.type=='cuda': torch.cuda.synchronize(device)
    return m.eval(),dict(first_loss=losses[0],last_loss=losses[-1],seconds=time.perf_counter()-t)

@torch.no_grad()
def collect(m,seed,n,family,device):
    e,p=data(seed,n,family)
    return torch.cat([m.evolve(x.to(device),y[:,0].to(device))[0].cpu() for x,y in zip(e.split(128),p.split(128))]),p

def groups(h):
    z=torch.fft.rfft(h[:,1:],dim=1); out=[]
    for k in range(z.shape[1]):
        a=torch.zeros_like(z); a[:,k]=z[:,k]; out.append(torch.fft.irfft(a,n=K,dim=1))
    return torch.stack(out,1)

@torch.no_grad()
def assess(m,dev,cal,test,device,alpha,spectral):
    h,p=dev; g=groups(h)
    def read(h): return m.read(h.to(device)).cpu()
    def ce(h,p): return float(F.cross_entropy(read(h).flatten(0,1),p.flatten()))
    base=ce(h[:,1:],p[:,1:]); energy=g.square().sum((0,2,3)); effects=[ce(h[:,1:]-a,p[:,1:])-base for a in g.unbind(1)]
    ck=max(range(len(effects)),key=effects.__getitem__); sk=min(range(len(effects)),key=effects.__getitem__); ek=int(energy.argmax())
    x=h[:,CUT].double(); y=h[:,K].double(); x=torch.cat((x,torch.ones_like(x[:,:1])),1)
    A=torch.linalg.solve(x.T@x+.1*torch.eye(x.shape[1],dtype=x.dtype),x.T@y).float().to(device)
    h,p=test; g=groups(h); a=h[:,1:]; assert torch.allclose(g.sum(1),a,atol=2e-6,rtol=2e-6)
    modes=dict(causal=ck,energy=ek,sham=sk,fraction=float(energy[ck]/energy.sum()),ce={name:ce(v,p[:,1:]) for name,v in [('full',a),('causal_ablate',a-g[:,ck]),('energy_ablate',a-g[:,ek]),('causal_flip',a-2*g[:,ck]),('sham_flip',a-2*g[:,sk])]})
    def outputs(h):
        x=h[:,CUT].to(device); out={'early':read(x),'linear':read(torch.cat((x,torch.ones_like(x[:,:1])),1)@A)}
        if spectral: out['spectral']=read(m.predict(x,K-CUT))
        return read(h[:,K]).argmax(-1),out
    rc,ac=outputs(cal[0]); rt,at=outputs(test[0]); labels=p[:,K]
    def stats(logits,ref,labels,t):
        conf,pred=logits.softmax(-1).max(-1); mask=conf>=t; n=int(mask.sum()); err=int(((pred!=ref)&mask).sum())
        return dict(accepted=n,errors=err,coverage=n/len(ref),mismatch=err/n if n else None,accuracy=float((torch.where(mask,pred,ref)==labels).float().mean()),mean_loops=K-(K-CUT)*n/len(ref))
    table=[]
    for name,v in ac.items():
        for t in [0,.5,.7,.8,.9,.95,.98,.99]:
            r=stats(v,rc,cal[1][:,K],t); ok=r['accepted']>0 and binom.cdf(r['errors'],r['accepted'],.01)<alpha
            table.append(dict(name=name,threshold=t,qualified=bool(ok),**r))
    best=max((r for r in table if r['qualified']),key=lambda x:x['accepted'],default=None)
    routed=stats(at[best['name']],rt,labels,best['threshold']) if best else dict(accepted=0,errors=0,coverage=0.,mismatch=None,accuracy=float((rt==labels).float().mean()),mean_loops=8.)
    return dict(full_accuracy=float((rt==labels).float().mean()),raw={k:stats(v,rt,labels,0) for k,v in at.items()},selected=best,routed=routed,modes=modes,calibration=table)

def main():
    p=argparse.ArgumentParser()
    for k,v in [('width',64),('steps',240),('batch',64),('roots',2),('dev',256),('cal',2048),('test',512),('threads',2)]: p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--device',default='cpu'); p.add_argument('--output',required=True); p.add_argument('--smoke',action='store_true'); a=p.parse_args()
    torch.set_num_threads(a.threads); device=torch.device(a.device); rows=[]; alpha=.05/(a.roots*2*2*3*8)
    for seed in range(1700,1700+a.roots):
        for spectral in ([True] if a.smoke else [False,True]):
            m,s=train(seed,a.width,a.steps,a.batch,spectral,device); row=dict(seed=seed,spectral=spectral,parameters=sum(p.numel() for p in m.parameters()),**s,families={})
            if not a.smoke:
                for i,family in enumerate(['perm','map']):
                    d,c,t=[collect(m,seed*100000+i*10000+j,n,family,device) for j,n in [(100,a.dev),(200,a.cal),(300,a.test)]]
                    row['families'][family]=assess(m,d,c,t,device,alpha,spectral)
            rows.append(row); print(seed,spectral,s,flush=True)
    with open(a.output,'w') as f: json.dump(dict(config=vars(a),torch=torch.__version__,per_rule_alpha=alpha,rows=rows),f,indent=2,allow_nan=False)

if __name__=='__main__': main()
