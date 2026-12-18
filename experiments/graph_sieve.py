"""Context-conditioned learned transition tables and exact task-level cycle sieve."""
import argparse, json, time
import torch
from spectral_jepa import Core, data, train, N, K, CUT

def jump(table,start,steps):
    # Compose a function with itself; consume binary digits of the horizon.
    x=start
    while steps:
        if steps&1: x=table.gather(1,x)
        steps>>=1
        if steps: table=table.gather(1,table)
    return x

@torch.no_grad()
def probe(m,e):
    keys,vals=m.memory(e); b=len(e)
    h=m.emb.weight.unsqueeze(0).expand(b,-1,-1).reshape(b*N,m.d)
    return m.read(m.step(h,(keys,vals.repeat_interleave(N,0)))).argmax(-1).reshape(b,N)

@torch.no_grad()
def full(m,e,start):
    q=start.shape[1]
    keys,vals=m.memory(e); h=m.emb(start.reshape(-1)); mem=(keys,vals.repeat_interleave(q,0))
    for _ in range(K):h=m.step(h,mem)
    return m.read(h).argmax(-1).reshape(len(e),q)

@torch.no_grad()
def route(m,e,start):
    t=probe(m,e); ok=(t==e).all(1); y=jump(t,start,K)
    if not ok.all():y[~ok]=full(m,e[~ok],start[~ok])
    return y,ok

@torch.no_grad()
def bench(m,e,start,repeats):
    out={}
    for name,fn in [('full',lambda:full(m,e,start)),('probe_route',lambda:route(m,e,start)[0]),('symbolic',lambda:jump(e,start,K))]:
        fn(); times=[]
        for _ in range(repeats):
            t=time.perf_counter(); y=fn(); times.append((time.perf_counter()-t)*1000)
        out[name]=sorted(times)[len(times)//2]
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--threads',type=int,default=2);a=p.parse_args();torch.set_num_threads(a.threads)
    cases=[]; checks=0
    # 64-step exact algebra check, including transients and cycles.
    for kind in ['perm','map']:
        e,path=data(234567,256,kind); start=torch.arange(N).expand(len(e),-1); x=start
        for k in range(65):
            assert torch.equal(jump(e,start,k),x);checks+=1;x=e.gather(1,x)
    for seed in [1700,1701]:
        m,_=train(seed,64,240,64,False,torch.device('cpu'))
        for i,kind in enumerate(['perm','map']):
            e,_=data(seed*100000+i*10000+700,512,kind);starts=torch.arange(N).expand(len(e),-1)
            t=probe(m,e);expected=jump(e,starts,K);ref=full(m,e,starts);pred=jump(t,starts,K);y,ok=route(m,e,starts)
            assert torch.equal(y[ok],expected[ok]);checks+=1
            assert torch.equal(y[~ok],ref[~ok]);checks+=1
            # A deliberate table corruption must fail the exact task-level check.
            corrupt=t.clone();corrupt[0,0]=(e[0,0]+1)%N;assert not bool((corrupt==e).all(1)[0]);checks+=1
            cases.append(dict(seed=seed,family=kind,graphs=len(e),queries=expected.numel(),table_accuracy=float((t==e).float().mean()),certified_graphs=int(ok.sum()),full_accuracy=float((ref==expected).float().mean()),probe_accuracy=float((pred==expected).float().mean()),route_accuracy=float((y==expected).float().mean()),route_disagreement=int((y!=ref).sum()),timing_ms={str(q):bench(m,e[:64],starts[:64,:q].contiguous(),9) for q in [1,2,4,8]}))
    with open(a.output,'w') as f:json.dump(dict(torch=torch.__version__,threads=a.threads,checks=checks,cases=cases),f,indent=2)
if __name__=='__main__':main()
