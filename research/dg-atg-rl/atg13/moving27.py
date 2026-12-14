"""ATG-27: moving-reference finite contextual bandit, exact count policies."""
import hashlib
import json
import math
import time
from fractions import Fraction as F
from itertools import product

import numpy as np

H, Q, ROUNDS, SAMPLES, BUDGET = 32, 256, 12, 1024, 64
CENTER, BASE = F(13, 128), F(27, 512)
TILTS = tuple(product((F(3, 4), F(7, 8), F(1), F(9, 8), F(5, 4)), repeat=2))
IDENTITY = TILTS.index((F(1), F(1)))
ARMS = ('exact', 'lcb', 'grid', 'raw')


def cap(s):
    return BASE + 64 * (s - CENTER)**2


def bounds(k):
    return max(F(0), F(2*k-1, 2*H)), min(F(1), F(2*k+1, 2*H))


def critical(k):
    a, b = bounds(k)
    return min(b, max(a, CENTER))


EXACT_CAP = np.array([int(Q*cap(critical(k))) for k in range(H+1)])
GRID_CAP = np.array([Q*min(float(cap(s)) for s in (*bounds(k), F(k,H))) for k in range(H+1)])


def candidates(p):
    """Vectorized integer arithmetic; half-count ties go to action zero."""
    n = np.array([[TILTS[i][int(k > H//2)].numerator for k in range(H+1)] for i in range(len(TILTS))])
    d = np.array([[TILTS[i][int(k > H//2)].denominator for k in range(H+1)] for i in range(len(TILTS))])
    mass = p[None]*n
    den = mass+(Q-p[None])*d
    a, b = np.divmod(Q*mass, den)
    return a+(2*b > den)


def masks(p, qs, spent):
    d = qs-p[None]
    tv = np.max(np.abs(d), axis=1)
    common = (np.min(qs,axis=1)>0)&(np.max(qs,axis=1)<Q)&(tv+spent<=BUDGET)
    trust = np.all(32*d*d<=qs*(Q-qs),axis=1)
    exact = common&trust&np.all(np.abs(d)<=EXACT_CAP,axis=1)
    # Point guard evaluates both closed cell boundaries and represented states.
    grid = common&np.all(32.*d*d<=qs*(Q-qs),axis=1)&np.all(np.abs(d)<=GRID_CAP,axis=1)
    assert exact[IDENTITY] and grid[IDENTITY]
    return exact, grid, tv


def oracle(p, i):
    out=[]
    for k, v in enumerate(p):
        a=F(int(v),Q); t=TILTS[i][int(k>H//2)]; y=Q*a*t/(1-a+a*t)
        lower=y.numerator//y.denominator
        out.append(lower+int(y-lower>F(1,2)))
    return tuple(out)


def digest(v):
    return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':')).encode()).hexdigest()


CONTRACT = digest(dict(h=H, q=Q, budget=BUDGET, center=str(CENTER), base=str(BASE),
                       curvature=64, renyi='33/32', tilts=[[str(v) for v in t] for t in TILTS],
                       rounding='nearest-state-ties-even; largest-remainder-action-zero-first'))


def payload(p):
    return tuple(map(int,p))


def check_step(p,q,spent):
    """Independent Fraction audit of actual executed count rows."""
    p,q=payload(p),payload(q)
    if len(p)!=H+1 or len(q)!=H+1 or any(not 0<x<Q for x in p+q):
        raise ValueError('invalid rows')
    delta=max(abs(a-b) for a,b in zip(p,q,strict=True))
    ratio=max(F(a*a,Q*b)+F((Q-a)**2,Q*(Q-b)) for a,b in zip(p,q,strict=True))
    witness=None
    for k,(a,b) in enumerate(zip(p,q,strict=True)):
        s=critical(k)
        if F(abs(a-b),Q)>cap(s):
            # Strict boundary failure implies nearby interior failure.
            lo,hi=bounds(k)
            for _ in range(128):
                if lo<s<hi and F(abs(a-b),Q)>cap(s):
                    witness=str(s); break
                s=(s+critical(k))/2 if lo<s<hi else (s+(lo+hi)/2)/2
            if witness is None:
                raise ArithmeticError('witness budget exhausted')
            break
    return dict(delta=delta,spent=spent+delta,ratio=str(ratio),witness=witness,
                valid=spent+delta<=BUDGET and ratio<=F(33,32) and witness is None)


def receipt(p,q,i,spent,parent):
    if payload(q)!=oracle(p,i):
        raise ValueError('candidate/oracle mismatch')
    return dict(contract=CONTRACT,old=digest(payload(p)),new=digest(payload(q)),tilt=i,parent=parent,
                **check_step(p,q,spent))


def replay(initial,chain):
    p=payload(initial); spent=0; parent='genesis'; failures=0
    for c in chain:
        i=c['tilt']
        if type(i) is not int or not 0<=i<len(TILTS):
            return None
        q=oracle(p,i)
        expected=receipt(p,q,i,spent,parent)
        if c!=expected:
            return None
        failures+=not c['valid']; spent=c['spent']; parent=digest(c); p=q
    return p,spent,failures


def rewards(s,seed,mode):
    rng=np.random.default_rng(seed)
    if mode=='cross':
        a,b=rng.uniform(.65,.9),rng.uniform(.1,.35)
        return np.stack((a+(b-a)*s,b+(a-b)*s),axis=-1)
    a=rng.uniform(.1,.35,2); b=rng.uniform(.65,.9,2)
    return np.stack((a[0]+(a[1]-a[0])*s,b[0]+(b[1]-b[0])*s),axis=-1)


def episode(seed,mode,arm,samples=SAMPLES,rounds=ROUNDS):
    start=time.perf_counter(); p=np.full(H+1,Q//2,dtype=np.int64); initial=payload(p)
    rng=np.random.default_rng(seed+90000); train_s=np.arange(H+1)/H
    test_s=(np.arange(2*H)+.5)/(2*H); test_k=np.rint(test_s*H).astype(int)
    r=rewards(train_s,seed,mode); rt=rewards(test_s,seed,mode)
    # Common random numbers for paired arms. Samples are independent of current proposals.
    ids=rng.integers(H+1,size=(rounds,samples)); ua=rng.random((rounds,samples)); uy=rng.random((rounds,samples))
    t=math.log(len(TILTS)*rounds/.05); spent=0; parent='genesis'; chain=[]
    times=dict(propose=0.,guard=0.,sample_select=0.,certificate=0.)
    coverage=0; eligible=[]; gains=[]; proposals=[]; collected=[]
    for step in range(rounds):
        stamp=time.perf_counter(); qs=candidates(p); times['propose']+=time.perf_counter()-stamp
        stamp=time.perf_counter(); exact,grid,tv=masks(p,qs,spent); times['guard']+=time.perf_counter()-stamp
        eligible.append((int(exact.sum()),int(grid.sum())))
        stamp=time.perf_counter(); pp=p/Q; diff=(qs-p[None])/Q
        # Binary displacement envelope is equal on both actions, hence exploration is uniform.
        b=.5*pp+.25
        h1=diff/b; h0=-diff/(1-b)
        ix=ids[step]; action=ua[step]<b[ix]; y=(uy[step]<r[ix,action.astype(int)]).astype(float)
        collected.append(float(y.mean()))
        mean=np.mean(np.where(action[None],h1[:,ix],h0[:,ix])*(y-.5),axis=1)
        var=.25*np.mean(diff*diff/(b*(1-b)),axis=1)
        width=np.maximum(np.max(abs(h1),axis=1),np.max(abs(h0),axis=1))
        lcb=mean-np.sqrt(2*var*t/samples)-2*width*t/(3*samples)
        truth=np.mean(diff*(r[:,1]-r[:,0]),axis=1)
        coverage+=bool(np.all(lcb<=truth+1e-12))
        if arm=='raw':
            # First-order odds/logit score using the same independent evidence.
            direction=np.array([[math.log(float(x[int(k>H//2)])) for k in range(H+1)] for x in TILTS])
            linear=direction*pp*(1-pp)
            score=np.mean(linear[:,ix]*np.where(action,1/b[ix],-1/(1-b[ix]))*(y-.5),axis=1)
        else:
            score=lcb if arm=='lcb' else mean
        mask=grid if arm=='grid' else exact
        i=int(np.argmax(np.where(mask,score,-np.inf)))
        times['sample_select']+=time.perf_counter()-stamp
        stamp=time.perf_counter(); q=qs[i]; c=receipt(p,q,i,spent,parent)
        if arm!='grid':
            assert c['valid']
        chain.append(c); parent=digest(c); spent=c['spent']; p=q.copy()
        times['certificate']+=time.perf_counter()-stamp
        gains.append(float(np.mean((p[test_k]/Q-.5)*(rt[:,1]-rt[:,0])))); proposals.append(i)
    stamp=time.perf_counter(); checked=replay(initial,chain); replay_seconds=time.perf_counter()-stamp
    assert checked is not None and checked[:2]==(payload(p),spent)
    endpoint_kl=float(np.max(-.5*np.log(4*(p/Q)*(1-p/Q))))
    return dict(seed=seed,mode=mode,arm=arm,samples=samples,gains=gains,collected=collected,spent=spent/Q,endpoint_tv=float(np.max(abs(p/Q-.5))),
                endpoint_kl=endpoint_kl,violations=checked[2],abstain=sum(c['delta']==0 for c in chain),coverage=coverage,
                eligible=np.mean(eligible,axis=0).tolist(),times=times,replay_seconds=replay_seconds,
                total_seconds=time.perf_counter()-start,chain=chain,proposals=proposals)


def test_candidates():
    rng=np.random.default_rng(271)
    for _ in range(20):
        p=rng.integers(1,Q,size=H+1); qs=candidates(p)
        exact,grid,_=masks(p,qs,0)
        for i,q in enumerate(qs):
            assert payload(q)==oracle(p,i)
            assert bool(exact[i])==check_step(p,q,0)['valid']
        assert np.all(~exact|grid)


def test_grid_trap_and_replay():
    p=np.full(H+1,Q//2); qs=candidates(p); e,g,_=masks(p,qs,0)
    i=TILTS.index((F(5,4),F(1))); assert g[i] and not e[i]
    c=receipt(p,qs[i],i,0,'genesis'); assert c['witness']==str(CENTER)
    assert replay(p,[c])[2]==1
    assert replay(p,[{**c,'valid':True}]) is None
    assert replay(p,[{**c,'parent':'fake'}]) is None
    assert replay(p,[{**c,'contract':'fake'}]) is None
    for arm in ARMS:
        row=episode(2700,'cross',arm,samples=128,rounds=3)
        assert row['endpoint_tv']<=row['spent']<=BUDGET/Q
        assert arm=='grid' or row['violations']==0


if __name__=='__main__':
    print(json.dumps([episode(seed,mode,arm,samples) for samples in (64,SAMPLES)
                      for mode in ('cross','favor1') for seed in range(2700,2712) for arm in ARMS]))
