"""Offline reproduction. Run from research/ATG-36."""
import argparse
from pathlib import Path
from hashlib import sha1
import json
import statistics
import random
import time
import os
import platform
import phases
import readout

ROOT = Path(__file__).resolve().parent


def load():
    data = json.loads((ROOT/'inputs.json').read_text())
    src = data['sources']['hyb']
    raw = (ROOT.parents[1]/src['path']).read_bytes().replace(b'\r\n',b'\n')
    if sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()!=src['blob']:
        raise ValueError('ATG-34 changed. Use the pinned implementation.')
    return data


def run():
    data = load()
    import moments
    proofs = [phases.propose(m) for m in data['models']]
    vertices = sum(phases.vertex_audit(m,t['proof'])
                   for m,t in zip(data['models'],proofs) if m['L']<=7)
    return dict(phases=proofs,vertices=vertices,readout=readout.synthetic(),
                archive=readout.archive(data),panel=moments.compare())


def benchmark():
    load()
    import moments
    import numpy as np
    if os.environ.get('OPENBLAS_NUM_THREADS')!='1':
        raise RuntimeError('set OPENBLAS_NUM_THREADS=1 before Python starts')
    algs = [moments.h.route,moments.route]
    rng = random.Random(3601)
    rows = []
    for suite,n,kind,x in moments.inputs():
        if n!=64 or kind=='rank1' or (suite=='stress' and kind not in ('0.12/0','0.18/0')):
            continue
        for fn in algs:
            for _ in range(2):
                if fn(x)[0] is None:
                    raise RuntimeError('unexpected rejection')
        times = [[],[]]
        for j in range(11):
            for i in rng.sample([0,1],2):
                start = time.perf_counter_ns()
                y,rec = algs[i](x)
                dt = time.perf_counter_ns()-start
                if y is None:
                    raise RuntimeError(rec)
                times[i].append(dt)
        rows.append(dict(kind=kind,n=n,ns=times,median_ns=list(map(statistics.median,times))))
    return dict(rounds=11,warmups=2,order='ATG-34,ATG-36',python=platform.python_version(),
                os=platform.system(),numpy=np.__version__,rows=rows)


def verify():
    data = load()
    r = json.loads((ROOT/'receipt.json').read_text())
    for m,s in zip(data['models'],r['phases'],strict=True):
        phases.verify(m,s['proof'])
        phases.check(phases.spectrum(m['proposed'])==s['spectrum'])
    phases.check(readout.archive(data)==r['archive'])
    phases.check(readout.synthetic()==r['readout'])
    import moments
    for old,now in zip(r['panel'],moments.compare(),strict=True):
        for k in ('kind','panel','n','method','status','before','after'):
            phases.check(now[k]==old[k],str((k,old,now)))
    print('Exact phase witnesses, trace formulas, readout, costs and route decisions passed.')


if __name__=='__main__':
    arg = argparse.ArgumentParser()
    arg.add_argument('mode',choices=['verify','write','bench'])
    mode = arg.parse_args().mode
    if mode=='verify':
        verify()
    else:
        item, data = ('receipt.json',run()) if mode=='write' else ('timing.json',benchmark())
        (ROOT/item).write_text(json.dumps(data,sort_keys=True,indent=2)+'\n',encoding='ascii',newline='\n')
