"""Exhaustive four-state proof diagnostics and exact quotient gate synthesis."""
from itertools import product
from heapq import heappush, heappop
import json
from latent_factor import factor, power


def partitions(n):
    def rec(a):
        if len(a)==n: yield tuple(a)
        else:
            for i in range(max(a)+2): yield from rec(a+[i])
    yield from rec([0])


def induced(f,p):
    g=[None]*(max(p)+1)
    for i,j in enumerate(p):
        v=p[f[i]]
        if g[j] not in (None,v): return None
        g[j]=v
    return g if sorted(g)==list(range(len(g))) else None


def universal_factor_checks():
    count=0
    for f in product(range(4),repeat=4):
        r=factor(f,[0]*4)['r']
        for p in partitions(4):
            if induced(f,p) is not None:
                assert all(p[x]==p[r[x]] for x in range(4)); count+=1
    assert count>256
    return count


def minimal_eventual_observable_checks():
    count=0
    for f in product(range(4),repeat=4):
        for a in product(range(2),repeat=4):
            c=factor(f,a);g,y,q,T,r=(c[k] for k in ('g','y','q','T','r'))
            C=sorted(set(r)); local=[C.index(f[x]) for x in C]
            # Independent periodic word check: 12 is divisible by every cycle length <=4.
            seq=[tuple(a[power(f,j)[x]] for j in range(12)) for x in C]
            assert len(set(seq))==len(g)
            for i,x in enumerate(C):
                for j,z in enumerate(C): assert (q[x]==q[z])==(seq[i]==seq[j])
            for p in partitions(len(C)):
                if induced(local,p) is None: continue
                if any(p[i]==p[j] and a[x]!=a[z] for i,x in enumerate(C) for j,z in enumerate(C)): continue
                assert max(p)+1>=len(g)
                assert all(p[i]!=p[j] or q[x]==q[z] for i,x in enumerate(C) for j,z in enumerate(C))
            for x in range(4):
                mismatch=[j for j in range(28) if a[power(f,j)[x]]!=y[power(g,j)[q[x]]]]
                assert T[x]==(max(mismatch)+1 if mismatch else 0)
                assert q[f[x]]==g[q[x]]
            count+=1
    assert count==4096
    return count


def synth_tables(bits):
    n=1<<bits; ident=tuple(range(n)); gates=[]
    for t in range(bits):
        gates.append((f'x q[{t}];',tuple(x^(1<<t) for x in range(n)),1))
        for c in range(bits):
            if c!=t: gates.append((f'cx q[{c}],q[{t}];',tuple(x^(1<<t) if x&(1<<c) else x for x in range(n)),1001))
    d={ident:0}; path={ident:[]}; heap=[(0,ident)]
    while heap:
        dist,p=heappop(heap)
        if dist!=d[p]: continue
        for name,g,w in gates:
            v=tuple(g[i] for i in p); cost=dist+w
            if cost<d.get(v,float('inf')):
                d[v]=cost;path[v]=path[p]+[name];heappush(heap,(cost,v))
    assert len(d)==(1 if bits==0 else 2 if bits==1 else 24)
    for p,c in d.items():
        assert all(d[tuple(g[i] for i in p)]<=c+w for _,g,w in gates)
        v=ident
        for name in path[p]:
            _,g,_=next(x for x in gates if x[0]==name);v=tuple(g[i] for i in v)
        assert v==p and sum(1001 if x.startswith('cx') else 1 for x in path[p])==c
    return path


def test_universal_factor():
    assert universal_factor_checks()>256


def test_minimal_eventual_observable():
    assert minimal_eventual_observable_checks()==4096


def test_gate_library():
    for b in range(3): synth_tables(b)


def compile_panel(receipt):
    library={b:synth_tables(b) for b in range(3)}; out={}; programs={}
    for kind in ('rev','mixed'):
        factors=[f for row in receipt['rows'] for f in row['test'][kind]['factors']]
        cases=[]
        for f in factors:
            g=f['g']; b=(len(g)-1).bit_length(); assert b<=2
            for k in (1,2,4,8,16,32):
                target=tuple(power(g,k)+list(range(len(g),1<<b))); code=library[b][target]
                key=f'{b}/'+','.join(map(str,target))
                if key not in programs:
                    programs[key]={'bits':b,'target':target,'gates':code,'qasm':('\n'.join(['OPENQASM 2.0;', 'include "qelib1.inc";',f'qreg q[{b}];',*code])+'\n') if b else None}
                cases.append(dict(k=k,bits=b,gates=len(code),cx=sum(x.startswith('cx') for x in code)))
        out[kind]={}
        for k in (1,2,4,8,16,32):
            a=[v for v in cases if v['k']==k];n=len(a)
            out[kind][k]=dict(cases=n,mean_bits=sum(x['bits'] for x in a)/n,mean_gates=sum(x['gates'] for x in a)/n,mean_cx=sum(x['cx'] for x in a)/n,identity=sum(x['gates']==0 for x in a))
    return dict(universal_partition_checks=universal_factor_checks(),observable_cases=minimal_eventual_observable_checks(),library_permutations=[len(library[b]) for b in range(3)],summary=out,programs=programs)


if __name__=='__main__':
    import sys
    with open(sys.argv[1]) as f:r=compile_panel(json.load(f))
    with open(sys.argv[2],'w') as f:json.dump(r,f,indent=2)
