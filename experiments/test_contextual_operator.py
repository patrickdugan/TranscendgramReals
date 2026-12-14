import collections
import math

import numpy as np
import torch
from contextual_operator import (DEN, N, exact, fourier_check, hard_path,
                                 nearest_orthogonal_distance, path_counts,
                                 pools, quantize, reachable)


def test_counts_and_large_cycle():
    rng = np.random.default_rng(1881)
    for _ in range(32):
        e = rng.integers(N, size=N).tolist()
        for start in range(N):
            node, counts = start, collections.Counter()
            for k in range(65):
                assert path_counts(e, start, k) == (node, counts)
                assert int(exact(torch.tensor([e]), k)[0, start]) == node
                counts[node] += 1
                node = e[node]
    k = 10**12
    e = [1, 2, 1, 3, 4, 5, 6, 7]
    node, counts = path_counts(e, 0, k)
    assert node == 2 and counts == {0: 1, 1: k//2, 2: k//2-1}
    q = (np.eye(N, dtype=int)[e]*DEN).tolist()
    assert hard_path(q,e,0,k) == (node,True,True)
    q[1][2] -= 1; q[1][0] += 1
    assert hard_path(q,e,0,k) == (node,False,False)


def test_exact_chain_certificate():
    rng = np.random.default_rng(4411)
    accepted = refused = product_only = 0
    for _ in range(32):
        p = torch.tensor(rng.random((N,N)),dtype=torch.float64)
        e = rng.integers(N,size=N)
        p[torch.arange(N),e] += rng.uniform(0,100)
        q = quantize(p).tolist()
        table = [max(range(N),key=row.__getitem__) for row in q]
        a = np.array(q,dtype=object)
        for k in (1,2,4,8,16,32):
            power = np.linalg.matrix_power(a,k)
            for s in range(N):
                node,ok,union = hard_path(q,table,s,k)
                if ok:
                    accepted += 1; product_only += not union
                    assert all(power[s,node] > power[s,j] for j in range(N) if j != node)
                else:
                    refused += 1
    assert accepted and refused and product_only
    q=[[DEN//2,DEN//2],[0,DEN]]
    assert hard_path(q,[0,1],0,1)==(0,False,False)


def test_geometry_and_reachable_scope():
    rng = np.random.default_rng(9921)
    for _ in range(32):
        e = rng.permutation(N).tolist()
        assert fourier_check(e,37) < 1e-10
        f = rng.integers(N,size=N).tolist()
        s = np.linalg.svd(np.eye(N)[f],compute_uv=False)
        assert math.isclose(nearest_orthogonal_distance(f),float(((s-1)**2).sum()),abs_tol=1e-12)
    truth = [1,0,2,3,4,5,6,7]
    candidate = [1,0,0,3,4,5,6,7]
    for start,expected in [(0,True),(2,False)]:
        node,seen = reachable(candidate,start,32)
        assert all(candidate[j]==truth[j] for j in seen) == expected
        if expected: assert node==start


def test_unique_splits():
    d = pools(123,train_n=128,dev_n=64,test_n=64)
    flat = [tuple(row) for a in d.values() for row in a.tolist()]
    assert len(flat)==len(set(flat))==512
    assert all(len(set(row))<N for k,a in d.items() if k[0]=='map' for row in a.tolist())
