"""Frozen-core, context-conditioned operator and exact finite-path certificates."""
import argparse
import json
import math
import time
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment
from spectral_jepa import Core, N

HORIZONS = (1, 2, 4, 8, 16, 32)
TRAIN_H = (1, 2, 4, 8)
DEN = 1 << 16
FLOOR = .98


def pools(seed, train_n=4096, dev_n=256, test_n=512):
    rng = np.random.default_rng(seed)
    seen = set()
    out = {}
    for family in ('perm', 'map'):
        for split, n in [('train', train_n), ('dev', dev_n), ('test', test_n)]:
            rows = []
            while len(rows) < n:
                e = tuple(int(x) for x in (rng.permutation(N) if family == 'perm' else rng.integers(N, size=N)))
                if e in seen or (family == 'map' and len(set(e)) == N):
                    continue
                seen.add(e)
                rows.append(e)
            out[family, split] = torch.tensor(rows)
    assert len(seen) == sum(len(x) for x in out.values())
    return out


def exact(e, k):
    x = torch.arange(N).expand(len(e), -1)
    while k:
        if k & 1:
            x = e.gather(1, x)
        k >>= 1
        if k:
            e = e.gather(1, e)
    return x


def train_core(seed, data, steps):
    torch.manual_seed(seed)
    m = Core(64)
    opt = torch.optim.AdamW(m.parameters(), lr=.002, weight_decay=.001)
    rng = torch.Generator().manual_seed(seed + 81)
    for i in range(steps):
        pool = data['perm' if i % 2 == 0 else 'map', 'train']
        e = pool[torch.randint(len(pool), (64,), generator=rng)]
        p = [torch.randint(N, (64,), generator=rng)]
        for _ in range(8):
            p.append(e.gather(1, p[-1][:, None]).squeeze(1))
        h, _ = m.evolve(e, p[0])
        loss = F.cross_entropy(m.read(h[:, 1:]).flatten(0, 1), torch.stack(p[1:], 1).flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.)
        opt.step()
    return m.eval()


@torch.no_grad()
def traces(m, e, horizons):
    all_mem, all_pred = [], {k: [] for k in horizons}
    for batch in e.split(64):
        key, v = m.memory(batch)
        all_mem.append(v.transpose(1, 2).reshape(len(batch), N, m.d))
        h = m.emb.weight.expand(len(batch), -1, -1).reshape(-1, m.d)
        mem = (key, v.repeat_interleave(N, 0))
        for k in range(1, max(horizons)+1):
            h = m.step(h, mem)
            if k in all_pred:
                all_pred[k].append(m.read(h).argmax(-1).reshape(len(batch), N))
    return torch.cat(all_mem), {k: torch.cat(v) for k, v in all_pred.items()}


class Generator(nn.Module):
    def __init__(self, kind, width=64):
        super().__init__()
        self.kind = kind
        if kind == 'row':
            self.net = nn.Sequential(nn.Linear(width, 32), nn.GELU(), nn.Linear(32, N))
        else:
            self.net = nn.Sequential(nn.Linear(N*width, 64), nn.GELU(), nn.Linear(64, N*N))

    def forward(self, x):
        if self.kind == 'row':
            return self.net(x)
        return self.net(x.flatten(1)).reshape(-1, N, N)


def train_generator(seed, x, y, kind, steps):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed+91)
    g = Generator(kind)
    opt = torch.optim.AdamW(g.parameters(), lr=.003)
    for _ in range(steps):
        ids = torch.randint(len(x), (128,), generator=rng)
        logits = g(x[ids])
        if kind == 'direct8':
            loss = F.cross_entropy(logits.flatten(0, 1), y[8][ids].flatten())
        else:
            p = logits.softmax(-1)
            loss = F.cross_entropy(logits.flatten(0, 1), y[1][ids].flatten())
            for k in (2, 4, 8):
                p = p @ p
                loss = loss + .25 * F.nll_loss(p.clamp_min(1e-12).log().flatten(0, 1), y[k][ids].flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return g.eval()


def quantize(p):
    """Quantize represented positive rows to an exact integer simplex."""
    scaled = p.double() / p.double().sum(-1, keepdim=True) * DEN
    q = scaled.floor().long()
    order = (scaled - q).argsort(dim=-1, descending=True, stable=True)
    left = DEN - q.sum(-1)
    assert bool(((left >= 0) & (left <= N)).all())
    add = (torch.arange(N) < left[..., None]).long()
    q.scatter_add_(-1, order, add)
    assert bool((q >= 0).all()) and bool((q.sum(-1) == DEN).all())
    return q


def path_counts(table, start, k):
    """One walk through distinct nodes; count repeat visits arithmetically."""
    nodes, index, node = [], {}, start
    while len(nodes) < k and node not in index:
        index[node] = len(nodes)
        nodes.append(node)
        node = int(table[node])
    counts = Counter(nodes)
    if len(nodes) == k:
        return node, counts
    cycle = nodes[index[node]:]
    q, r = divmod(k-len(nodes), len(cycle))
    for j, x in enumerate(cycle):
        counts[x] += q + int(j < r)
    return cycle[r], counts


def hard_path(q, table, start, k):
    """Exact path-mass certificate; return both product and cheaper union bound."""
    node, counts = path_counts(table, start, k)
    failure = sum(count*(DEN-int(q[j][table[j]])) for j, count in counts.items())
    union = 2*failure < DEN
    # Integer product cost grows with horizon; the union test uses bounded-size counters.
    if union:
        return node, True, True
    if k > 4096:
        return node, False, False  # abstain before constructing enormous integers
    weight = math.prod(int(q[j][table[j]])**count for j, count in counts.items())
    return node, 2*weight > DEN**k, False


def reachable(table, start, k):
    node, counts = path_counts(table, start, k)
    return node, set(counts)


def circulant(p):
    """Frobenius projection to the fixed cyclic Fourier algebra."""
    i = torch.arange(N)
    shifts = torch.stack([p[:, i, (i+k) % N].mean(1) for k in range(N)], 1)
    return shifts[:, (i[None, :] - i[:, None]) % N]


def cycles(e):
    todo, result = set(range(len(e))), []
    while todo:
        x = min(todo)
        a = []
        while x in todo:
            todo.remove(x)
            a.append(x)
            x = int(e[x])
        assert x == a[0]
        result.append(a)
    return result


def fourier_check(e, k):
    """Cycle-specific Fourier diagonalization of a bijective table."""
    out = np.zeros((N, N), dtype=complex)
    for c in cycles(e):
        l = len(c)
        f = np.exp(2j*np.pi*np.arange(l)[:, None]*np.arange(l)[None, :]/l)/np.sqrt(l)
        a = f @ np.diag(np.exp(2j*np.pi*k*np.arange(l)/l)) @ f.conj().T
        out[np.ix_(c, c)] = a
    target = np.eye(N)[np.array([jump(e, i, k) for i in range(N)])]
    return float(np.max(np.abs(out-target)))


def jump(e, i, k):
    for _ in range(k):
        i = int(e[i])
    return i


def orthogonal_assignment(p):
    # Nearest permutation in Frobenius norm, not unrestricted orthogonal polar.
    rows = []
    for a in p.numpy():
        i, j = linear_sum_assignment(-a)
        assert np.array_equal(i, np.arange(N))
        rows.append(j)
    return torch.tensor(np.array(rows))


def nearest_orthogonal_distance(e):
    # For a deterministic row map, singular values are sqrt(indegree).
    return sum((math.sqrt(e.count(j))-1)**2 for j in range(N))


def metrics(pred, teacher, target):
    return dict(correct=int((pred == target).sum()), mismatch=int((pred != teacher).sum()), total=target.numel())


@torch.no_grad()
def evaluate(m, gens, e, x, y, kind):
    result = {'teacher': {}, 'arms': {}, 'path_guard': {}, 'fourier_max_error': 0.}
    for k in HORIZONS:
        result['teacher'][k] = metrics(y[k], y[k], exact(e, k))
    for name, g in gens.items():
        logits = g(x)
        if name == 'direct8':
            result['arms'][name] = {8: metrics(logits.argmax(-1), y[8], exact(e, 8))}
            continue
        p = logits.softmax(-1)
        q = quantize(p)
        table = q.argmax(-1)
        circ = circulant(q.double()/DEN)
        assignment = orthogonal_assignment(q.double()/DEN)
        arms = {a: {} for a in ('soft', 'hard', 'fixed_fourier', 'permutation')}
        guard = {}
        for k in HORIZONS:
            target = exact(e, k)
            qpow = torch.linalg.matrix_power(q.double()/DEN, k)
            pred = qpow.argmax(-1)
            for arm, z in [('soft', pred), ('hard', exact(table, k)), ('fixed_fourier', torch.linalg.matrix_power(circ, k).argmax(-1)), ('permutation', exact(assignment, k))]:
                arms[arm][k] = metrics(z, y[k], target)
            cert, cert_wrong_task, cert_wrong_model, cert_checks, union_count = 0, 0, 0, 0, 0
            for b, (qq, tt) in enumerate(zip(q.tolist(), table.tolist())):
                for start in range(N):
                    node, ok, union = hard_path(qq, tt, start, k)
                    union_count += int(union)
                    if ok:
                        assert int(pred[b, start]) == node
                        cert += 1
                        cert_wrong_task += int(node != int(target[b, start]))
                        cert_wrong_model += int(node != int(y[k][b, start]))
                        cert_checks += 1
            guard[k] = dict(accepted=cert, wrong_task=cert_wrong_task, wrong_model=cert_wrong_model, checks=cert_checks, union=union_count, total=target.numel())
        result['arms'][name] = arms
        result['path_guard'][name] = guard
        if name == 'row':
            # Compare whole-table vs reachable path verification against explicit task relation.
            # Corrupt one row per graph as a deliberate controlled stress case.
            for stress in (False, True):
                nall=nlocal=wrong=visits=0
                for b, (tt, truth) in enumerate(zip(table.tolist(), e.tolist())):
                    if stress:
                        j=b%N; tt[j]=(truth[j]+1)%N
                    nall += N*int(tt == truth)
                    for s in range(N):
                        node, visited = reachable(tt, s, 32)
                        visits += len(visited)
                        if all(tt[j] == truth[j] for j in visited):
                            nlocal += 1
                            wrong += int(node != jump(truth, s, 32))
                assert wrong == 0
                result['path_guard']['reachable_stress' if stress else 'reachable'] = dict(whole=nall, reachable=nlocal, wrong=wrong, total=e.numel(), mean_rows=visits/e.numel())
        if kind == 'perm':
            for t in assignment.tolist():
                result['fourier_max_error'] = max(result['fourier_max_error'], fourier_check(t, 32))
    result['orthogonal_distance_sq_mean'] = float(np.mean([nearest_orthogonal_distance(t) for t in e.tolist()]))
    assert result['fourier_max_error'] < 1e-10
    return result


@torch.no_grad()
def bench(m, gen, e):
    e = e[:64]
    starts = torch.arange(N).expand(len(e), -1)
    result = {}
    for k in (8, 32):
        for queries in (1, 8):
            start = starts[:, :queries].contiguous()
            truth = exact(e, k)[:, :queries]
            def full():
                key, v = m.memory(e)
                h = m.emb(start.reshape(-1))
                mem = (key, v.repeat_interleave(queries, 0))
                for _ in range(k):
                    h = m.step(h, mem)
                return m.read(h).argmax(-1).reshape(len(e), queries)
            def compiled(guard=False):
                _, v = m.memory(e)
                table = gen(v.transpose(1, 2).reshape(len(e), N, m.d)).argmax(-1)
                if guard and not bool((table == e).all()):
                    return full()
                return exact(table, k)[:, :queries]
            arms = dict(full=full, learned=compiled, task_guard=lambda: compiled(True), symbolic=lambda: exact(e, k)[:, :queries])
            samples = {name: [] for name in arms}
            for name, fn in arms.items():
                assert torch.equal(fn(), truth), name
            names = list(arms)
            for r in range(12):
                for name in names[r%4:] + names[:r%4]:
                    t = time.perf_counter()
                    arms[name]()
                    samples[name].append((time.perf_counter()-t)*1000)
            result[f'{k}/{queries}'] = {name: float(np.median(a)) for name, a in samples.items()}
    return result


@torch.no_grad()
def relabel_test(m, gen, data, family, seed):
    rng = np.random.default_rng(seed)
    seen = {tuple(row) for a in data.values() for row in a.tolist()}
    originals, relabelled, perms = [], [], []
    for e in data[family, 'test'].tolist():
        p = rng.permutation(N)
        f = [0]*N
        for i in range(N):
            f[p[i]] = int(p[e[i]])
        if tuple(f) in seen:
            continue
        seen.add(tuple(f))
        originals.append(e)
        relabelled.append(f)
        perms.append(p.tolist())
        if len(originals) == 128:
            break
    assert len(originals) == 128
    a, b, p = map(torch.tensor, (originals, relabelled, perms))
    x, y = traces(m, a, (32,))
    z, w = traces(m, b, (32,))
    ta, tb = gen(x).argmax(-1), gen(z).argmax(-1)
    pred = exact(tb, 32)
    equiv = tb.gather(1, p) == p.gather(1, ta)
    return dict(graphs=len(a), transition_equivariant=int(equiv.sum()), **metrics(pred, w[32], exact(b,32)))


def run(seed, core_steps, gen_steps):
    d = pools(seed)
    m = train_core(seed, d, core_steps)
    dev = {}
    for family in ('perm', 'map'):
        e = d[family, 'dev']
        _, y = traces(m, e, HORIZONS)
        dev[family] = {k: metrics(y[k], y[k], exact(e, k)) for k in HORIZONS}
    qualified = all(v['correct']/v['total'] >= FLOOR for a in dev.values() for v in a.values())
    row = dict(seed=seed, dev=dev, qualified=qualified, core_parameters=sum(p.numel() for p in m.parameters()), test={})
    if not qualified:
        return row
    # Surrogate receives only frozen value tensors and teacher labels, not task edges.
    x, y = traces(m, torch.cat([d[f, 'train'] for f in ('perm', 'map')]), TRAIN_H)
    gens = {k:train_generator(seed+99, x, y, k, gen_steps) for k in ('row','joint','direct8')}
    row['generator_parameters'] = {k:sum(p.numel() for p in g.parameters()) for k,g in gens.items()}
    for family in ('perm', 'map'):
        e = d[family, 'test']; x,y=traces(m,e,HORIZONS)
        row['test'][family] = evaluate(m,gens,e,x,y,family)
        row['test'][family]['timing_ms'] = bench(m, gens['row'], e)
        row['test'][family]['relabel'] = relabel_test(m,gens['row'],d,family,seed+317)
        row['test'][family]['example_tables'] = gens['row'](x[:4]).detach().argmax(-1).tolist()
    return row


def main():
    p=argparse.ArgumentParser(); p.add_argument('--output',required=True); p.add_argument('--roots',type=int,default=2); p.add_argument('--core-steps',type=int,default=320); p.add_argument('--gen-steps',type=int,default=320); p.add_argument('--threads',type=int,default=2); a=p.parse_args()
    torch.set_num_threads(a.threads)
    rows=[]
    for seed in range(3100,3100+a.roots):
        row=run(seed,a.core_steps,a.gen_steps); rows.append(row); print(seed,row['qualified'],flush=True)
    with open(a.output,'w') as f: json.dump(dict(torch=torch.__version__,numpy=np.__version__,floor=FLOOR,den=DEN,config=vars(a),rows=rows),f,indent=2,allow_nan=False)

if __name__=='__main__': main()
