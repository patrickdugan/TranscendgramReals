"""ATG-28: scalar damping geometry and ideal spectral-access cost ledger."""
import json
import math
import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve


def effective(p, lam):
    return float(np.sum(p / (p + lam)))


def moment_bounds(purity, n, lam):
    """Trace-one PSD spectrum, ambient dimension n."""
    return 1 / (purity + lam), n / (1 + n * lam)


def tail_bounds(top, tail_mass, tail_purity, n, lam):
    """Known top eigenvalues and two residual moments (exact-real formula)."""
    prefix = effective(top, lam)
    m = n - len(top)
    if not m or tail_mass == 0:
        return prefix, prefix
    return (prefix + tail_mass**2 / (tail_purity + lam * tail_mass),
            prefix + m * tail_mass / (tail_mass + m * lam))


def damping(p, target):
    if not 0 < target < np.count_nonzero(p):
        raise ValueError('target outside positive damping range')
    lo = max(0., 1 / target - float(p @ p))
    hi = 1 / target - 1 / len(p)
    for _ in range(60):
        mid = (lo + hi) / 2
        if effective(p, mid) > target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def shots(mean, variance, bound, rel=.05, failure=.05):
    """Oracle-parameter Bernstein sufficient count, not an online stopping rule."""
    tol = mean * rel
    return math.ceil(math.log(2 / failure) * (2 * variance + 2 * bound * tol / 3) / tol**2)


def spectrum(n, kind):
    if kind == 'flat':
        p = np.ones(n)
    elif kind == 'geometric':
        p = np.geomspace(1., 1e-4, n)
    elif kind == 'spike':
        p = np.r_[.8, np.full(n - 1, .2 / (n - 1))]
    else:
        raise ValueError(kind)
    return p / p.sum()


def experiment(n, kind, seed, probes=128):
    rng = np.random.default_rng(seed)
    p = spectrum(n, kind)
    u, _ = np.linalg.qr(rng.normal(size=(n, n)))
    m = np.sqrt(p)[:, None] * u.T
    lam = 1 / n
    r = effective(p, lam)
    purity = float(p @ p)
    lo, hi = moment_bounds(purity, n, lam)
    k = min(8, n - 1)
    low8, high8 = tail_bounds(p[:k], float(p[k:].sum()), float(p[k:] @ p[k:]), n, lam)
    target = n / 4
    ideal_lam = damping(p, target)
    # Dense classical path including Gram construction and factorization.
    t0 = time.perf_counter()
    rho = m.T @ m
    gram_ms = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    eig = np.linalg.eigvalsh(rho)
    full = effective(eig, lam)
    eig_ms = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    fac = cho_factor(rho + lam * np.eye(n))
    z = 2. * rng.integers(0, 2, size=(n, probes)) - 1.
    draws = np.sum(z * cho_solve(fac, rho @ z), axis=0)
    trace_ms = (time.perf_counter() - t0) * 1000
    f = (u * (p / (p + lam))) @ u.T
    classical_var = float(2 * (np.sum(f * f) - np.sum(np.diag(f)**2)))
    # Idealized spectral sampling: uses the known spectrum, not a QPU circuit.
    h = lam / (p + lam)
    mu = lam * r
    spec_var = float(p @ ((h - mu)**2))
    indices = rng.choice(n, size=probes, p=p)
    spectral = float(np.mean(h[indices]) / lam)
    ancilla = float(np.mean(rng.random(probes) < h[indices]) / lam)
    return dict(n=n, kind=kind, seed=seed, rank=r, moment_width=(hi-lo)/r,
                tail_width=(high8-low8)/r, damping=ideal_lam,
                damping_lo=max(0., 1/target-purity), damping_hi=1/target-1/n,
                classical_error=abs(draws.mean()-r)/r, spectral_error=abs(spectral-r)/r,
                ancilla_error=abs(ancilla-r)/r,
                classical_shots=shots(r,max(0.,classical_var),n),
                spectral_shots=shots(mu,spec_var,1.), ancilla_shots=shots(mu,mu*(1-mu),1.),
                gram_ms=gram_ms,eig_ms=eig_ms,trace_ms=trace_ms,
                eig_error=abs(full-r)/r)


def test_bounds():
    rng = np.random.default_rng(2800)
    for n in (8, 32, 64):
        for _ in range(20):
            p = rng.lognormal(0, 3, n); p /= p.sum(); p.sort(); p = p[::-1]
            for lam in (.01/n,1/n,10/n):
                r = effective(p,lam)
                a,b = moment_bounds(p@p,n,lam)
                assert a <= r+1e-12 and r <= b+1e-12
                for k in (0,n//2,n):
                    c,d = tail_bounds(p[:k],p[k:].sum(),p[k:]@p[k:],n,lam)
                    assert c <= r+1e-12 and r <= d+1e-12
            lam = damping(p,n/4)
            assert abs(effective(p,lam)-n/4)<1e-10
    p=np.array([.5,.5,0.,0.]); assert tail_bounds(p[:2],0.,0.,4,1.)==(2/3,2/3)


def test_spectral_and_perturbation():
    p = spectrum(32,'geometric'); lam = 1/32
    r = effective(p,lam); h=lam/(p+lam)
    assert abs(p@h-lam*r)<1e-14
    for eta in (.01,.05,.2):
        for delta in (-eta*lam,eta*lam):
            q=np.maximum(0.,p+delta)
            estimate=float(p@(lam/(q+lam)))/lam
            assert r/(1+eta)<=estimate+1e-12 and estimate<=r/(1-eta)+1e-12
    row=experiment(16,'spike',2801)
    assert row['eig_error']<1e-12 and row['ancilla_shots']>=row['spectral_shots']


if __name__ == '__main__':
    print(json.dumps([experiment(n,k,s) for n in (32,128,256)
                      for k in ('flat','geometric','spike') for s in range(2810,2813)],indent=2))
