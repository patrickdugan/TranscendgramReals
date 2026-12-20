"""Port the 02 two-pass geometry to the wider tied projection."""

from time import perf_counter

import numpy as np
from scipy.linalg import solve_triangular

from model import D, V, W, digest, get, save


def power(a, p):
    s, u = np.linalg.eigh(a)
    return (u * np.maximum(s, 1e-10) ** p) @ u.T


def moment(x):
    c = x.T @ x / len(x)
    return c + np.eye(D) * (0.003 * np.trace(c) / D)


def build(w, train):
    assert w.shape == (V, D) and np.isfinite(w).all() and abs(w).max() <= 2
    h = moment(train.astype("d"))
    ids = np.argsort(-np.linalg.norm(w, axis=1), kind="stable")
    for step in range(2):
        rows = w[ids[: int(0.4 * V)]].astype("d")
        center = rows.mean(0).astype("f")
        b = power(moment(rows - center), 0.5)
        u = np.linalg.cholesky(b @ power(b @ h @ b, -0.5) @ b).T.astype("f")
        del rows
        transform = u.astype("d")
        frob = float(np.linalg.norm(transform))
        radii = np.zeros(V)
        residual = 0.0
        for j in range(0, V, 8192):
            x = w[j : j + 8192].astype("d") - center
            beta = (
                solve_triangular(transform.T, x.T, lower=True).T.astype("f").astype("d")
            )
            radii[j : j + len(x)] = np.linalg.norm(beta, axis=1)
            if step:
                err = np.linalg.norm(x - beta @ transform, axis=1)
                assert np.all(np.isfinite(err))
                residual = max(residual, float(err.max()))
        ids = np.argsort(radii, kind="stable")
        print("geometry pass", step, frob, radii.max(), residual, flush=True)
    assert (
        frob < 1024 and radii.max() < 1024 and residual < 1 and np.max(abs(center)) <= 2
    )
    ids = ids[::-1].copy().astype("i")
    # Full double-precision reconstruction checked offline on frozen weights.
    return {
        "center": center,
        "u": np.ascontiguousarray(u),
        "radii": radii[ids] + 2**-24,
        "ids": ids,
        "err": np.array([residual + 2**-14, frob + 2**-18]),
    }


def hashes(items):
    return {k: digest(v) for k, v in items.items()}


if __name__ == "__main__":
    m, _ = get()
    w = m.lm_head.weight.detach().float().numpy()
    x = np.load(W / "fit.npy")
    t = perf_counter()
    a = build(w, x)
    info = {
        "geometry_seconds": perf_counter() - t,
        "inputs": hashes({"w": w, "x": x}),
        "outputs": hashes(a),
        "params": sum(p.numel() for p in m.parameters()),
        "norms": a["err"].tolist(),
        "max_radius": float(a["radii"][0]),
    }
    save("geometry", info)
    np.savez(W / "index.npz", **a)
    print(info)
