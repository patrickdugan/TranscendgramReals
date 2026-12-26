"""Two-band Muon and terminal softmax GGN. Rows are independent examples."""
import math

import numpy as np


def gain(b, k, a):
    """Predicted loss reduction for W <- W - sum_i a_i D_i."""
    return float(b @ a - 0.5 * a @ k @ a)


def line(b, k, cap):
    """Best nonnegative scalar step, including the zero-curvature boundary."""
    if b <= 0:
        return 0.0
    return cap if k * cap <= b else b / k


def box(b, k, cap):
    """Maximize a concave quadratic on [0, cap]^2. Include singular Grams."""
    if not math.isfinite(cap) or cap < 0 or not np.isfinite(b).all() or not np.isfinite(k).all():
        raise ValueError("expected finite inputs and nonnegative cap")
    x, y = b
    p, q, r = k[0, 0], k[0, 1], k[1, 1]
    det = p * r - q * q
    if k[1, 0] != q or min(p, r) < 0 or det < -1e-12 * p * r:
        raise ValueError("expected a symmetric PSD Gram")
    # Each edge candidate includes its vertices when the edge optimum clips.
    choices = [(0., 0.), (0., line(y, r, cap)), (cap, line(y - q * cap, r, cap)),
               (line(x, p, cap), 0.), (line(x - q * cap, p, cap), cap)]
    if det > 0:
        a, c = (r * x - q * y) / det, (p * y - q * x) / det
        if 0 <= a <= cap and 0 <= c <= cap:
            choices.append((a, c))
    def value(pair):
        a, c = pair
        return a * (x - 0.5 * p * a - q * c) + c * (y - 0.5 * r * c)
    return np.array(max(choices, key=value))


def factors(m):
    u, s, v = np.linalg.svd(m, full_matrices=False)
    rank = int(np.count_nonzero(s > s[0] * max(m.shape) * np.finfo(s.dtype).eps))
    return u[:, :rank], s[:rank], v[:rank]


def bands(m):
    """Leading quarter and complement. Never split a tied singular cluster."""
    u, s, v = factors(m)
    split = (len(s) + 3) // 4
    while split < len(s) and s[split - 1] - s[split] <= 1e-12 * s[0]:
        split += 1
    return np.stack((u[:, :split] @ v[:split], u[:, split:] @ v[split:]))


def polar(m):
    u, _, v = factors(m)
    return u @ v


def ns5(m):
    """Five quintic Newton-Schulz iterations, FP64, square test matrices."""
    x = m / (np.linalg.norm(m) + 1e-7)
    for _ in range(5):
        g = x @ x.T
        x = 3.4445 * x + (-4.775 * g + 2.0315 * (g @ g)) @ x
    return x


def forward(x, w, readout, visits):
    states = [x]
    drive = 0.25 * x
    for _ in range(visits):
        states.append(np.tanh(states[-1] @ w + drive))
    return states, states[-1] @ readout


def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def loss(z, target):
    shift = z - z.max(axis=1, keepdims=True)
    return float(np.mean(np.log(np.exp(shift).sum(axis=1)) - (target * shift).sum(axis=1)))


def adjoint(states, w, readout, covector):
    a = covector @ readout.T
    g = np.zeros_like(w)
    for j in range(len(states) - 1, 0, -1):
        a *= 1 - states[j] ** 2
        g += states[j - 1].T @ a
        if j > 1:
            a = a @ w.T
    return g


def tangent(states, w, readout, directions, signs=None):
    """Push all directions together. Optional signs multiply local injections only."""
    dh = None
    for j in range(len(states) - 1):
        injection = states[j] @ directions
        if signs is not None:
            injection *= signs[j, :, None]
        dh = (injection if j == 0 else dh @ w + injection) * (1 - states[j + 1] ** 2)
    return dh @ readout


def separate(states, w, readout, directions):
    """Slow diagnostic yielding one terminal tangent per visit, in visit order."""
    for j in range(len(states) - 1):
        dh = (states[j] @ directions) * (1 - states[j + 1] ** 2)
        for t in range(j + 2, len(states)):
            dh = (dh @ w) * (1 - states[t] ** 2)
        yield dh @ readout


def gram(dz, probs):
    """Per-example Gram, averaged over rows, using diag(p) - p p.T."""
    centered = dz - (probs * dz).sum(axis=-1, keepdims=True)
    whitened = (centered * np.sqrt(probs)).reshape(len(dz), -1)
    return (whitened @ whitened.T) / len(probs)


def projected(states, w, readout, directions, probs, mode="tied", rng=None, size=None):
    if size is not None:
        # Uniform without replacement. Same examples for all visits and bands.
        idx = rng.choice(len(probs), size, replace=False)
        states = [h[idx] for h in states]
        probs = probs[idx]
    if mode == "independent":
        return sum(gram(v, probs) for v in separate(states, w, readout, directions))
    signs = None
    if mode == "signed":
        signs = rng.integers(0, 2, size=(len(states) - 1, len(probs))) * 2 - 1
    elif mode != "tied":
        raise ValueError(mode)
    return gram(tangent(states, w, readout, directions, signs), probs)


def linear(g, directions):
    return np.einsum("ij,kij->k", g, directions)


def combine(a, directions):
    return a[0] * directions[0] + a[1] * directions[1]
