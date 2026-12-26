"""CPU witnesses, finite differences, and checks independent of the 2D solver."""
from itertools import product

import numpy as np
import pytest
from numpy.testing import assert_allclose

import curvature as c


def test_identical_diagonal_opposite_preference():
    # Terminal residual T W + W - Y, at W=0. Choose Y for the same g in both worlds.
    b = np.array([1., .75])
    directions = c.bands(np.diag(b))
    for sign in [1, -1]:
        t = sign * np.diag([.75, -.75])
        y = np.linalg.solve((t + np.eye(2)).T, -np.diag(b))
        visits = np.stack([t @ directions, directions]).reshape(2, 2, -1)
        k = visits.sum(0) @ visits.sum(0).T
        diag = sum(j @ j.T for j in visits)
        assert_allclose(diag, np.eye(2) * 25/16)
        a = c.box(b, k, 1.)
        assert np.sign(a[1] - a[0]) == sign
        d = c.combine(a, directions)
        realized = .5 * (np.sum(y**2) - np.sum((-t @ d - d - y)**2))
        assert_allclose(realized, c.gain(b, k, a))
        if sign == 1:
            assert_allclose(a, [16/49, 1.])
            assert_allclose(realized, 8/49 + 23/32)
            assert_allclose(c.gain(b, k, np.full(2, c.line(b.sum(), k.sum(), 1))), .49)
            assert_allclose(c.gain(b, k, c.box(b, diag, 1)), .3656)


def test_reinforcement_cancellation_and_cost_loss():
    v = np.eye(2)
    for other, factor in [(v, 2), (-v, 0)]:
        assert_allclose((v + other).T @ (v + other), factor * (v.T @ v + other.T @ other))
    b = np.array([1., .75])
    k = 2 * np.diag(b)
    assert_allclose(c.box(b, k, 1), np.full(2, c.line(b.sum(), k.sum(), 1)))


def test_rare_row_breaks_sketch():
    # Mean of 99 easy unit Grams and one diag(9901,1) Gram.
    b = np.array([1., .75])
    k = np.diag([100., 1.])
    a = c.box(b, np.eye(2), 1.)
    assert c.gain(b, k, a) < 0 < c.gain(b, k, c.box(b, k, 1.))


def test_ggn_is_not_finite_step_guarantee():
    # f(w)=w*w, target=.09, loss=.5*(f-target)^2
    w = .1
    error = w*w - .09
    a = c.line(-2*w*error, (2*w)**2, 1.)
    assert_allclose(a, .4)
    assert -2*w*error*a - .5*(2*w*a)**2 > 0
    assert ((w + a)**2 - .09)**2 > error**2


def test_box_kkt_and_singular_cases():
    rng = np.random.default_rng(52)
    for rank, scale in product([0, 1, 2, 6], [1e-12, 1., 1e12]):
        for _ in range(60):
            z = rng.normal(size=(rank, 2))
            k = z.T @ z
            b = rng.normal(size=2)
            a = c.box(scale*b, scale*k, .7)
            assert np.all((a >= 0) & (a <= .7))
            # Directional derivative toward every vertex must be nonpositive.
            assert max((b-k@a) @ (v-a) for v in product([0, .7], repeat=2)) < 2e-12
    assert_allclose(c.box(np.ones(2), np.eye(2), 0), 0.)
    for bad in (np.diag([1., -1]), np.full((2, 2), np.nan), np.array([[1., 2], [2, 1]])):
        with pytest.raises(ValueError):
            c.box(np.ones(2), bad, 1.)


@pytest.mark.parametrize("m", [np.zeros((5, 3)), np.diag([3., 3., 1., 0.]),
                                np.outer([1., 2., 3.], [3., 5., 7., 8.]),
                                np.random.default_rng(22).normal(size=(9, 6))])
def test_polar_recovery_and_budget(m):
    d = c.bands(m)
    assert_allclose(d.sum(0), c.polar(m), atol=1e-14)
    assert_allclose(d[0].T @ d[1], 0., atol=1e-14)
    assert np.linalg.norm(c.combine([.5, .8], d), 2) <= .8 + 1e-14
    if m.shape == (4, 4):
        assert_allclose(d[0], np.diag([1., 1., 0., 0.]))


@pytest.mark.parametrize("visits", [1, 2, 5])
def test_adjoint_jacobian_and_explicit_hessian(visits):
    rng = np.random.default_rng(148)
    x = rng.normal(size=(8, 4))
    w = .4 * rng.normal(size=(4, 4))
    readout = rng.normal(size=(4, 6))
    directions = rng.normal(size=(2, 4, 4))
    states, z = c.forward(x, w, readout, visits)
    p = c.softmax(z)
    v = rng.normal(size=z.shape)
    j = c.tangent(states, w, readout, directions)
    parts = list(c.separate(states, w, readout, directions))
    assert_allclose(j, sum(parts), atol=1e-13)
    assert_allclose(c.linear(c.adjoint(states, w, readout, v), directions),
                    np.einsum('kij,ij->k', j, v), atol=1e-12)
    def untied(r, d, step):
        h = x
        for t in range(visits):
            h = np.tanh(h @ (w + step*d if t == r else w) + .25*x)
        return h @ readout
    eps = 1e-6
    for r in range(visits):
        for i, d in enumerate(directions):
            diff = (untied(r, d, eps) - untied(r, d, -eps)) / (2*eps)
            assert_allclose(diff, parts[r][i], atol=2e-9)
    def explicit(dz):
        return sum(a @ (np.diag(row) - np.outer(row, row)) @ a.T
                   for a, row in zip(dz.transpose(1, 0, 2), p)) / len(x)
    assert_allclose(c.projected(states, w, readout, directions, p), explicit(j))
    diag = c.projected(states, w, readout, directions, p, "independent")
    assert_allclose(diag, sum(explicit(a) for a in parts))
    # Exactly integrate the independent-sign ablation.
    signed = [c.gram(c.tangent(states, w, readout, directions,
                              np.tile(np.array(s)[:, None], (1, len(x)))), p)
              for s in product([-1., 1.], repeat=visits)]
    assert_allclose(np.mean(signed, axis=0), diag)
    assert_allclose(c.projected(states, w, readout, directions, p, rng=rng, size=len(x)), explicit(j))


def test_finite_population_identity_and_regret():
    from itertools import combinations
    rng = np.random.default_rng(714)
    count, size, cap = 8, 3, .8
    t = rng.normal(size=(count, 3, 2))
    grams = t.transpose(0, 2, 1) @ t
    k = grams.mean(axis=0)
    b = np.array([1., .4])
    optimal = c.box(b, k, cap)
    errors = []
    for rows in combinations(range(count), size):
        estimate = grams[list(rows)].mean(axis=0)
        errors.append(estimate-k)
        a = c.box(b, estimate, cap)
        regret = c.gain(b, k, optimal) - c.gain(b, k, a)
        assert -1e-14 <= regret <= 2 * cap**2 * np.linalg.norm(estimate-k, 2) + 1e-14
    assert_allclose(np.mean(errors, axis=0), 0., atol=1e-14)
    assert_allclose(np.sum(np.square(errors)) / len(errors),
                    (1-size/count) * np.sum((grams-k)**2) / (size*(count-1)))


def test_interior_cost_threshold():
    k = np.array([[3., -.3], [-.3, 1.]])
    b = np.array([1., .7])
    a = c.box(b, k, 1.)
    assert np.all((a > 0.) & (a < 1.))
    ray = np.full(2, c.line(b.sum(), k.sum(), 1))
    cos_sq = b.sum()**2 / (k.sum() * (b @ np.linalg.solve(k, b)))
    assert_allclose(c.gain(b, k, ray) / c.gain(b, k, a), cos_sq)
    trial = np.array([.35, .58])
    regret = c.gain(b, k, a) - c.gain(b, k, trial)
    assert_allclose(regret, .5 * (a-trial) @ k @ (a-trial))
    threshold = (1-regret/c.gain(b, k, a)) / cos_sq
    assert_allclose(c.gain(b, k, trial) / threshold, c.gain(b, k, ray))


def test_terminal_gradient_and_diagonal_bias():
    rng = np.random.default_rng(409)
    x = rng.normal(size=(17, 8))
    w = rng.normal(size=(8, 8)) / 3
    readout = rng.normal(size=(8, 5))
    y = c.softmax(rng.normal(size=(17, 5)))
    states, z = c.forward(x, w, readout, 4)
    p = c.softmax(z)
    g = c.adjoint(states, w, readout, (p-y)/len(x))
    d = c.bands(g)
    k = c.projected(states, w, readout, d, p)
    independent = c.projected(states, w, readout, d, p, "independent")
    assert np.any(np.abs(np.diag(k - independent)) > 1e-6)
    def endpoint(a):
        return c.loss(c.forward(x, w + a*d.sum(axis=0), readout, 4)[1], y)
    assert_allclose((endpoint(1e-5)-endpoint(-1e-5))/2e-5, c.linear(g, d).sum(), rtol=1e-8)
