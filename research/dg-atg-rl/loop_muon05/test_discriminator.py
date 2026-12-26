import copy
import itertools

import numpy as np
import pytest
from numpy.testing import assert_allclose

import trial as t
import audit05 as audit


def test_unseen_splits_and_fresh_regimes():
    assert len(set(t.DEV+t.TEST)) == 28
    assert set(t.DEV+t.TEST).isdisjoint(t.tr.DEV+t.tr.TEST)
    assert set(t.DEV+t.TEST).isdisjoint(t.LOCK04["test"]+t.LOCK04["dev"]+t.LOCK04["fit"])
    root = 142001
    models = [t.model(root, p) for p in t.PANELS]
    assert len({m[0].tobytes() for m in models}) == 3
    for w, teacher, rd in models:
        assert_allclose(teacher-w, models[0][1]-models[0][0], atol=1e-15)
        assert_allclose(rd, models[0][2])
        assert not np.array_equal(t.base.data(root, 0, teacher, rd)[0],
                                  t.tr.validation(root, teacher, rd, True)[0][:t.base.N])


def test_permutations_are_deranged_between_visits():
    for seed in range(40):
        idx, perm = t.draw(np.random.default_rng(seed), 1024, 4, 32)
        assert len(set(idx)) == 32
        for row in perm:
            assert np.array_equal(np.sort(row), np.arange(32))
        for col in perm.T:
            assert len(set(col)) == 4


@pytest.mark.parametrize("panel", t.PANELS)
def test_aligned_equals_02_and_independent_equals_occurrence_sum(panel):
    w, teacher, rd = t.model(142001, panel)
    pair = t.base.data(142001, 0, teacher, rd)
    states, _, p, _, _, u = t.base.common(*pair, w, rd, np.zeros_like(w))
    directions = t.c.bands(u)
    estimates = t.estimates(states, w, rd, directions, p, np.random.default_rng(91))
    for i, mode in enumerate(("tied", "independent")):
        reference = t.c.projected(states, w, rd, directions, p, mode, np.random.default_rng(91), 32)
        assert_allclose(estimates[i], reference, atol=1e-13)
    assert not np.allclose(estimates[2], estimates[0])
    assert np.linalg.eigvalsh(estimates).min() >= 0


def test_sham_preserves_self_grams_and_changes_cross_terms_only():
    rng = np.random.default_rng(7)
    y = rng.normal(size=(4, 32, 8, 2))
    _, perm = t.draw(rng, 1024, 4, 32)
    k, diag, sham = t.grams(y, perm)
    shuffled = y[np.arange(4)[:, None], perm]
    def dot(a,b):
        return a.reshape(-1, 2).T@b.reshape(-1, 2)/32
    for r in range(4):
        assert_allclose(dot(y[r], y[r]), dot(shuffled[r], shuffled[r]))
    for parts, target in [(y, k), (shuffled, sham)]:
        cross = sum(dot(parts[i], parts[j]) for i in range(4) for j in range(4) if i != j)
        assert_allclose(target-diag, cross, atol=1e-13)
    assert_allclose(t.grams(y[::-1], perm)[0], k)
    assert not np.allclose(k, sham)


def test_sham_expectation_includes_finite_population_correction():
    y = np.random.default_rng(9).normal(size=(2, 4, 3, 2))
    draws = []
    for order in itertools.permutations(range(4)):
        perm = np.stack((order, np.roll(order, 1)))
        k, diag, sham = t.grams(y, perm)
        draws.append(sham)
    mu, nu = y.mean(axis=1)
    expected = diag + (4*(mu.T@nu+nu.T@mu)-(k-diag))/3
    assert_allclose(np.mean(draws, axis=0), expected, atol=1e-14)
    assert not np.allclose(expected, diag)


def test_same_work_same_sham_draws_different_selected_gram(monkeypatch):
    calls = []
    original = t.grams
    def record(y, perm):
        calls.append((y.shape, perm.copy()))
        return original(y, perm)
    monkeypatch.setattr(t, "grams", record)
    root = 142000
    w, teacher, rd = t.model(root, "turn")
    batch = t.base.data(root, 0, teacher, rd)
    results = [t.update(arm, (.25, 0.), 0, 0, np.random.default_rng(77), batch, w, np.zeros_like(w), rd)
               for arm in t.ADAPT]
    assert len(calls) == 3
    for shape, perm in calls:
        assert shape == (4, 32, 48, 2)
        assert np.array_equal(perm, calls[0][1])
    for j, (_, momentum, a, (b, grams)) in enumerate(results):
        assert_allclose(grams, results[0][3][1])
        assert_allclose(momentum, results[0][1])
        assert_allclose(a, t.c.box(.25*b, grams[j], .25))
    assert not np.allclose(results[0][2], results[1][2])


def test_both_endpoints_and_audit():
    root, panel = 142000, "shear"
    options = {panel:{a: 6 for a in t.ARMS}}
    for n in (20, 32, 40):
        def ticks():
            for j in itertools.count():
                yield 0
                yield t.BUDGET//n
        rows = t.cell(root, panel, options, ticks().__next__)
        for row in rows:
            audit.check_row(row, 6)
            assert row["steps"] == n
            if row["arm"] in t.ADAPT:
                assert len(row["cycles"]) == max(32,n+1)
                assert row["matched_cycles"] == (t.BUDGET//n)*32
        broken = copy.deepcopy(rows[0])
        broken["rates"][1] = [0., 0.]
        with pytest.raises(ValueError):
            audit.check_row(broken, 6)


def test_practical_margin_and_regime_robustness():
    x = np.full((24, 3, 5), .0002)
    assert all(v["passed"] for v in audit.gate(x).values())
    x[:, :, 0] = .00009
    x[:, 0, 1] = -.00001
    x[:, 1:, 1] = .001
    out = audit.gate(x)
    assert not out["matched_loss_independent"]["passed"]
    assert not out["matched_loss_sham"]["passed"]
    assert out["matched_loss_sham"]["lower"] > audit.MARGIN
    assert out["loss_ns5"]["passed"]


def test_development_rejects_cherry_picking():
    rows = [dict(root=r, panel=p, arm=a, idx=i, steps=32, loss=abs(i-6), used=t.BUDGET)
            for r, p, a, i in itertools.product(t.DEV, t.PANELS, t.ARMS, range(12))]
    assert all(v == 6 for arm in t.select(rows)[0].values() for v in arm.values())
    with pytest.raises(ValueError):
        t.select(rows[:-1])
    rows[0]["steps"] = 33
    with pytest.raises(ValueError):
        t.select(rows)
