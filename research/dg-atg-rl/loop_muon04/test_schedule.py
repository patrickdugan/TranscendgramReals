"""Unit checks use synthetic traces and dedicated smoke seeds only."""
import copy

import schedule as s
from schedule import tr
import verify as v
import numpy as np
import pytest


def traces():
    return [dict(root=r, panel=p, cycles=[tr.BUDGET//2, tr.BUDGET//2, 1],
                 coefs=[[.16, .08], [.01, .005]]) for r in s.FIT for p in tr.PANELS]


def test_log_interpolation_and_extension():
    curve = s.pooled(traces())
    np.testing.assert_allclose(curve[0], [.16, .08])
    np.testing.assert_allclose(curve[s.KNOTS.index(.25)], [.04, .02])
    np.testing.assert_allclose(curve[-1], [.01, .005])
    logs = np.log(curve)
    for i, t in enumerate(s.KNOTS):
        np.testing.assert_allclose(s.rates(logs, int(t*tr.BUDGET)), curve[i])
    np.testing.assert_allclose(s.rates(logs, int(.375*tr.BUDGET)), [.02, .01])
    with pytest.raises(ValueError):
        s.rates(logs, -1)


def test_fit_requires_balanced_traces():
    a = traces()
    a[0]["coefs"][0][0] = 0.
    np.testing.assert_allclose(s.pooled(a), s.pooled(traces()))
    with pytest.raises(ValueError):
        s.pooled(a[:-1])
    with pytest.raises(ValueError):
        s.pooled([*a[:-1], a[0]])
    a[0]["coefs"][0][0] = np.nan
    with pytest.raises(ValueError):
        s.pooled(a)


def test_rms_scalar_controls_and_equal_search():
    curve = s.pooled(traces())
    grid = s.grid(curve)
    center = {f: grid[f+"_07"] for f in s.FAMILIES}
    assert len(grid) == 36
    for f in ("muon", "ns5"):
        np.testing.assert_allclose(np.array(center[f]["table"]).ravel()**2,
                                   (curve**2) @ [.25, .75])
    full = {**grid, **s.grid(curve, center)}
    for f in s.FAMILIES:
        entries = [v for v in full.values() if v["family"] == f]
        assert len(entries) == len({str(v["table"]) for v in entries}) == 16
        assert all(np.max(v["table"]) <= .25 for v in entries)


def test_fresh_splits():
    roots = set(s.FIT+s.DEV+s.TEST)
    assert len(roots) == 32
    assert roots.isdisjoint(tr.DEV+tr.TEST)
    assert roots.isdisjoint(tr.base.DEV) and roots.isdisjoint(tr.base.TEST)


def test_tuning_uses_only_complete_development_runs():
    configs = s.grid(s.pooled(traces()))
    rows = [dict(root=root, panel=p, name=name, loss=int(name[-2:]), used=tr.BUDGET,
                 overflow=1, steps=30) for root in s.DEV for p in tr.PANELS for name in configs]
    assert all(k.endswith("_00") for k in s.select(configs, rows)[1].values())
    rows[0]["root"] = -1
    with pytest.raises(ValueError):
        s.select(configs, rows)


def test_no_future_clock_information():
    root = 112302
    w, teacher, rd = tr.base.model(root, "rotation")
    cfg = s.candidate("two", s.pooled(traces()), 1., 0.)
    x, y = (s.initialize(w, root, cfg) for _ in range(2))
    assert not np.shares_memory(x["m"], y["m"])
    for j in (0, 1):
        batch = tr.base.data(root, j, teacher, rd)
        for state, elapsed in ((x, tr.BUDGET//4), (y, tr.BUDGET//2)):
            s.advance(state, batch, rd, iter((0, elapsed)).__next__)
    assert x["coefs"][0] == y["coefs"][0]
    np.testing.assert_allclose(x["coefs"][1], [.04, .02])
    np.testing.assert_allclose(y["coefs"][1], [.01, .005])
    old = y["w"].copy()
    s.advance(y, batch, rd, iter((0, 1)).__next__)
    assert np.array_equal(y["w"], old) and len(y["coefs"]) == 2


def test_independent_schedule_audit_detects_drift():
    grid = s.grid(s.pooled(traces()))
    configs = {f: grid[f+"_07"] for f in s.FAMILIES}
    configs.update(s.controls())
    clock = iter(range(0, 100*tr.BUDGET, tr.BUDGET//4)).__next__
    rows = s.run_cell(112303, "positive", configs, clock, True)
    assert len({row["losses"]["initial"] for row in rows}) == 1
    for row in rows:
        v.check_row(row, configs[row["name"]], 4)
    changed = copy.deepcopy(rows[0])
    changed["coefs"][1][1] *= .9
    with pytest.raises(AssertionError):
        v.check_row(changed, configs["two"], 4)
    changed = copy.deepcopy(rows[0])
    changed["cycles"][1] += 300
    with pytest.raises(ValueError):
        v.check_row(changed, configs["two"], 4)


def test_gate_excludes_descriptive_arm_and_keeps_seed_clusters():
    a = np.random.default_rng(23).normal(size=(24, 3, 5))
    a[:, :, 0] -= 3.
    a[:, :, -1] -= 4.
    one, twice = v.compare(a), v.compare(np.tile(a, (1, 2, 1)))
    assert "passes" not in one["constant03"]
    for arm in v.PRIMARY:
        assert one[arm]["passes"]
        assert np.isclose(one[arm]["upper"], twice[arm]["upper"])
    a[:, :, 3] = a[:, :, 0]
    assert not v.compare(a)["tied"]["passes"]
