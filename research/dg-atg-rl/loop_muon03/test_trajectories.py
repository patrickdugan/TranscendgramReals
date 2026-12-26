"""Design and boundary checks. All generated trajectories use smoke roots only."""
import copy

import audit
import trajectories as tr
import numpy as np
import pytest


def test_search_and_refinement():
    coarse = tr.grid()
    fine = tr.grid({m: coarse[m+"_04"] for m in tr.ARMS[:3]})
    for arm in tr.ARMS[:3]:
        entries = [c for c in {**coarse, **fine}.values() if c["arm"] == arm]
        assert len(entries) == 16
        assert len({str(c["rates"]) for c in entries}) == 16
        for config in entries:
            assert np.max(config["rates"]) <= tr.base.CAP
            if arm == "fixed_two":
                a, b = config["rates"]
                assert a != b
                assert np.isclose(a/b, config["ratio"])
                assert np.isclose(.25*a*a+.75*b*b, config["scale"]**2)


def test_split_and_pairing():
    assert not set(tr.TEST+tr.DEV).intersection(tr.base.DEV)
    assert not set(tr.TEST+tr.DEV).intersection(tr.base.TEST)
    assert len(set(tr.TEST + tr.DEV)) == 28
    w, teacher, rd = tr.base.model(92301, "mixed")
    x, y = tr.base.data(92301, 0, teacher, rd)
    hold, target = tr.validation(92301, teacher, rd, True)
    assert hold.shape == target.shape == (4096, 48)
    assert not np.array_equal(hold[:len(x)], x)
    assert not np.array_equal(hold[:len(x)], tr.validation(92301, teacher, rd, False)[0][:len(x)])
    assert np.array_equal(hold, tr.validation(92301, teacher, rd, True)[0])
    z = tr.c.forward(hold, teacher, rd, tr.base.VISITS)[1]
    np.testing.assert_allclose(target, tr.c.softmax(z))
    assert tr.evaluate(teacher, (hold, target), rd) < tr.evaluate(w, (hold, target), rd)


def test_independent_momentum_and_exact_cut():
    root = 92301
    w, teacher, rd = tr.base.model(root, "rotation")
    x = tr.init(w, tr.candidate("muon", .01), root)
    y = tr.init(w, tr.candidate("fixed_two", .01, 2), root)
    for field in ("w", "m"):
        assert not np.shares_memory(x[field], y[field])
    for t in range(2):
        data = tr.base.data(root, t, teacher, rd)
        for state in (x, y):
            tr.update(state, data, rd, iter((0, tr.BUDGET//2)).__next__)
    assert tr.at(x["cycles"], tr.BUDGET) == 2
    assert np.any(x["w"] != y["w"]) and np.any(x["m"] != y["m"])
    old = copy.deepcopy(x)
    tr.update(x, data, rd, iter((0, 1)).__next__)
    assert np.array_equal(x["w"], old["w"]) and np.array_equal(x["m"], old["m"])
    assert len(x["weights"]) == 3 and len(x["cycles"]) == 3
    assert tr.at(x["cycles"], tr.BUDGET) == 2
    assert tr.at(x["cycles"], 1) == 0


def test_fixed_equal_rates_recover_muon():
    root = 92301
    w, teacher, rd = tr.base.model(root, "positive")
    x = tr.init(w, tr.candidate("muon", .01), root)
    y = tr.init(w, tr.candidate("fixed_two", .01, 1), root)
    for t in range(3):
        batch = tr.base.data(root, t, teacher, rd)
        for state in (x, y):
            tr.update(state, batch, rd, iter((0, 1)).__next__)
        np.testing.assert_allclose(x["w"], y["w"], atol=1e-12)
        np.testing.assert_allclose(x["m"], y["m"], atol=1e-12)


def test_candidate_selection_checks_panel():
    grid = tr.grid()
    rows = [dict(root=r, panel=p, name=n, loss=float(n[-2:]))
            for r in tr.DEV for p in tr.PANELS for n in grid]
    _, winners, _ = tr.pick(grid, rows)
    assert all(n.endswith("_00") for n in winners.values())
    with pytest.raises(ValueError):
        tr.pick(grid, rows[:-1])


def test_cell_log_and_tamper_detection():
    cfg = {m: tr.candidate(m, .01, 2 if m == "fixed_two" else 1) for m in tr.ARMS}
    clock = iter(range(0, 100*tr.BUDGET, tr.BUDGET//4)).__next__
    rows = tr.run_cell(92300, "mixed", cfg, clock, True)
    assert len(rows) == 4
    for row in rows:
        assert row["steps"] == 4 and row["indices"][str(tr.CHECKS[1])] == 2
        audit.check_step_log(row, cfg[row["name"]], 4)
    altered = copy.deepcopy(rows[0])
    altered["coefs"][2][0] *= 2
    with pytest.raises(ValueError):
        audit.check_step_log(altered, cfg["fixed_two"], 4)
    altered = copy.deepcopy(rows[-1])
    altered["used"] += 1
    with pytest.raises(ValueError):
        audit.check_step_log(altered, cfg["tied"], 4)
    with pytest.raises(ValueError):
        audit.index_rows(rows+rows, [92300], tr.ARMS)


def test_budget_and_heldout_gates():
    assert audit.compute_gate([tr.BUDGET, .99*tr.BUDGET])
    assert not audit.compute_gate([.965*tr.BUDGET]*4)
    assert not audit.compute_gate([tr.BUDGET, .975*tr.BUDGET])
    losses = np.zeros((24, 3, 4))
    losses[:, :, 1:] = 1.
    assert all(r["passes"] and r["wins"] == 24 for r in audit.compare(losses).values())
    losses[:, :, -1] = 0
    assert not audit.compare(losses)["tied"]["passes"]


def test_bootstrap_preserves_clusters():
    rng = np.random.default_rng(611)
    v = rng.normal(size=(24, 3, 4))
    a = audit.compare(v)
    b = audit.compare(np.tile(v, (1, 3, 1)))
    for j, name in enumerate(tr.ARMS[1:], 1):
        assert np.isclose(a[name]["delta"], (v[:, :, 0]-v[:, :, j]).mean())
        assert np.isclose(a[name]["upper"], b[name]["upper"])
        assert a[name]["upper"] >= a[name]["marginal95"][1]
