"""analysis/rq3_fidelity_model.py (RQ3 stage 18): kept-set statistics, protocol and rules, on synthetic data only."""

import sys

import numpy as np
import pytest

from wmh.config import PROJECT_ROOT

pd = pytest.importorskip("pandas")
pytest.importorskip("matplotlib")
sys.path.insert(0, str(PROJECT_ROOT / "analysis"))
import rq3_fidelity_model as m  # noqa: E402


def test_chunk_stats():
    s = m.chunk_stats([0, 10, 30, 38, 39], 40, [20, 10])
    assert s["old"] == 1                      # 10 (age 30); 30 is 10 back, chunk 0 doesn't count
    assert s["c20"] == 0 and s["c40"] == 1    # c-20 = 20 is not kept, c-40 = 0 is
    assert s["exact"] == 1 and s["pose2"] == 1 and s["pdist"] == 0
    assert m.chunk_stats(range(40), 40, None)["cov"] == 0 and "exact" not in m.chunk_stats([0], 5, None)


def test_window_kept_is_sink_window():
    assert m.window_kept(3, 10) == [0, 7, 8, 9] and m.window_kept(30, 10) == list(range(10))


def _cells(k_slope=-0.01, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for s, base in (("oab15", 0.54), ("loops", 0.60)):
        for kind, b, w in [("sink_window", b, b - 1) for b in (5, 9, 17, 33)] + \
                [("gap_scene", 9, 4), ("gap_scene_k6", 9, 2), ("gap_scene", 17, 8), ("gap_scene_k12", 17, 4),
                 ("gap_scene_k14", 17, 2), ("gap_scene_k30", 33, 2), ("gap_scene", 33, 16), ("gap_scene_k24", 33, 8),
                 ("gap_scene_k28", 33, 4)]:
            k = 0 if kind == "sink_window" else b - 1 - w
            rows.append({"set": s, "kind": kind, "budget": b, "B": b, "w": w, "k": k, "old": k, "cov": 20 / (1 + k) + rng.uniform(0, 1),
                         "exact": rng.uniform(), "pose2": rng.uniform(), "pdist": rng.uniform(0, 9),
                         "c20": rng.uniform(), "c40": rng.uniform(), "y": base + k_slope * k + noise * rng.normal()})
    c = pd.DataFrame(rows)
    c["test"] = [(a, b) in m.TEST for a, b in zip(c.kind, c.budget)]
    return c


def test_selection_never_sees_stage17():
    a = _cells(noise=0.02)
    b = a.copy()
    b.loc[b.test, "y"] = 5.0                  # whatever stage 17 measured
    ta, tb = m.model_table(a), m.model_table(b)
    assert m.select(ta) == m.select(tb)
    assert np.allclose(ta.lobo, tb.lobo) and np.allclose(ta.train_rmse, tb.train_rmse)
    assert list(ta.beta) == list(tb.beta) and not np.allclose(ta.test_rmse, tb.test_rmse)


def test_model_table_recovers_a_k_law():
    t = m.model_table(_cells())
    k = t[(t.model == "k") & (t["mode"] == "separate")]
    assert (k.lobo < 1e-9).all() and (k.test_rmse < 1e-9).all()
    assert set(t[t["mode"] == "pooled"].model) == set(m.MODELS)
    ok = lambda name: {"k", "old"} & set(name.split("+"))      # `old` equals k in these cells
    assert ok(m.select(t)) and all(ok(m.set_best(t, s)) for s in m.DECISION)
    assert set(t[t.model == "c20"]["set"]) == {"loops"} and t[t.model == "c20"].sel_lobo.isna().all()


def test_contrasts_and_tolerance():
    c = _cells()
    obs = pd.DataFrame({"mean": [0.02, 0.06, -0.14], "lo": [-0.01, 0.04, -0.24], "hi": [0.05, 0.08, -0.04]},
                       index=["W1/L1", "W2/L2", "W3/L3"])
    t = m.contrasts(c, {s: obs for s in m.DECISION})
    k = t[(t.model == "k") & (t["set"] == "oab15")].set_index("row")
    assert np.allclose(k.pred, [0.02, 0.06, -0.14]) and k.ok.all()
    assert k.tol["W1/L1"] == pytest.approx(m.EQ_BAND) and k.tol["W3/L3"] == pytest.approx(0.10)  # half the CI when wider
    look = t[(t.model == "lookup") & (t["set"] == "oab15")].set_index("row")
    assert (look.pred == 0).all() and not look.ok["W2/L2"]


def test_scene_errors_and_s3():
    c = _cells()
    scene = pd.concat([c.assign(workload=f"w{i}", seed=0, y=c.y + 0.01 * i) for i in range(6)], ignore_index=True)
    assert m.scene_errors(scene, ("k",), "oab15").max() < 1e-9
    st = m.scene_test(scene, m.model_table(c), {"oab15": "k", "loops": "k"})
    assert (st.model_better == 6).all() and (st["diff"] < 0).all()


def test_gain_and_permutation():
    rows = [{"set": "oab15", "workload": f"w{i}", "seed": s, "kind": k, "budget": 9, "y": 0.5 + (0.01 * i if k != "sink_window" else 0)}
            for i in range(6) for s in (0, 1) for k in [*m.GAIN_SPLITS["oab15"], "sink_window"]]
    g = m.gains(pd.DataFrame(rows), "oab15")
    assert list(g.columns) == ["workload", "seed0", "seed1", "mean"] and np.allclose(g["mean"], 0.01 * np.arange(6))
    x = np.arange(12.0)
    assert m.perm_p(x, x, n=500) < 0.01 and m.loso_r2(x, 2 * x + 1) == pytest.approx(1)
    rng = np.random.default_rng(1)
    assert m.perm_p(x, rng.normal(size=12), n=500) > 0.01


def test_prospective_cells_are_unrun():
    run = {("oab15", 9, 6), ("oab15", 17, 12), ("oab15", 17, 2)}      # stages 12-15 ran these on the out-and-back scenes
    assert not {("oab15", b, w) for b, w in m.PROSPECTIVE["oab15"]} & run
    assert not {(b, w) for b, w in m.PROSPECTIVE["loops"]} & {(9, 4), (9, 2), (17, 8), (17, 4), (17, 1), (33, 2), (33, 4), (33, 8), (33, 16)}
