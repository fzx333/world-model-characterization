"""analysis/rq3_blind25.py (RQ3 stage 19) and the freeze of stage 18's prospective.csv. No run at 25 is needed."""

import sys

import numpy as np
import pytest

from wmh.config import PROJECT_ROOT

pd = pytest.importorskip("pandas")
pytest.importorskip("matplotlib")
sys.path.insert(0, str(PROJECT_ROOT / "analysis"))
import rq3_blind25 as b  # noqa: E402
import rq3_fidelity_model as m  # noqa: E402


def test_committed_predictions_are_frozen():
    assert m.sha256(m.FROZEN) == m.FROZEN_SHA
    p = b.frozen_predictions().set_index(["set", "cell", "model"])
    assert p.source[("oab15", "1+2+22", b.COV)] == "committed" and p.pred[("oab15", "1+8+16", b.K)] == 0.3438
    assert p.source[("loops", "1+2+22", b.K)] == "added" and p.source[("loops", "1+2+22", b.COV)] == "committed"
    d = lambda s, x: p.pred[(s, "1+2+22", x)] - p.pred[(s, "1+8+16", x)]
    assert d("oab15", b.COV) == pytest.approx(-0.0171) and d("oab15", b.K) == pytest.approx(-0.0638)
    assert d("loops", b.COV) == pytest.approx(-0.0059) and d("loops", b.K) == pytest.approx(-0.0463)


def test_added_predictions_reproduce_from_the_stage18_cells():
    cells = pd.read_csv(m.FROZEN.parent / "cells.csv")
    n = cells[cells["set"].isin(b.DECISION)].groupby("set").size().to_dict()
    if n != {"oab15": 17, "loops": 30}:
        pytest.skip("cells.csv has more cells than at stage 18")
    for (s, model), cs in b.prediction_recipe(cells).items():
        for c, v in cs.items():
            assert v == pytest.approx(b.ADDED[s][model][c], abs=6e-4)


def test_rebuild_never_touches_an_existing_prospective_csv(tmp_path, capsys):
    path, pro = tmp_path / "prospective.csv", pd.DataFrame({"set": ["loops"], "pred": [0.123456]})
    assert m.freeze_prospective(pro, path) == path and "0.1235" in path.read_text()   # written once
    stamp = path.stat().st_mtime_ns
    assert m.freeze_prospective(pro, path) == path and capsys.readouterr().out == ""   # same table: silent
    m.freeze_prospective(pro.assign(pred=0.9), path)                                   # another table: kept, warned
    assert path.stat().st_mtime_ns == stamp and "0.1235" in path.read_text() and "frozen" in capsys.readouterr().out


def test_missing_prospective_in_the_committed_place_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "FROZEN", tmp_path / "prospective.csv")
    monkeypatch.setattr(m, "PROJECT_ROOT", tmp_path)
    with pytest.raises(RuntimeError, match="restore"):
        m.freeze_prospective(pd.DataFrame({"x": [1]}), tmp_path / "prospective.csv")


def test_reading_and_verdict():
    p = {b.COV: -0.017, b.K: -0.064}
    assert [b.reading(*ci, p) for ci in ((-0.03, 0.0), (-0.08, -0.05), (-0.07, -0.01), (-0.05, -0.04), (0.0, 0.1))] \
        == ["cov", "k", "both", "neither", "neither"]
    ok, bad = {b.COV: True, b.K: True}, {b.COV: False, b.K: False}
    assert b.verdict("cov", "cov", ok) == f"{b.COV}: passes" and b.verdict("k", "both", bad) == f"{b.K}: contrast only"
    assert b.verdict("cov", "k", ok) == b.verdict("k", "cov", ok) == "seeds disagree"
    assert b.verdict("both", "k", ok) == "not told apart" and b.verdict("neither", "cov", ok) == "neither"


def _values(diff, sd=0.01, scenes=15, name="oab15", seeds=(0, 1), seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(scenes):
        for s in seeds:
            base = 0.3 + 0.02 * np.sin(i)
            e = sd * rng.normal()
            rows += [{"set": name, "workload": f"{name}{i}", "seed": s, "kind": k, "budget": 25.0, "y": base + off}
                     for k, off in ((b.CELLS["1+2+22"], diff + e), (b.CELLS["1+8+16"], 0.0))]
    return pd.DataFrame(rows)


def test_tables_read_the_two_seed_mean_and_seed0_levels():
    preds = b.frozen_predictions()
    v = b.at25(pd.concat([_values(-0.064), _values(-0.006, scenes=20, name="loops", seeds=(0,)),
                          _values(-0.064, scenes=5, name="oab5", seeds=(0,))], ignore_index=True))
    t = b.tables(v, preds)
    c = t["contrast"].set_index(["set", "seeds"])
    assert set(c.index) == {("oab15", "0"), ("oab15", "0+1"), ("loops", "0"), ("oab20", "0")} and c.scenes[("oab20", "0")] == 20
    assert c.reading[("oab15", "0+1")] == "k" and c.reading[("loops", "0")] == "cov"
    vd = t["verdict"].set_index("set")
    assert vd.decision_seeds.to_dict() == {"oab15": "0+1", "loops": "0"}
    assert set(t["levels"][t["levels"].model == b.K].source) == {"committed", "added"}
    lv = t["levels"]
    assert np.allclose(lv[lv["set"] == "oab15"].obs_sd.notna(), True) and lv.ok.dtype == bool
    assert b.tables(v[v["set"] != "loops"], preds)["verdict"]["set"].tolist() == ["oab15"]    # a set still to come
    assert b.tables(v[v.seed == 0], preds)["verdict"]["set"].tolist() == ["loops"]             # oab15 needs both seeds


def test_power_separates_a_wide_gap_and_not_a_narrow_one():
    wide, narrow = b.power(0.03, 15, 0.05, draws=4000), b.power(0.12, 15, 0.05, draws=4000)
    assert wide["p_told_apart"] > 0.9 > 0.5 > narrow["p_told_apart"] and narrow["p_both"] > 0.4
    assert sum(wide.values()) == pytest.approx(1)
