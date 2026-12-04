"""analysis/rq3_quality.py A2 rule plumbing on synthetic eval.json files (no GPU, no real runs)."""

import json
import sys

import numpy as np
import pandas as pd
import pytest

from wmh.config import PROJECT_ROOT

sys.path.insert(0, str(PROJECT_ROOT / "analysis"))
q = pytest.importorskip("rq3_quality")


def _run(root, model, wl, tag, seed, level, rng):
    d = root / model / wl / tag / f"clean-seed{seed}"
    d.mkdir(parents=True)
    chunks = range(61) if "loop" in wl else range(241)
    vals = {m: {str(c): level + rng.normal(0, 0.01) for c in chunks}
            for m in ("bg_clip_first", "imaging_quality", "sc_clip_first", "aesthetic_quality", "background_consistency",
                      "subject_consistency", "flow_top5")}
    (d / "eval.json").write_text(json.dumps({"wbench": {"chunks": vals}}))


def test_a2_rows_and_verdict(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    monkeypatch.setattr(q, "A2_ARMS", {
        ("lingbot", 33): {"rule": [("s25", "R"), ("s26", "R")], "sw": [("s25", "S"), ("s26", "S")],
                          "full": [("f23", "full"), ("f26", "full")]},
        ("matrixgame", 9): {"rule": [("ret", "R")], "sw": [("sweep", "S"), ("ret", "S")], "full": [("sweep", "full")]},
    })
    monkeypatch.setattr(q, "EXPECTED_UNITS", 6)
    for i in range(6):
        wl = f"rq2_loop_{i}" if i < 3 else f"rq2_oab_{i}"
        for root, seed in (("s25", i), ("s26", i + 40)):
            _run(tmp_path, "lingbot", wl, "R", seed, 0.80, rng)       # rule = sw: equivalent
            _run(tmp_path, "lingbot", wl, "S", seed, 0.80, rng)
        _run(tmp_path, "lingbot", f"x_{i}", "R", 99, 0.5, rng)          # unpaired: dropped
        for seed in (i, i + 40):
            _run(tmp_path, "lingbot", wl, "full", seed, 0.70, rng)
        # Matrix-Game: rule higher by 0.1 on everything; seed 1 runs are ignored
        _run(tmp_path, "matrixgame", wl, "R", 0, 0.70, rng)
        _run(tmp_path, "matrixgame", wl, "R", 1, 0.0, rng)
        _run(tmp_path, "matrixgame", wl, "S", 0, 0.60, rng)
        _run(tmp_path, "matrixgame", wl, "full", 0, 0.65, rng)
    # all synthetic runs live under one root: point every root name at it
    monkeypatch.setattr(q, "A2_ARMS", {k: {a: [("", t) for _, t in v] for a, v in arms.items()} for k, arms in q.A2_ARMS.items()})
    sv = q.a2_scene_values(tmp_path)
    assert set(zip(sv.model, sv.budget)) == {("lingbot", 33), ("matrixgame", 9)}
    lb = sv[sv.model == "lingbot"]
    assert len(lb) == 6 and (lb.sessions == 2).all()            # two sessions per scene, unpaired x_* dropped
    assert (sv[sv.model == "matrixgame"].sessions == 1).all()
    margins = pd.DataFrame([{"model": m, "metric": k, "margin": 0.02} for m in ("lingbot", "matrixgame")
                            for k in q.PRIMARY + q.SECONDARY[m] + q.CHECK])
    rows = q.a2_rows(sv, margins)
    dec = rows[rows.decides].set_index(["model", "metric"])
    assert dec.loc[("lingbot", "imaging_quality"), "reading"] == "equivalent"
    assert dec.loc[("matrixgame", "bg_clip_first"), "reading"] == "shown > 0"
    assert dec.loc[("matrixgame", "bg_clip_first"), "mean"] == pytest.approx(0.1, abs=0.01)
    v = q.a2_verdict(rows).set_index("model")
    assert v.loc["lingbot", "quality_verdict"].startswith("no frame-quality difference")
    assert v.loc["matrixgame", "drift_verdict"] == "the rule stays closer to the opening view (motion differs)"
    assert v.units_ok.all()
