"""analysis/rq3_lingbot17.py (RQ3 stage 20): the own-seed session table, the reading rule, power. No run needed."""

import sys

import numpy as np
import pytest

from wmh.config import PROJECT_ROOT

pd = pytest.importorskip("pandas")
pytest.importorskip("matplotlib")
sys.path.insert(0, str(PROJECT_ROOT / "analysis"))
import rq3_lingbot17 as m  # noqa: E402


def test_reading():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, 40)
    x = (x - x.mean()) / x.std(ddof=1)             # mean 0, sd 1
    assert m.reading(x * 0.05 - 0.05)[0] == "shown < 0"
    assert m.reading(x * 0.05 + 0.05)[0] == "shown > 0"
    assert m.reading(x * 0.05)[0] == "equivalent"
    assert m.reading(np.r_[np.full(8, -0.028), 0.0, 0.0])[0] != "no difference shown"
    assert m.reading(x * 0.4)[0] == "no difference shown"
    y = np.r_[np.full(18, -0.05), [0.5, 0.4]]      # 90% on the mean's side is false: the mean is positive here
    assert m.reading(y)[0] in ("no difference shown", "equivalent")


def test_same_direction_needs_side_and_size():
    # 9/10 negative, mean <= -0.02, CI containing 0
    x = np.r_[np.full(9, -0.06), 0.28]
    lo, hi = m.r.t_ci(x)
    assert lo < 0 < hi and m.reading(x)[0] == "same direction, not shown"


def test_verdict():
    assert m.verdict("shown < 0", "shown < 0") == "the rule carries" == m.verdict("shown < 0", None)
    assert m.verdict("shown < 0", "shown > 0") == "seeds disagree" == m.verdict("shown > 0", "shown < 0")
    assert m.verdict("equivalent", "no difference shown") == "no gain at 17"
    assert m.verdict("shown > 0", "equivalent") == "recency beats the rule"
    assert m.verdict("shown < 0", None, ("shown < 0", "shown > 0")) == "the rule carries (path-dependent)"
    assert m.verdict("shown < 0", None, gates_ok=False) == "gate failed"
    assert m.verdict("same direction, not shown", "shown < 0") == "not told apart"


def _fid(seeds, effect, sd=0.0, extra=(), prefix="rq2_loop_", policies=(m.SW17, m.SPREAD)):
    rng = np.random.default_rng(1)
    rows = []
    for i, s in enumerate(seeds):
        w = f"{prefix}{i}"
        for p in policies:
            for c in range(0, 38):
                v = 0.0 if c <= 17 else 0.4 + (effect + sd * rng.normal() if p == m.SPREAD else 0.0)
                rows.append({"model": "lingbot", "mode": "clean", "policy": p, "workload": w, "seed": s, "ref_seed": s,
                             "ref_policy": "full", "ref_exp": "rq2_sweep" if s == 0 else "rq3_lingbot17", "chunk": c, "lpips": v, "psnr": 30.0})
    return pd.DataFrame(rows)


def test_sessions_and_contrast_own_seeds_and_seed0():
    own = pd.concat([_fid([1 + i for i in range(20)], -0.06, 0.02),
                     _fid([21 + i for i in range(20)], -0.06, 0.02, prefix="rq3_oab_")])
    seed0 = _fid([0] * 20, -0.10, 0.02)
    new = pd.concat([own, seed0[seed0.policy == m.SPREAD]], ignore_index=True)
    base = seed0[seed0.policy == m.SW17]
    f = m.curves(new, base)
    assert set(f["set"]) == {"own", "seed0"}
    c = m.contrast_table(f).set_index(["window", "set"])
    main = c.loc["18-37"]
    assert main.sessions["own"] == 40 and main.sessions["own_loops"] == 20 and main.sessions["seed0"] == 20
    assert main.diff_mean["own"] == pytest.approx(-0.06, abs=0.01) and main.diff_mean["seed0"] == pytest.approx(-0.10, abs=0.01)
    assert main.reading["own"] == "shown < 0" and main.sessions["loops_mean"] == 20
    ck = m.checks(new, base, f)
    assert (ck.value == 0).all()
    s = m.seed_effect(f).set_index("window").loc["18-37"]
    assert s.shift_mean == pytest.approx(0.04, abs=0.015)


def test_seed0_rows_of_the_regression_repeat_stay_out_of_the_contrast():
    # the sw17 seed-0 repeat in `runs` must not join the seed-0 session (the baseline's copy is used)
    seed0 = _fid([0] * 3, -0.1)
    new = pd.concat([seed0[seed0.policy == m.SPREAD], seed0[seed0.policy == m.SW17]], ignore_index=True)
    f = m.curves(new, seed0[seed0.policy == m.SW17])
    assert len(f[(f["set"] == "seed0") & (f.kind == "sw17") & (f.workload == "rq2_loop_0")]) == 38


def test_p_shown_shared_seed_is_over_confident_and_own_seeds_are_not():
    own, _ = m.p_shown(0.0, 20, 0.05, 0.04, 0.0, shared=False)
    shared, _ = m.p_shown(0.0, 20, 0.05, 0.04, 0.0, shared=True)
    own_w = m.p_shown(0.0, 20, 0.05, 0.04, 0.0, shared=False)[1]
    shared_w = m.p_shown(0.0, 20, 0.05, 0.04, 0.0, shared=True)[1]
    assert own + own_w < 0.07 and shared + shared_w > 0.15
    assert m.p_shown(-0.08, 40, 0.05, 0.04, 0.0, shared=False)[0] > 0.99
