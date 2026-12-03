"""analysis/rq3_lingbot33_held.py (RQ3 stage 26): configs, kept sets, the interim, the pre-set rule. No run needed."""

import sys

import numpy as np
import pytest

from wmh.config import CONFIG_ROOT, PROJECT_ROOT, expand_experiment, policy_tag

pd = pytest.importorskip("pandas")
pytest.importorskip("matplotlib")
sys.path.insert(0, str(PROJECT_ROOT / "analysis"))
import rq3_lingbot33_held as m  # noqa: E402

LT, GT, EQ, NONE, SAME = "shown < 0", "shown > 0", "equivalent", "no difference shown", "same direction, not shown"


def test_tags_and_seeds_match_the_configs():
    assert {a: policy_tag(c) for a, c in m.CFG.items()} == m.TAGS
    assert all(c["sink"] + c["window"] + c.get("k", 0) == 33 for c in m.CFG.values())
    arms = expand_experiment(CONFIG_ROOT / "experiments" / "rq3_lingbot33_held.yaml")
    assert {s.policy_tag for s in arms} == set(m.TAGS.values())
    held = {(w, s) for w, ss in m.held_seeds((1,)).items() for s in ss}
    assert {(s.workload_name, s.seed) for s in arms} == held and len(held) == m.N
    assert all(m.batch_of(w, s) == 1 for w, s in held) and m.batch_of("rq2_loop_5", 1) is None and m.batch_of("rq2_loop_5", 81) == 2


def test_oldest_tie_keeps_coverage_and_a_long_recent_run():
    """The premise of T: ties to the oldest keep 1+2+30's coverage exactly, with about 1+16+16's recent run."""
    keys = list(m.held_seeds((1,)).items())[:3]
    hist = {a: {(w, s[0]): m.simulate(c, w, s[0], m.CHUNKS) for w, s in keys} for a, c in m.CFG.items()}
    k = m.kept_table(hist)
    k = k[k.window == "W"].set_index("arm")
    assert k.loc["1+2+30 oldest-tie", "ratio_to_1+2+30"] == pytest.approx(1.0)
    assert k.loc["1+16+16", "ratio_to_1+2+30"] < 1.03
    assert abs(k.loc["1+2+30 oldest-tie", "contiguous_recent_mean"] - k.loc["1+16+16", "contiguous_recent_mean"]) < 1.5
    assert k.loc["1+2+30", "contiguous_recent_mean"] < 7 and k.loc["1+2+30 oldest-tie", "distinct_sets_at_end"] == 1


def test_verdicts():
    assert m.rule_verdict(LT) == "the spread rule beats sink_window at 33" and m.rule_verdict(NONE, no_room=True).endswith("(no room)")
    assert m.window_verdict(LT, LT) == "the longest window at no coverage cost beats 1+2+30 and sink_window at 33"
    assert m.window_verdict(GT, LT).startswith("1+2+30 beats 1+16+16") and m.window_verdict(LT, NONE).startswith("1+16+16 beats 1+2+30;")
    assert m.window_verdict(EQ, LT) == "1+16+16 equivalent to 1+2+30 (within ±0.03); 1+16+16 beats sink_window"
    assert m.window_verdict(NONE, SAME) == "1+16+16 and 1+2+30 not told apart; against sink_window not shown"
    assert m.window_verdict(LT, LT, no_room=True) == m.window_verdict(LT, LT) and m.window_verdict(LT, LT, (LT, GT)).endswith("(path-dependent)")
    assert m.tie_verdict(LT).startswith("ties to the oldest beat") and m.tie_verdict(EQ).startswith("the tie-break doesn't matter")


def _fid(offsets, batches=(1,), sd=0.02, rng_seed=1):
    rng, rows = np.random.default_rng(rng_seed), []
    for w, ss in m.held_seeds(batches).items():
        for s in ss:
            for a in offsets:
                e = offsets[a] + sd * rng.normal()
                for c in range(61):
                    lp = 0.0 if c < 34 else (0.03 if c == 34 else 0.3) + (e if c >= 35 else 0)
                    rows.append({"model": "lingbot", "mode": "clean", "policy": m.TAGS[a], "workload": w, "seed": s, "ref_seed": s,
                                 "ref_policy": "full", "ref": f"{m.REF_EXP}/lingbot/{w}/full/clean-seed{s}", "chunk": c, "lpips": lp})
    return pd.DataFrame(rows)


def test_interim_and_final():
    good = {"w16": -0.03, "w2": 0.0, "w2o": -0.03, "sw33": 0.05}
    f1 = m.curves(_fid(good))
    assert m.stage(f1) == "interim" and not m.futility(f1)["stop"]
    flat = m.curves(_fid({"w16": 0.01, "w2": 0.0, "w2o": 0.01, "sw33": 0.05}))
    assert m.futility(flat)["stop"]
    one = m.curves(_fid({"w16": 0.01, "w2": 0.0, "w2o": -0.02, "sw33": 0.05}))
    assert not m.futility(one)["stop"]                                    # T alone keeps it going
    f = m.curves(_fid(good, (1, 2)))
    assert m.stage(f) == "final" and m.stage(f[f.batch == 2]) == "incomplete"
    c = m.contrast_table(f, "final")
    d = c[c.decides].set_index("row")
    assert sorted(d.index) == ["D1", "H", "R", "T"] and set(d.units) == {40}          # scene means of two sessions
    assert d.loc["H"].reading == LT and d.loc["R"].reading == LT and d.loc["T"].reading == LT and d.loc["D1"].reading == LT
    assert d.loc["H"].diff_mean == pytest.approx(-0.03, abs=0.01)
    assert {"batch1", "batch2", "own_loops", "own_oab"} <= set(c["set"])
    ci = m.contrast_table(f1, "interim")
    assert set(ci[ci.decides].units) == {40} and "batch1" not in set(ci["set"])


def test_power_rows_and_futility_cost():
    p = m.power_table(draws=2000)
    h0 = p[(p.row == "H") & (p.effect == 0) & (p.noise_share == 0.6)].iloc[0]
    assert 0.4 < h0.p_stop_interim < 0.6 and h0.p_shown_final < 0.06
    h = p[(p.row == "H") & (p.effect == -0.03) & (p.noise_share == 0.6)].iloc[0]
    assert h.p_stop_interim < 0.02 and h.p_shown_final > h.p_shown_40_only
    assert (p[p.row.isin(["R", "D1"])].p_stop_interim == 0).all()
