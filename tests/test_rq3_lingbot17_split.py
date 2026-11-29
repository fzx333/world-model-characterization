"""analysis/rq3_lingbot17_split.py (RQ3 stage 21): the four-arm session table, Holm readings, verdict, gates. No run needed."""

import sys

import numpy as np
import pytest

from wmh.config import PROJECT_ROOT, policy_tag

pd = pytest.importorskip("pandas")
pytest.importorskip("matplotlib")
sys.path.insert(0, str(PROJECT_ROOT / "analysis"))
import rq3_lingbot17_split as m  # noqa: E402


def test_tags_match_the_configs():
    assert {a: policy_tag(c) for a, c in m.CFG.items()} == m.TAGS
    assert all(c["sink"] + c["window"] + c.get("k", 0) == 17 for c in m.CFG.values())
    assert len(m.seeds_map()) == m.N and sorted(m.seeds_map().values()) == list(range(1, m.N + 1))


def test_t_p_and_holm():
    # t quantiles of the analysis table: two-sided p 0.05 at df 39 and 19
    for df in (19, 39):
        assert 1 - m.t_cdf(m.r.T975[df], df) == pytest.approx(0.05, abs=5e-4)
    assert 1 - m.t_cdf(2.331, 39) == pytest.approx(0.025, abs=2e-4)          # Holm's first step, used by power_table
    assert m.holm([0.03, 0.04]) == [0.06, 0.06] and m.holm([0.04, 0.01]) == [0.04, 0.02]
    assert m.t_p(np.r_[np.full(5, 0.1), np.full(5, -0.1)]) == pytest.approx(1.0)


def test_reading_uses_the_given_p():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, 40)
    x = (x - x.mean()) / x.std(ddof=1)
    y = x * 0.06 - 0.022                           # p ~ 0.026: shown alone, not after doubling
    p = m.t_p(y)
    assert 0.02 < p < 0.03
    assert m.reading(y, p)[0] == "shown < 0" and m.reading(y, 2 * p)[0] != "shown < 0"
    assert m.reading(x * 0.03, m.t_p(x * 0.03))[0] == "equivalent"
    assert m.reading(x * 0.4, m.t_p(x * 0.4))[0] == "no difference shown"


def test_verdict():
    a, b = (m.name(*x) for x in m.DECISION)
    assert a == "1+8+8 - 1+2+14" and b == "1+4+12 - 1+2+14"
    assert m.verdict({a: "shown < 0", b: "shown > 0"}).startswith("more recent context helps: 1+8+8")
    assert m.verdict({a: "shown > 0", b: "equivalent"}).startswith("the 2-chunk window holds")
    assert m.verdict({a: "equivalent", b: "equivalent"}) == "the window doesn't matter (2-8)"
    assert m.verdict({a: "equivalent", b: "no difference shown"}) == "not told apart"
    assert m.verdict({a: "shown > 0", b: "equivalent"}, {a: ("shown < 0", "shown > 0")}).endswith("(path-dependent)")
    assert m.verdict({a: "shown < 0", b: "shown < 0"}, gates_ok=False) == "gate failed"


def _fid(arms, exp, offsets, sd=0.02, ref_exp="rq3_lingbot17", rng_seed=1):
    rng = np.random.default_rng(rng_seed)
    rows = []
    for w, s in m.seeds_map().items():
        for a in arms:
            e = offsets[a] + sd * rng.normal()
            for c in range(38):
                rows.append({"model": "lingbot", "mode": "clean", "policy": m.TAGS[a], "workload": w, "seed": s, "ref_seed": s,
                             "ref_policy": "full", "ref": f"{ref_exp}/lingbot/{w}/full/clean-seed{s}", "experiment": exp,
                             "chunk": c, "lpips": 0.0 if c <= 17 else 0.3 + e})
    return pd.DataFrame(rows)


def test_contrasts_from_the_four_arms():
    off = {"w2": 0.0, "w4": 0.0, "w8": 0.04, "sw17": 0.08}
    old, new = _fid(m.OLD, "rq3_lingbot17", off), _fid(m.NEW, "rq3_lingbot17_split", off, rng_seed=2)
    # a repeat of 1+2+14 in the new runs, rows against another reference and another seed's stay out
    rep = _fid(["w2"], "rq3_lingbot17_split", {"w2": 9.0})
    other = _fid(["w4"], "rq3_lingbot17_split", {"w4": 9.0}, ref_exp="rq2_sweep")
    f = m.curves(pd.concat([new, rep, other]), old)
    assert f.lpips.max() < 1 and set(f.arm) == set(m.TAGS)
    t = m.sessions(f, 18, 37)
    assert len(t) == 40 and {k: len(v) for k, v in m.halves(t).items()} == {"own": 40, "own_loops": 20, "own_oab": 20}
    c = m.contrast_table(f).set_index(["window", "set", "contrast"])
    d1 = c.loc[("18-37", "own", "1+8+8 - 1+2+14")]
    assert d1.decides and d1.diff_mean == pytest.approx(0.04, abs=0.015) and d1.reading == "shown > 0"
    assert c.loc[("18-37", "own", "1+4+12 - 1+2+14")].reading == "equivalent"
    assert c.decides.sum() == 2
    assert c.loc[("18-37", "own", "1+2+14 - sink_window 1+16")].diff_mean == pytest.approx(-0.08, abs=0.015)
    # an incomplete session drops out of every row
    assert len(m.sessions(f[~((f.arm == "w8") & (f.seed == 3))], 18, 37)) == 39


def test_kept_mismatch_counts_wrong_sets_and_wrong_seeds():
    seeds = m.seeds_map()
    w = "rq2_loop_5"
    sim = m.simulate(m.CFG["w8"], w, seeds[w], 38)
    t = pd.DataFrame([{"policy": m.TAGS["w8"], "workload": w, "seed": seeds[w], "chunk_idx": c, "ctx_chunks": x} for c, x in sim.items()])
    assert m.kept_mismatch(t, "w8", seeds) == (1, 0)
    t.at[30, "ctx_chunks"] = [0, 1]
    assert m.kept_mismatch(t, "w8", seeds) == (1, 1)
    assert m.kept_mismatch(t.assign(seed=99), "w8", seeds) == (0, 1)


def test_power_and_mde_move_with_the_sd():
    sds = {"a": 0.03, "b": 0.07}
    p = m.power_table(sds, draws=2000).set_index(["session_sd_from", "truth"])
    none = p.loc["b", "none"]
    assert none.v_recent_helps + none.v_window2_holds < 0.07          # family-wise
    assert p.loc[("a", "Matrix-Game's, absolute")].p_w8_shown > p.loc[("b", "Matrix-Game's, absolute")].p_w8_shown
    d = m.mde_table(sds).set_index("session_sd_from")
    assert d.mde80_95["b"] == pytest.approx(0.0318, abs=0.001) and (d.mde80_holm > d.mde80_95).all()


def test_simulated_splits_cover_alike():
    k = m.kept_table().set_index("arm")
    assert k.dist_to_kept_mean["1+8+8"] < 0.40 < 1.0 < k.dist_to_kept_mean["sink_window 1+16"]
    assert (k.distinct_sets_at_37.drop("sink_window 1+16") > 30).all()
