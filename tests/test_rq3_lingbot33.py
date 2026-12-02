"""analysis/rq3_lingbot33.py (RQ3 stage 25): configs, kept sets, the pre-set rule, gates. No run needed."""

import sys

import numpy as np
import pytest

from wmh.config import PROJECT_ROOT, policy_tag

pd = pytest.importorskip("pandas")
pytest.importorskip("matplotlib")
sys.path.insert(0, str(PROJECT_ROOT / "analysis"))
import rq3_lingbot33 as m  # noqa: E402

LT, GT, EQ, NONE, SAME = "shown < 0", "shown > 0", "equivalent", "no difference shown", "same direction, not shown"


def test_tags_match_the_configs():
    assert {a: policy_tag(c) for a, c in m.CFG.items()} == m.TAGS
    assert all(c["sink"] + c["window"] + c.get("k", 0) == 33 for c in m.CFG.values())
    assert m.TAGS["sw33"] == "sink_window-sink1-window32" == m.s20.REF32 and len(m.s21.seeds_map()) == m.N


def test_kept_sets_first_eviction_at_chunk_34():
    h = {a: m.simulate(c, "rq2_loop_5", 1, 36) for a, c in m.CFG.items()}
    for a in m.ARMS:
        assert all(len(h[a][c]) == c for c in range(34)) and len(h[a][34]) == 33 and len(h[a][35]) == 33
    assert m.FIRST_EVICTION == 34


def test_equal_coverage_by_design():
    """The premise of D3: within 61 chunks 1+16+16 covers history (almost) as 1+2+30 does, 1+28+4 doesn't."""
    seeds = dict(list(m.s21.seeds_map().items())[:3])
    hist = {a: {w: m.simulate(c, w, s, m.CHUNKS) for w, s in seeds.items()} for a, c in m.CFG.items()}
    k = m.kept_table(hist)
    k = k[k.window == "W"].set_index("arm")["ratio_to_1+2+30"]
    assert k["1+2+30"] == 1 and k["1+16+16"] < 1.03 and 1.5 < k["1+28+4"] < 1.65 and k["sink_window 1+32"] > 4


def test_share_model_fits_stages_23_24():
    assert m.share_model(1.0) == 0
    assert abs(m.share_model(1.31) - 0.38) < 0.03 and abs(m.share_model(1.99) - 0.72) < 0.03


def test_rule_verdict():
    v = m.rule_verdict
    assert v(LT) == "the spread rule beats sink_window at 33" and v(GT) == "recency wins at 33" and v(EQ) == "no gain at 33"
    assert v(NONE) == "not told apart" and v(NONE, no_room=True) == "not told apart (no room)" and v(LT, no_room=True) == v(LT)
    assert v(LT, (LT, GT)).endswith("(path-dependent)")


def test_split_verdict():
    v = m.split_verdict
    assert v(GT, EQ) == "coverage, not the window, sets the cost"
    assert v(GT, GT) == "a long window costs even at equal coverage"
    assert v(GT, NONE) == v(GT, SAME) == "coverage costs; the window at equal coverage not bounded"
    assert v(NONE, GT).startswith("inconsistent") and v(EQ, EQ).startswith("neither")
    assert v(NONE, LT) == "a longer recent window helps: 1+16+16" and v(NONE, NONE, no_room=True) == "not told apart (no room)"
    assert v(GT, GT, no_room=True) == v(GT, GT) and v(GT, EQ, no_room=True).endswith("(no room)")


def _fid(offsets, sd=0.02, rng_seed=1):
    rng, rows = np.random.default_rng(rng_seed), []
    for w, s in m.s21.seeds_map().items():
        for a in offsets:
            e = offsets[a] + sd * rng.normal()
            for c in range(61):
                lp = 0.0 if c < 34 else (0.03 if c == 34 else 0.3) + (e if c >= 35 else 0)
                rows.append({"model": "lingbot", "mode": "clean", "policy": m.TAGS[a], "workload": w, "seed": s, "ref_seed": s, "ref_policy": "full",
                             "ref": f"rq3_lingbot61/lingbot/{w}/full/clean-seed{s}", "chunk": c, "lpips": lp})
    return pd.DataFrame(rows)


def test_contrasts_holm_within_families():
    f = m.curves(_fid({"w2": 0.0, "w16": 0.0, "w28": 0.03, "sw33": 0.08}))
    c = m.contrast_table(f)
    dec = c[c.decides]
    assert sorted(dec.row) == ["D1", "D2", "D3"] and set(dec.window) == {"W"}
    d = dec.set_index("row")
    assert d.loc["D1"].reading == LT and d.loc["D2"].reading == GT and d.loc["D3"].reading == EQ
    assert d.loc["D1"].diff_mean == pytest.approx(-0.08, abs=0.02)
    assert d.loc["D1"].p_holm == d.loc["D1"].p                                   # D1 alone
    for row in ("D2", "D3"):                                                      # Holm over 2
        assert d.loc[row].p_holm >= d.loc[row].p and d.loc[row].p_holm <= 2 * d.loc[row].p + 1e-12
    # `seed` 0 sessions never enter the contrasts
    z = _fid({"w2": 0.0, "w16": 0.0, "w28": 0.0, "sw33": 0.0})
    z = pd.concat([z, z.assign(seed=0, ref_seed=0, ref="rq3_lingbot61/x")])
    assert len(m.curves(z)) == 40 * 4 * 61


def test_kept_mismatch_finds_changed_rows():
    seeds = m.s21.seeds_map()
    w = "rq3_oab_146"
    sim = m.simulate(m.CFG["w16"], w, seeds[w], 61)
    t = pd.DataFrame([{"policy": m.TAGS["w16"], "workload": w, "seed": seeds[w], "chunk_idx": c, "ctx_chunks": x} for c, x in sim.items()])
    assert m.kept_mismatch(t, "w16", seeds) == (1, 0)
    t.at[40, "ctx_chunks"] = [0]
    assert m.kept_mismatch(t, "w16", seeds) == (1, 1)
