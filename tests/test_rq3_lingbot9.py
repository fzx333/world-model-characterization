"""analysis/rq3_lingbot9.py (RQ3 stage 24): configs, the pre-set rule, gates. No run needed."""

import sys

import numpy as np
import pytest

from wmh.config import PROJECT_ROOT, policy_tag

pd = pytest.importorskip("pandas")
pytest.importorskip("matplotlib")
sys.path.insert(0, str(PROJECT_ROOT / "analysis"))
import rq3_lingbot9 as m  # noqa: E402

LT, GT, EQ, NONE = "shown < 0", "shown > 0", "equivalent", "no difference shown"


def test_tags_match_the_configs():
    assert {a: policy_tag(c) for a, c in m.CFG.items()} == m.TAGS
    assert all(c["sink"] + c["window"] + c.get("k", 0) == 9 for c in m.CFG.values())
    assert m.TAGS["sw9"] == "sink_window-sink1-window8" and len(m.s21.seeds_map()) == m.N


def test_kept_sets_first_eviction_at_chunk_10():
    h = {a: m.simulate(c, "rq2_loop_5", 1, 12) for a, c in m.CFG.items()}
    for a in m.ARMS:
        assert all(len(h[a][c]) == c for c in range(10)) and len(h[a][10]) == 9     # 10 past chunks, 9 kept
    assert len(h["w2"][11]) == 9


def test_rule_verdict():
    v = m.rule_verdict
    assert v({"E": LT, "L": LT}) == "the spread rule beats sink_window at 9, early and late"
    assert v({"E": LT, "L": NONE}) == "the spread rule beats sink_window at 9 early (10-29), not shown late"
    assert v({"E": NONE, "L": LT}) == "the spread rule beats sink_window at 9 late (38-60), not shown early"
    assert v({"E": GT, "L": LT}).startswith("recency wins in E") and v({"E": EQ, "L": EQ}) == "no gain at 9"
    assert v({"E": NONE, "L": EQ}) == "not told apart"
    assert v({"E": NONE, "L": NONE}, no_room={"L"}) == "not told apart (no room in L)"
    assert v({"E": LT, "L": LT}, {"E": (LT, GT)}).endswith("(path-dependent)")


def test_split_verdict():
    v = m.split_verdict
    assert v(GT, GT) == "the recent window matters, already at 4 (spread slots help)"
    assert v(GT, NONE) == "the recent window matters between 4 and 6"
    assert v(NONE, GT).startswith("inconsistent") and v(EQ, EQ) == "the window doesn't matter (2-6)"
    assert v(NONE, LT) == "a longer recent window helps: 1+4+4" and v(NONE, NONE, no_room=True) == "not told apart (no room)"


def _fid(offsets, sd=0.02, rng_seed=1, first_div=10):
    rng, rows = np.random.default_rng(rng_seed), []
    for w, s in m.s21.seeds_map().items():
        for a in offsets:
            e = offsets[a] + sd * rng.normal()
            for c in range(61):
                lp = 0.0 if c < first_div else (0.05 if c == 10 and a != "sw9" else 0.4) + (e if c >= 11 else 0)
                rows.append({"model": "lingbot", "mode": "clean", "policy": m.TAGS[a], "workload": w, "seed": s, "ref_seed": s, "ref_policy": "full",
                             "ref": f"rq3_lingbot61/lingbot/{w}/full/clean-seed{s}", "chunk": c, "lpips": lp})
    return pd.DataFrame(rows)


def test_contrasts_holm_within_families():
    f = m.curves(_fid({"w2": 0.0, "w4": 0.03, "w6": 0.06, "sw9": 0.08}))
    c = m.contrast_table(f)
    dec = c[c.decides]
    assert sorted(dec.row) == sorted(["D1", "D1", "D2", "D2", "D3", "D3"]) and set(dec.window) == {"E", "L"}
    d = c[c.row != "reported"].set_index(["window", "set", "row"]).sort_index()
    assert d.loc[("L", "own", "D1")].reading == LT and d.loc[("L", "own", "D2")].reading == GT
    assert d.loc[("L", "own", "D1")].diff_mean == pytest.approx(-0.08, abs=0.02)
    # Holm: the D1 family has 2 rows, the split family 4
    p = {(r.row, r.window): (r.p, r.p_holm) for r in dec.itertuples()}
    for k, (raw, adj) in p.items():
        assert adj >= raw and adj <= raw * (2 if k[0] == "D1" else 4) + 1e-12
    # `seed` 0 sessions never enter the contrasts
    z = _fid({"w2": 0.0, "w4": 0.0, "w6": 0.0, "sw9": 0.0})
    z = pd.concat([z, z.assign(seed=0, ref_seed=0, ref="rq3_lingbot61/x")])
    assert len(m.curves(z)) == 40 * 4 * 61


def test_kept_mismatch_finds_changed_rows():
    seeds = m.s21.seeds_map()
    w = "rq3_oab_146"
    sim = m.simulate(m.CFG["w4"], w, seeds[w], 61)
    t = pd.DataFrame([{"policy": m.TAGS["w4"], "workload": w, "seed": seeds[w], "chunk_idx": c, "ctx_chunks": x} for c, x in sim.items()])
    assert m.kept_mismatch(t, "w4", seeds) == (1, 0)
    t.at[30, "ctx_chunks"] = [0]
    assert m.kept_mismatch(t, "w4", seeds) == (1, 1)
