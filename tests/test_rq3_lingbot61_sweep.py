"""analysis/rq3_lingbot61_sweep.py (RQ3 stage 23): the pre-set rule, loading, gates. No run needed."""

import sys

import numpy as np
import pytest

from wmh.config import PROJECT_ROOT

pd = pytest.importorskip("pandas")
pytest.importorskip("matplotlib")
sys.path.insert(0, str(PROJECT_ROOT / "analysis"))
import rq3_lingbot61_sweep as m  # noqa: E402

LT, GT, EQ, SAME, NONE = "shown < 0", "shown > 0", "equivalent", "same direction, not shown", "no difference shown"


def test_verdicts():
    assert m.rule_verdict(LT) == "the gain persists past chunk 37" and m.rule_verdict(GT) == "recency wins late"
    assert m.rule_verdict(EQ) == "no gain late" and m.rule_verdict(SAME) == m.rule_verdict(NONE) == "not told apart"
    assert m.rule_verdict(LT, (LT, GT)).endswith("(path-dependent)") and "path" not in m.rule_verdict(LT, (LT, NONE))
    v = m.coverage_verdict
    assert v(GT, GT) == "coverage matters, already at 8" and v(GT, NONE) == "coverage matters between 8 and 12"
    assert v(NONE, GT).startswith("inconsistent") and v(EQ, EQ) == "the window doesn't matter (2-12)"
    assert v(LT, GT) == "more recent context helps: 1+12+4 - 1+2+14" and v(EQ, NONE) == "not told apart"
    assert v(NONE, NONE, no_room=True) == "not told apart (no room)" and v(GT, GT, no_room=True) == "coverage matters, already at 8"
    assert v(GT, NONE, half2=(GT, LT)).endswith("(path-dependent)")


def _fid(offsets, sd=0.02, ref_exp="rq3_lingbot61", rng_seed=1):
    rng, rows = np.random.default_rng(rng_seed), []
    for w, s in m.s21.seeds_map().items():
        for a in offsets:
            e = offsets[a] + sd * rng.normal()
            for c in range(61):
                rows.append({"model": "lingbot", "mode": "clean", "policy": m.TAGS[a], "workload": w, "seed": s, "ref_seed": s,
                             "ref_policy": "full", "ref": f"{ref_exp}/lingbot/{w}/full/clean-seed{s}", "chunk": c,
                             "lpips": 0.0 if c <= 17 else 0.4 + (e if c >= 38 else 0)})
    return pd.DataFrame(rows)


def test_contrasts_decide_only_at_38_60_on_all_sessions():
    f = m.curves(pd.concat([_fid({"w2": 0.0, "w8": 0.0, "w12": 0.05, "sw17": 0.09}), _fid({"w8": 9.0}, ref_exp="rq3_lingbot17")]))
    assert f.lpips.max() < 1                                 # rows against another reference experiment stay out
    c = m.contrast_table(f)
    assert c.decides.sum() == 3 and set(c[c.decides].window) == {"38-60"} and set(c[c.decides].set) == {"own"}
    c = c.set_index(["window", "set", "contrast"])
    assert c.loc[("38-60", "own", "1+2+14 - sink_window 1+16")].reading == LT
    assert c.loc[("38-60", "own", "1+12+4 - 1+2+14")].reading == GT
    assert c.loc[("38-60", "own", "1+8+8 - 1+2+14")].reading == EQ
    assert c.loc[("18-37", "own", "1+12+4 - 1+2+14")].diff_mean == 0
    s = m.shares_table(f).set_index(["window", "set"]).loc[("38-60", "own")]
    assert s["share_1+12+4"] == pytest.approx(0.55, abs=0.15) and abs(s["share_1+8+8"]) < 0.15
    g = m.growth(f).iloc[0]
    assert g.sessions == 40 and g.diff_mean == pytest.approx(-0.09, abs=0.02)


def test_ceiling_uses_the_seed_zero_references_of_the_loops():
    f = m.curves(_fid({"w2": 0.0, "w8": 0.0, "w12": 0.0, "sw17": 0.0}, sd=0.0))
    rows = [{"policy": "full", "workload": w, "seed": s, "ref_seed": 0, "ref_policy": p, "chunk": 45, "lpips": v}
            for w, s in m.s21.seeds_map().items() for p, v in ((m.TAGS["w2"], 0.6), (m.s20.REF32, 0.42))]
    c = m.ceiling_table(pd.DataFrame(rows), f).set_index("against")
    assert (c.scenes == 20).all()
    assert c.level_over_cross_seed["seed-0 1+2+14"] == pytest.approx(0.4 / 0.6) and c.level_over_cross_seed["seed-0 1+32"] == pytest.approx(0.4 / 0.42)


def test_identical_and_kept_mismatch(tmp_path):
    for n in ("a", "b"):
        (tmp_path / n / "keyframes").mkdir(parents=True)
        for c in range(38):
            (tmp_path / n / "keyframes" / f"chunk{c:04d}.png").write_bytes(bytes([c]))
    assert m._identical(tmp_path / "a", tmp_path / "b", 37) == (38, 0)
    (tmp_path / "b" / "keyframes" / "chunk0005.png").write_bytes(b"x")
    (tmp_path / "b" / "keyframes" / "chunk0006.png").unlink()
    assert m._identical(tmp_path / "a", tmp_path / "b", 37) == (38, 2)
    seeds = m.s21.seeds_map()
    w = "rq3_oab_146"
    sim = m.simulate(m.CFG["w12"], w, seeds[w], 61)
    t = pd.DataFrame([{"policy": m.TAGS["w12"], "workload": w, "seed": seeds[w], "chunk_idx": c, "ctx_chunks": x} for c, x in sim.items()])
    assert m.kept_mismatch(t, "w12", seeds) == (1, 0)
    t.at[50, "ctx_chunks"] = [0]
    assert m.kept_mismatch(t, "w12", seeds) == (1, 1)
