"""analysis/rq3_retention.py helpers for workload sets other than the loops (RQ3 stage 11)."""

import sys

import numpy as np
import pytest

from wmh.config import PROJECT_ROOT

pd = pytest.importorskip("pandas")
pytest.importorskip("matplotlib")
sys.path.insert(0, str(PROJECT_ROOT / "analysis"))
import rq3_retention as r  # noqa: E402


def test_t_ci_is_student_t():
    lo, hi = r.t_ci(np.array([1.0, 2, 3, 4, 5]))       # mean 3, sd 1.581, t(0.975, 4) = 2.776
    assert lo == pytest.approx(3 - 2.776 * np.sqrt(2.5 / 5)) and hi == pytest.approx(3 + 2.776 * np.sqrt(2.5 / 5))
    assert np.isnan(r.t_ci(np.array([1.0, np.nan]))[0])
    x = np.array([-0.1, -0.2, -0.05, -0.15, -0.12])
    assert r.interval(x) == r.boot_ci(x) and r.interval(x, "t") == r.t_ci(x)
    lo_b, hi_b = r.boot_ci(x)
    assert r.t_ci(x)[0] < lo_b and r.t_ci(x)[1] > hi_b     # wider than the bootstrap at 5 scenes


def test_revisit_stats():
    assert r.revisit_stats([0, 50, 100], [48, 120]) == (False, True, 2.0)
    assert r.revisit_stats([0, 50, 100], [100]) == (True, True, 0.0)
    assert r.revisit_stats([0, 50, 100], [70]) == (False, False, 20.0)


def test_slots_table_without_laps(monkeypatch):
    # one gap-like run (window 2): same-pose columns replace the lap ones, over chunks that have a same-pose chunk
    monkeypatch.setattr(r, "earlier_same_pose", lambda w: {10: [3], 11: [1, 4]})
    t = pd.DataFrame({"model": "matrixgame", "kind": "gap_scene", "budget": 5.0, "workload": "w",
                      "policy_window": 2, "chunk_idx": [10, 11, 12],
                      "ctx_chunks": [[0, 3, 6, 8, 9], [0, 3, 6, 9, 10], [0, 3, 6, 10, 11]]})
    s = r.slots_table(t, late_from=10, lap=None).iloc[0]
    assert "keeps_c-20" not in s and s.chunks == 3 and s.revisit_chunks == 2
    assert s.keeps_same_pose == 0.5 and s["keeps_same_pose±2"] == 1.0 and s.same_pose_dist_mean == 0.5
    lap = r.slots_table(t, late_from=10)       # loops: the lap columns, as before
    assert list(lap.columns[6:9]) == ["keeps_c-20", "keeps_c-22..c-18", "keeps_c-40"]


def test_common_chunks_keeps_chunks_every_scene_has():
    f = pd.DataFrame({"model": "m", "workload": ["a", "a", "a", "b", "b"], "chunk": [0, 1, 2, 0, 2], "lpips": 0.0})
    assert sorted(r.common_chunks(f).chunk.unique()) == [0, 2]


def test_stage12_splits_get_their_own_kinds_and_rule_rows():
    # RQ3 stage 12: 1+12+4 and 1+4+12 at budget 17 are kinds of their own, paired with 1+8+8 and sink_window 17 / 33
    row = lambda w, k: pd.Series({"policy_name": "coverage", "policy_spread": "gap", "policy_per_scene": True,
                                  "policy_window": w, "policy_k": k, "model": "matrixgame"})
    assert [r.label(row(w, k)) for w, k in ((12, 4), (4, 12), (8, 8))] == ["gap_scene_k4", "gap_scene_k12", "gap_scene"]
    assert {r.budget(row(w, k)) for w, k in ((12, 4), (4, 12), (8, 8))} == {17}
    rng = np.random.default_rng(0)
    arms = [("sink_window", 17), ("sink_window", 33), ("gap_scene", 17), ("gap_scene_k4", 17), ("gap_scene_k12", 17)]
    sm = pd.DataFrame([{"model": "matrixgame", "kind": k, "budget": b, "workload": f"rq2_oab_{s}",
                        "lpips": rng.uniform(0.3, 0.5)} for k, b in arms for s in (83, 103, 141, 151, 168)])
    got = {(a, b) for a, b in r.pairs(sm, "t")[["a", "b"]].itertuples(index=False)}
    assert {("gap_scene_k4 17", "gap_scene 17"), ("gap_scene_k12 17", "gap_scene 17"),       # R1, R2
            ("gap_scene_k4 17", "sink_window 17"), ("gap_scene_k12 17", "sink_window 17"),   # R3
            ("gap_scene_k4 17", "gap_scene_k12 17"), ("gap_scene_k4 17", "sink_window 33")} <= got


def test_stage13_minimal_window_splits_get_their_own_kinds_and_rule_rows():
    # RQ3 stage 13: 1+2+14 and 1+1+15 at budget 17 are kinds of their own, paired with 1+4+12 (R1, R2) and 1+8+8;
    # on the loops 1+4+12 and 1+1+15 pair with 1+8+8 (R3, R4)
    row = lambda w, k: pd.Series({"policy_name": "coverage", "policy_spread": "gap", "policy_per_scene": True,
                                  "policy_window": w, "policy_k": k, "model": "matrixgame"})
    assert [r.label(row(w, k)) for w, k in ((2, 14), (1, 15))] == ["gap_scene_k14", "gap_scene_k15"]
    assert {r.budget(row(w, k)) for w, k in ((2, 14), (1, 15))} == {17}
    rng = np.random.default_rng(0)
    arms = [("sink_window", 17), ("sink_window", 33), ("gap_scene", 17), ("gap_scene_k4", 17), ("gap_scene_k12", 17),
            ("gap_scene_k14", 17), ("gap_scene_k15", 17)]
    sm = pd.DataFrame([{"model": "matrixgame", "kind": k, "budget": b, "workload": f"rq2_oab_{s}",
                        "lpips": rng.uniform(0.3, 0.5)} for k, b in arms for s in (83, 103, 141, 151, 168)])
    got = {(a, b) for a, b in r.pairs(sm, "t")[["a", "b"]].itertuples(index=False)}
    assert {("gap_scene_k14 17", "gap_scene_k12 17"), ("gap_scene_k15 17", "gap_scene_k12 17"),     # R1, R2
            ("gap_scene_k15 17", "gap_scene_k14 17"), ("gap_scene_k14 17", "gap_scene 17"),
            ("gap_scene_k15 17", "gap_scene 17"), ("gap_scene_k15 17", "sink_window 17"),
            ("gap_scene_k15 17", "sink_window 33")} <= got
    at17 = {"rq2_oab": ["gap_scene", "gap_scene_k4", "gap_scene_k12", "gap_scene_k14", "gap_scene_k15"],
            "rq2_loop": ["view_overlap", "random", "random_scene", "gap", "gap_scene", "gap_scene_k12", "gap_scene_k15"]}
    for kinds in at17.values():     # the kinds run at 17 on each set get distinct x nudges in the budget panel
        assert len({r.KIND_STYLE[k][1] for k in kinds}) == len(kinds)


def test_stage14_two_chunk_window_rule_at_9_and_33_gets_its_own_kinds_and_rule_rows():
    # RQ3 stage 14: 1+2+6 (budget 9) and 1+2+30 (budget 33) are kinds of their own; 1+2+6 pairs with 1+4+4 and
    # sink_window 9 / 17, 1+2+30 with sink_window 33 (no phase B kind at 33 before)
    row = lambda w, k: pd.Series({"policy_name": "coverage", "policy_spread": "gap", "policy_per_scene": True,
                                  "policy_window": w, "policy_k": k, "model": "matrixgame"})
    assert [r.label(row(w, k)) for w, k in ((2, 6), (2, 30))] == ["gap_scene_k6", "gap_scene_k30"]
    assert [r.budget(row(w, k)) for w, k in ((2, 6), (2, 30))] == [9, 33]
    rng = np.random.default_rng(0)
    arms = [("sink_window", 9), ("sink_window", 17), ("sink_window", 33), ("gap_scene", 9), ("gap", 9),
            ("gap_scene_k6", 9), ("gap_scene_k30", 33)]
    sm = pd.DataFrame([{"model": "matrixgame", "kind": k, "budget": b, "workload": f"rq2_loop_{s}",
                        "lpips": rng.uniform(0.3, 0.5)} for k, b in arms for s in range(20)])
    got = {(a, b) for a, b in r.pairs(sm)[["a", "b"]].itertuples(index=False)}
    assert {("gap_scene_k6 9", "gap_scene 9"), ("gap_scene_k6 9", "sink_window 9"),        # the rule rows
            ("gap_scene_k30 33", "sink_window 33"), ("gap_scene_k6 9", "sink_window 17"),
            ("gap 9", "gap_scene_k6 9")} <= got
    assert not any("gap_scene_k30" in a and b != "sink_window 33" for a, b in got)      # nothing else at 33
    at = {("rq2_oab", 9): ["gap_scene", "gap_scene_k6"], ("rq2_oab", 33): ["gap_scene_k30"],
          ("rq2_loop", 9): ["view_overlap", "random", "gap", "gap_scene", "gap_scene_k6"],
          ("rq2_loop", 33): ["gap_scene_k30"]}
    for kinds in at.values():     # irreversible kinds run at a budget on each set get distinct x nudges
        assert len({r.KIND_STYLE[k][1] for k in kinds}) == len(kinds)
    readmit9 = ["view_overlap readmit", "random readmit", "random2 readmit", "even readmit", "stratified readmit"]
    assert r._kind_style("gap_scene_k6")[1] not in {r._kind_style(k)[1] for k in readmit9}


def test_stage15_window_side_at_9_gets_its_own_kinds_and_rule_rows():
    # RQ3 stage 15: 1+6+2 and 1+3+5 at budget 9 (out-and-back scenes) are kinds of their own, paired with 1+4+4, 1+2+6,
    # each other and sink_window 9 / 17
    row = lambda w, k: pd.Series({"policy_name": "coverage", "policy_spread": "gap", "policy_per_scene": True,
                                  "policy_window": w, "policy_k": k, "model": "matrixgame"})
    assert [r.label(row(w, k)) for w, k in ((6, 2), (3, 5))] == ["gap_scene_k2", "gap_scene_k5"]
    assert {r.budget(row(w, k)) for w, k in ((6, 2), (3, 5))} == {9}
    rng = np.random.default_rng(0)
    arms = [("sink_window", 9), ("sink_window", 17), ("gap_scene", 9), ("gap_scene_k6", 9), ("gap_scene_k2", 9),
            ("gap_scene_k5", 9)]
    sm = pd.DataFrame([{"model": "matrixgame", "kind": k, "budget": b, "workload": f"rq3_oab_{s}",
                        "lpips": rng.uniform(0.3, 0.6)} for k, b in arms for s in range(15)])
    got = {(a, b) for a, b in r.pairs(sm, "t")[["a", "b"]].itertuples(index=False)}
    assert {("gap_scene_k6 9", "gap_scene 9"), ("gap_scene 9", "sink_window 9"),                      # the rule rows
            ("gap_scene_k2 9", "sink_window 9"), ("gap_scene_k5 9", "gap_scene 9"), ("gap_scene_k2 9", "gap_scene 9"),
            ("gap_scene_k6 9", "gap_scene_k5 9"), ("gap_scene_k6 9", "gap_scene_k2 9"), ("gap_scene_k5 9", "gap_scene_k2 9"),
            ("gap_scene_k2 9", "sink_window 17")} <= got
    at9 = ["gap_scene", "gap_scene_k6", "gap_scene_k2", "gap_scene_k5"]     # irreversible kinds at 9 on the oab scenes
    assert len({r.KIND_STYLE[k][1] for k in at9}) == len(at9)
    markers = [m for m, _, _ in r.KIND_STYLE.values()]
    assert markers.count("1") == markers.count("2") == 1                   # markers of their own


def test_workload_sets_of_several_prefixes_and_complete_policies():
    # stage 15: the 20 out-and-back scenes are two prefixes; only policies run on every scene of a model are kept
    assert r.prefixes("rq2_oab") == ("rq2_oab",) and r.prefixes(["rq2_oab", "rq3_oab"]) == ("rq2_oab", "rq3_oab")
    assert r.set_name(["rq2_oab", "rq3_oab"]) == "out-and-back scenes" and r.set_name("rq2_loop") == "loops"
    f = pd.DataFrame({"model": "matrixgame", "mode": "clean", "chunk": 0, "lpips": 0.1, "policy_name": "sink_window",
                      "policy_window": 8, "workload": ["rq2_oab_83", "rq3_oab_70", "rq2_loop_5"],
                      "policy": "sink_window-sink1-window8"})
    assert set(r.prepare(f, ["rq2_oab", "rq3_oab"]).workload) == {"rq2_oab_83", "rq3_oab_70"}
    assert r.prepare(f, "rq2_oab", models=["lingbot"]).empty
    g = pd.DataFrame({"model": ["m"] * 5 + ["l"] * 2, "workload": ["a", "b", "a", "b", "a", "a", "a"],
                      "policy": ["p", "p", "q", "q", "r", "p", "q"]})
    kept = r.complete_policies(g)
    assert set(kept[kept.model == "m"].policy) == {"p", "q"} and set(kept[kept.model == "l"].policy) == {"p", "q"}


def test_seeds_complete_policies_and_scene_means():
    # stage 16: a session is (scene, seed); with two seeds a policy needs both in every scene, and a scene's value is the
    # mean of its per-seed means
    g = pd.DataFrame({"model": "m", "workload": ["a", "a", "b", "b", "a", "b"], "seed": [0, 1, 0, 1, 0, 0],
                      "policy": ["p", "p", "p", "p", "q", "q"]})
    assert set(r.complete_policies(g).policy) == {"p"}
    assert set(r.complete_policies(g[g.seed == 0]).policy) == {"p", "q"}
    assert r.complete_policies(g[g.seed == 0], seeds=[0, 1]).empty      # seed 1 not run yet: nothing, not seed 0 alone
    assert set(r.complete_policies(g, seeds=[0, 1]).policy) == {"p"}
    f = pd.DataFrame({"model": "m", "kind": "k", "policy": "p", "budget": 9.0, "workload": "a",
                      "seed": [0, 0, 0, 1], "chunk": [140, 141, 142, 141], "lpips": [9.0, 0.2, 0.4, 0.6]})
    sm = r.scene_means(f, 141)
    assert len(sm) == 1 and np.isclose(sm.lpips.iloc[0], (0.3 + 0.6) / 2)    # not the pooled (0.2 + 0.4 + 0.6) / 3


def test_seed_table_splits_scatter_into_seed_noise_and_scene_effect():
    rng = np.random.default_rng(1)
    scene = rng.normal(0, 0.05, 15)
    rows = []
    for s in (0, 1):
        noise = rng.normal(0, 0.08, 15)
        for i in range(15):
            for kind, v in (("sink_window", 0.5), ("gap_scene", 0.5 + scene[i] + noise[i])):
                rows += [{"model": "matrixgame", "kind": kind, "budget": 9.0, "workload": f"w{i}", "seed": s,
                          "chunk": c, "lpips": v} for c in (141, 142)]
    t = r.seed_table(pd.DataFrame(rows), 141, "t")
    d = t[(t.a == "gap_scene 9") & (t.b == "sink_window 9")].iloc[0]
    x = pd.DataFrame(rows).query("kind == 'gap_scene' and chunk == 141").pivot(index="workload", columns="seed",
                                                                               values="lpips") - 0.5
    assert np.isclose(d["mean_seed0"], x[0].mean()) and np.isclose(d["mean"], x.mean(1).mean())
    assert np.isclose(d.noise_sd ** 2, ((x[0] - x[1]) ** 2 / 2).mean())
    assert np.isclose(d.scene_sd ** 2, max(x.mean(1).var() - d.noise_sd ** 2 / 2, 0))
    assert np.isclose(d.noise_share, d.noise_sd ** 2 / (d.noise_sd ** 2 + d.scene_sd ** 2))
    assert np.isclose(d.seed_r, np.corrcoef(x[0], x[1])[0, 1]) and d.a_closer == int((x.mean(1) < 0).sum())
    assert (t.b == "").sum() == 2                                           # one level row per policy
    lv = t[(t.a == "gap_scene 9") & (t.b == "")].iloc[0]
    assert np.isclose(lv["mean_seed1"], x[1].mean() + 0.5) and np.isclose(lv["mean"], x.mean(1).mean() + 0.5)
    assert r.seed_table(pd.DataFrame(rows).query("seed == 0"), 141).empty    # one seed: no table


def test_window_slopes_over_the_split_curve():
    # stage 16 A5: per scene, the slope of LPIPS on the window length over sink_window 1+8 and the gap splits at 9
    assert [r.split_window(k, 9) for k in ("sink_window", "gap_scene_k2", "gap_scene", "gap_scene_k5", "gap_scene_k6")] \
        == [8, 6, 4, 3, 2]
    assert r.split_window("gap_scene", 17) == 8 and r.split_window("random_scene", 9) is None
    assert r.split_window("gap_scene_k14", 17) == 2
    w = {"sink_window": 8, "gap_scene_k2": 6, "gap_scene": 4, "gap_scene_k5": 3, "gap_scene_k6": 2}
    sm = pd.DataFrame([{"model": "matrixgame", "kind": k, "budget": 9.0, "workload": f"w{i}",
                        "lpips": 0.5 - (0.01 + 0.002 * i) * x} for k, x in w.items() for i in range(4)]
                      + [{"model": "matrixgame", "kind": "sink_window", "budget": 33.0, "workload": f"w{i}", "lpips": 0.5}
                         for i in range(4)])
    s = r.window_slopes(sm, "t")
    assert len(s) == 1 and s.windows.iloc[0] == "2/3/4/6/8" and s.negative.iloc[0] == 4
    assert np.isclose(s.slope_mean.iloc[0], -(0.01 + 0.002 * 1.5)) and np.isclose(s.span_mean.iloc[0], 6 * s.slope_mean.iloc[0])


def test_stage17_window_side_at_33_gets_its_own_kinds_and_rule_rows():
    # RQ3 stage 17: 1+4+28 and 1+8+24 are kinds of their own, 1+16+16 is `gap_scene` at 33 (window = k); each pairs with
    # 1+2+30, the others and sink_window 33, the longer window first
    row = lambda w, k: pd.Series({"policy_name": "coverage", "policy_spread": "gap", "policy_per_scene": True,
                                  "policy_window": w, "policy_k": k, "model": "matrixgame"})
    splits = ((4, 28), (8, 24), (16, 16))
    assert [r.label(row(w, k)) for w, k in splits] == ["gap_scene_k28", "gap_scene_k24", "gap_scene"]
    assert {r.budget(row(w, k)) for w, k in splits} == {33}
    assert [r.split_window(k, 33) for k in ("sink_window", "gap_scene", "gap_scene_k24", "gap_scene_k28",
                                            "gap_scene_k30")] == [32, 16, 8, 4, 2]
    rng = np.random.default_rng(0)
    arms = [("sink_window", 17), ("sink_window", 33), ("gap_scene", 17), ("gap_scene", 33), ("gap_scene_k24", 33),
            ("gap_scene_k28", 33), ("gap_scene_k30", 33)]
    sm = pd.DataFrame([{"model": "matrixgame", "kind": k, "budget": b, "workload": f"rq3_oab_{s}",
                        "lpips": rng.uniform(0.1, 0.3)} for k, b in arms for s in range(15)])
    got = {(a, b) for a, b in r.pairs(sm, "t")[["a", "b"]].itertuples(index=False)}
    assert {("gap_scene_k28 33", "gap_scene_k30 33"), ("gap_scene_k24 33", "gap_scene_k30 33"),     # the rule rows
            ("gap_scene_k30 33", "gap_scene 33"), ("gap_scene_k24 33", "gap_scene_k28 33"),
            ("gap_scene_k24 33", "gap_scene 33"), ("gap_scene_k28 33", "gap_scene 33"),
            ("gap_scene 33", "sink_window 33"), ("gap_scene_k24 33", "sink_window 33"),
            ("gap_scene_k28 33", "sink_window 33")} <= got
    assert not any(a.endswith(" 33") and not b.endswith(" 33") for a, b in got)    # no sink_window above 33
    at33 = ["gap_scene", "gap_scene_k24", "gap_scene_k28", "gap_scene_k30"]  # irreversible kinds at 33 on both sets
    nudge33 = {r._kind_style(k, 33)[1] for k in at33}
    assert len(nudge33 | {1.0}) == len(at33) + 1  # and none on the sink_window point
    at17 = list(r.KIND_STYLE)    # every point at 17 (re-admission included) lies left of every point at 33
    assert 17 * max(r._kind_style(k, 17)[1] for k in at17) * 1.07 < 33 * min(nudge33)
    assert r._kind_style("gap_scene", 9)[1] == r._kind_style("gap_scene", 17)[1] == 1 / 1.5     # 9 and 17 unchanged
    markers = [m for m, _, _ in r.KIND_STYLE.values()]
    assert markers.count("3") == markers.count("4") == 1
    dashes = [d for _, _, d in r.KIND_STYLE.values()]
    assert dashes.count(r.KIND_STYLE["gap_scene_k24"][2]) == dashes.count(r.KIND_STYLE["gap_scene_k28"][2]) == 1
    s = r.window_slopes(sm[sm.budget == 33], "t")       # the split curve at 33: 5 points
    assert s.windows.tolist() == ["2/4/8/16/32"]


def test_stage19_budget_25_gets_its_own_kinds_and_sits_between_17_and_33():
    # RQ3 stage 19: the blind test cells 1+2+22 and 1+8+16 (window != k, so never `gap_scene`); budget 25 has no sink_window
    row = lambda w, k: pd.Series({"policy_name": "coverage", "policy_spread": "gap", "policy_per_scene": True,
                                  "policy_window": w, "policy_k": k, "model": "matrixgame"})
    assert [r.label(row(w, k)) for w, k in ((2, 22), (8, 16))] == ["gap_scene_k22", "gap_scene_k16"]
    assert {r.budget(row(w, k)) for w, k in ((2, 22), (8, 16))} == {25}
    assert [r.split_window(k, 25) for k in ("gap_scene_k22", "gap_scene_k16")] == [2, 8]
    rng = np.random.default_rng(0)
    arms = [("sink_window", 17), ("sink_window", 33), ("gap_scene_k12", 17), ("gap_scene_k22", 25), ("gap_scene_k16", 25)]
    sm = pd.DataFrame([{"model": "matrixgame", "kind": k, "budget": b, "workload": f"rq3_oab_{s}",
                        "lpips": rng.uniform(0.1, 0.3)} for k, b in arms for s in range(15)])
    got = {(a, b) for a, b in r.pairs(sm, "t")[["a", "b"]].itertuples(index=False)}
    assert ("gap_scene_k22 25", "gap_scene_k16 25") in got                       # the rule row, the shorter window first
    assert {("gap_scene_k22 25", "sink_window 33"), ("gap_scene_k16 25", "sink_window 33")} <= got
    assert not any("sink_window 25" in x for x in got)
    at17 = [("random_scene readmit", 17), *((k, 17) for k in ("gap_scene_k12", "gap_scene_k14", "gap_scene_k4", "gap_scene_k15"))]
    x25 = [25 * r._kind_style(k, 25)[1] for k in ("gap_scene_k22", "gap_scene_k16")]
    assert max(b * r._kind_style(k, b)[1] for k, b in at17) < min(x25) and len(set(x25)) == 2     # right of the 17 cluster
    assert max(x25) < 33 * min(r._kind_style(k, 33)[1] for k in ("gap_scene", "gap_scene_k24"))   # left of the 33 one
