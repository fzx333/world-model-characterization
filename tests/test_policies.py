import numpy as np
import pytest

from wmh.core.adapter import ChunkMeta
from wmh.policies import build_policy


def _cache(n, sinks=0):
    return [ChunkMeta(idx=i, num_tokens=10, nbytes=100, is_sink=i < sinks) for i in range(n)]


def _cache_of(idx):
    return [ChunkMeta(idx=i, num_tokens=10, nbytes=100) for i in idx]


def test_full_keeps_everything():
    assert build_policy({"name": "full"}).select(_cache(5), 5) == [0, 1, 2, 3, 4]


def test_native_is_not_external():
    assert build_policy({"name": "native"}).external is False


def test_sink_window():
    p = build_policy({"name": "sink_window", "sink": 1, "window": 3})
    assert p.select(_cache(10), 10) == [0, 7, 8, 9]


def test_sink_window_keeps_flagged_sinks():
    p = build_policy({"name": "sink_window", "sink": 0, "window": 2})
    assert p.select(_cache(6, sinks=1), 6) == [0, 4, 5]


def test_sink_window_short_history():
    p = build_policy({"name": "sink_window", "sink": 1, "window": 8})
    assert p.select(_cache(3), 3) == [0, 1, 2]


def _hy_ctx(*roles):
    """HY-World-style candidates: chunk i plays roles[i] (a tuple of source names)."""
    return [ChunkMeta(idx=i, num_tokens=10, nbytes=100, extra={"sources": list(r)}) for i, r in enumerate(roles)]


def test_ctx_sources_factorial():
    # chunk 0 (sink), a retrieved chunk, the 3 recent ones: native at step >= 6
    ctx = _hy_ctx(("sink",), ("retrieved",), ("recent",), ("recent",), ("recent",))
    sel = lambda **kw: build_policy({"name": "ctx_sources", **kw}).select(ctx, 9)
    assert sel() == [0, 1, 2, 3, 4]                                   # all on = native
    assert sel(retrieved=0) == [0, 2, 3, 4]
    assert sel(sink=0) == [1, 2, 3, 4]
    assert sel(recent=0) == [0, 1]
    assert sel(sink=0, recent=0) == [1]
    assert sel(sink=0, retrieved=0) == [2, 3, 4]
    assert sel(recent=0, retrieved=0) == [0]
    assert sel(sink=0, recent=0, retrieved=0) == []


def test_ctx_sources_keeps_chunk0_while_recent():
    ctx = _hy_ctx(("sink", "recent"), ("recent",))                 # step 2: chunk 0 is still recent
    assert build_policy({"name": "ctx_sources", "sink": 0}).select(ctx, 2) == [0, 1]
    assert build_policy({"name": "ctx_sources", "recent": 0}).select(ctx, 2) == [0]


def test_ctx_sources_needs_tagged_chunks():
    with pytest.raises(ValueError):
        build_policy({"name": "ctx_sources"}).select(_cache(3), 3)


def test_ctx_sources_grid():
    from wmh.config import expand_sweep, policy_tag, resolve

    grid = expand_sweep(resolve("policies", {"name": "ctx_sources", "sink": [0, 1], "recent": [0, 1],
                                             "retrieved": [0, 1]}))
    assert len(grid) == 8
    assert policy_tag(grid[-1]) == "ctx_sources-recent1-retrieved1-sink1"


# ---------------------------------------------------------------- view_overlap (RQ3 phase B)

def _turn_loop(n=13, deg=30.0):
    """Workload whose camera turns right `deg` per chunk for (n-1)/2 chunks, then back."""
    from wmh.workloads.camera import trajectory
    from wmh.workloads.schema import Workload

    half = (n - 1) // 2
    yaws = [0.0] + [deg] * half + [-deg] * half
    actions = [{"move": [0, 0], "yaw": y, "pitch": 0.0} for y in yaws]
    poses = trajectory(actions, move_step=0.0)[1:]          # chunk-end poses
    return Workload(name="turn", source="test", init_image="", prompt="", chunk_actions=actions,
                    poses=[p.reshape(-1).tolist() for p in poses])


def _vo(**kw):
    p = build_policy({"name": "view_overlap", **kw})
    p.reset(_turn_loop(), seed=0)
    return p


def test_view_overlap_k0_is_sink_window():
    sw = build_policy({"name": "sink_window", "sink": 1, "window": 3})
    vo = _vo(sink=1, window=3, k=0)
    for step in range(1, 13):
        assert vo.select(_cache(step), step) == sw.select(_cache(step), step)


def test_view_overlap_keeps_the_same_view():
    # chunk 9 is on the way back at chunk 3's yaw (90 deg), so chunk 3 has the most overlap with it;
    # window 2 holds chunks 7 and 8, the other old chunks look further away
    vo = _vo(sink=1, window=2, k=1)
    assert vo.select(_cache(9), 9) == [0, 3, 7, 8]
    assert vo.scores([3], 9)[0] == pytest.approx(1.0)


def test_view_overlap_short_history_keeps_all():
    assert _vo(sink=1, window=2, k=2).select(_cache(4), 4) == [0, 1, 2, 3]


def test_view_overlap_random_is_seeded_and_same_size():
    a, b = _vo(sink=1, window=2, k=2, rank="random"), _vo(sink=1, window=2, k=2, rank="random")
    sa, sb = a.select(_cache(12), 12), b.select(_cache(12), 12)
    assert sa == sb and len(sa) == 5 and {0, 10, 11} <= set(sa)


def test_view_overlap_policy_seed():
    from wmh.config import policy_tag

    def draws(**kw):
        p = build_policy({"name": "view_overlap", "sink": 1, "window": 2, "k": 2, "rank": "random", **kw})
        p.reset(_turn_loop(), seed=0)
        return [p.select(_cache(12), 12) for _ in range(5)]

    assert draws(policy_seed=0) == draws()                  # = the session seed: same draw as unset
    assert draws(policy_seed=1) != draws()                  # another draw for the same session
    p = build_policy({"name": "view_overlap", "rank": "random", "policy_seed": 1})
    p.reset(_turn_loop(), seed=7)
    q = build_policy({"name": "view_overlap", "rank": "random", "policy_seed": 1})
    q.reset(_turn_loop(), seed=0)
    assert p.select(_cache(12), 12) == q.select(_cache(12), 12)   # independent of the session seed
    assert "policy_seed" not in build_policy({"name": "view_overlap", "rank": "random"}).params
    assert policy_tag({"name": "view_overlap", "sink": 1, "window": 4, "k": 4, "rank": "random",
                       "readmit": True}) == "view_overlap-k4-rankrandom-readmitTrue-sink1-window4"
    with pytest.raises(ValueError):
        build_policy({"name": "view_overlap", "rank": "overlap", "policy_seed": 1})


def test_per_scene_draws_differ_by_workload():
    import dataclasses

    from wmh.config import policy_tag

    a, b = _turn_loop(), dataclasses.replace(_turn_loop(), name="other_scene")

    def draws(cfg, wl, seed=0):
        p = build_policy(cfg)
        p.reset(wl, seed=seed)
        return [p.select(_cache(41), 41) for _ in range(5)]

    for cfg in ({"name": "view_overlap", "sink": 1, "window": 4, "k": 4, "rank": "random"},
                {"name": "coverage", "sink": 1, "window": 4, "k": 4, "spread": "stratified"}):
        assert draws(cfg, a) == draws(cfg, b)                                  # default: one shared schedule
        ps = {**cfg, "per_scene": True}
        assert draws(ps, a) != draws(ps, b)                                    # per scene: its own schedule
        assert draws(ps, a) == draws(ps, dataclasses.replace(b, name=a.name))  # by name only, reproducible
        assert draws(ps, a) != draws(ps, a, seed=1)
        assert "per_scene" not in build_policy(cfg).params                     # unset: earlier tags unchanged
    vo = {"name": "view_overlap", "sink": 1, "window": 4, "k": 4, "rank": "random"}
    p = build_policy({**vo, "per_scene": True, "policy_seed": 1})
    p.reset(a, seed=7)
    q = build_policy({**vo, "per_scene": True, "policy_seed": 1})
    q.reset(a, seed=0)
    assert p.select(_cache(41), 41) == q.select(_cache(41), 41)               # policy_seed still overrides
    assert policy_tag({**vo, "per_scene": True}) == "view_overlap-k4-per_sceneTrue-rankrandom-sink1-window4"
    with pytest.raises(ValueError):
        build_policy({"name": "view_overlap", "rank": "overlap", "per_scene": True})
    with pytest.raises(ValueError):
        build_policy({"name": "coverage", "spread": "even", "per_scene": True})


def test_coverage_gap_per_scene_breaks_ties_at_random():
    # RQ3 stage 8: same rule (a smallest-gap chunk goes), ties broken by a per-scene RNG -> a schedule per scene
    import dataclasses

    from wmh.config import policy_tag

    def irreversible(cfg, name, seed=0, k=4):
        p = build_policy({"name": "coverage", "sink": 1, "window": k, "k": k, "spread": "gap", **cfg})
        p.reset(dataclasses.replace(_turn_loop(), name=name), seed=seed)
        kept, hist = [], []
        for t in range(1, 61):
            kept = p.select(_cache_of(kept + [t - 1]), t)
            hist.append(kept)
        return hist

    def dist(hist, t0=45):    # mean over chunks t0..60 and past chunks of the distance to the nearest kept chunk
        return np.mean([np.abs(np.arange(t)[:, None] - np.asarray(hist[t - 1])[None]).min(1).mean()
                        for t in range(t0, 61)])

    for k in (2, 4, 8):    # stage 9: budget 5
        det = irreversible({}, "a", k=k)
        assert irreversible({}, "b", k=k) == det                                   # unset: one schedule
        a, b = irreversible({"per_scene": True}, "a", k=k), irreversible({"per_scene": True}, "b", k=k)
        assert a == irreversible({"per_scene": True}, "a", k=k)                    # reproducible
        assert a != b and a[-1] != det[-1] and a != irreversible({"per_scene": True}, "a", seed=1, k=k)
        for h in (a, b):
            assert all(len(s) == min(t, 1 + 2 * k) and s[0] == 0 and s[-k:] == list(range(t - k, t))
                       for t, s in enumerate(h[k:], start=k + 1))
            assert abs(dist(h) - dist(det)) < 0.2                                  # covers history as well
    # no ties -> the deterministic choice: candidates 1, 2, 5 between sink 0 and window 6 (bounds -1, 7):
    # gaps 2, 4, 4 -> drop 1 whatever the RNG
    p = _cov(sink=1, window=1, k=2, spread="gap", per_scene=True)
    assert all(p.select(_cache_of([0, 1, 2, 5, 6]), 7) == [0, 2, 5, 6] for _ in range(10))
    assert policy_tag({"name": "coverage", "sink": 1, "window": 4, "k": 4, "spread": "gap", "per_scene": True}) \
        == "coverage-k4-per_sceneTrue-sink1-spreadgap-window4"
    assert "per_scene" not in build_policy({"name": "coverage", "spread": "gap"}).params


def test_view_overlap_needs_poses():
    p = build_policy({"name": "view_overlap", "sink": 1, "window": 1, "k": 1})
    with pytest.raises(ValueError):
        p.select(_cache(6), 6)


def test_readmit_flag():
    assert build_policy({"name": "view_overlap", "sink": 1, "window": 1, "k": 1}).readmit is False
    p = build_policy({"name": "view_overlap", "sink": 1, "window": 1, "k": 1, "readmit": True})
    assert p.readmit is True and "readmit" not in p.params
    with pytest.raises(ValueError):
        build_policy({"name": "native", "readmit": True})


def test_view_overlap_readmit_picks_from_all_history():
    # Re-admission = the same select over every past chunk: chunk 3 (same view as chunk 9) comes back
    # although an irreversible cache of budget 4 would have dropped it long before
    vo = _vo(sink=1, window=2, k=1)
    cache = []
    for step in range(1, 10):
        cache = vo.select([m for m in _cache(step) if m.idx in set(cache) | {step - 1}], step)
    assert 3 not in cache
    assert vo.select(_cache(9), 9) == [0, 3, 7, 8]


# ---------------------------------------------------------------- coverage (RQ3 phase B stage 3)

def _cov(**kw):
    p = build_policy({"name": "coverage", **kw})
    p.reset(_turn_loop(), seed=0)
    return p


def test_coverage_k0_is_sink_window():
    sw = build_policy({"name": "sink_window", "sink": 1, "window": 3})
    for spread in ("even", "stratified", "gap"):
        cov = _cov(sink=1, window=3, k=0, spread=spread)
        for step in range(1, 13):
            assert cov.select(_cache(step), step) == sw.select(_cache(step), step)


def test_coverage_even_takes_the_middle_of_each_stratum():
    # step 21, window 4: older candidates 1..16 (16 chunks), 4 strata of 4: 1-4, 5-8, 9-12, 13-16
    assert _cov(sink=1, window=4, k=4).select(_cache(21), 21) == [0, 3, 7, 11, 15, 17, 18, 19, 20]
    # uneven split, 10 candidates (1..10) in 3 strata [0, 3), [3, 6), [6, 10): positions 1, 4, 8
    assert _cov(sink=1, window=2, k=3).select(_cache(13), 13) == [0, 2, 5, 9, 11, 12]


def test_coverage_stratified_one_per_stratum_and_seeded():
    a, b = _cov(sink=1, window=4, k=4, spread="stratified"), _cov(sink=1, window=4, k=4, spread="stratified")
    picks = []
    for _ in range(20):
        sa = a.select(_cache(41), 41)
        assert sa == b.select(_cache(41), 41)
        extra = [i for i in sa if 0 < i < 37]                  # candidates 1..36, strata of 9
        assert [(i - 1) // 9 for i in extra] == [0, 1, 2, 3]
        picks.append(tuple(extra))
    assert len(set(picks)) > 1                                 # redrawn every step


def test_coverage_gap_thins_smallest_gap_first():
    # candidates 1..6 between sink 0 and window 7, 8 (bounds -1, 9): all gaps 2 -> drop 1 (oldest on ties);
    # then 3 (gap 2..4), then 5 (4..6), then 6 (4..7 = 3 < 4)
    assert _cov(sink=1, window=2, k=2, spread="gap").select(_cache(9), 9) == [0, 2, 4, 7, 8]


def test_coverage_gap_irreversible_keeps_a_spread():
    # irreversible: before chunk t the cache is what was kept before chunk t - 1, plus chunk t - 1
    cov, sw = _cov(sink=1, window=8, k=8, spread="gap"), _cov(sink=1, window=8, k=8, spread="even")
    kept_gap = kept_even = []
    for t in range(1, 61):
        kept_gap = cov.select(_cache_of(kept_gap + [t - 1]), t)
        kept_even = sw.select(_cache_of(kept_even + [t - 1]), t)
    assert kept_gap == [0, 8, 12, 16, 22, 28, 33, 38, 45] + list(range(52, 60))
    assert kept_even == list(range(8)) + list(range(51, 60))     # why `even` is run only with readmit
    cov9, kept9 = _cov(sink=1, window=4, k=4, spread="gap"), []    # stage 7: budget 9
    for t in range(1, 61):
        kept9 = cov9.select(_cache_of(kept9 + [t - 1]), t)
    assert kept9 == [0, 8, 19, 36, 52, 56, 57, 58, 59]
    cov5, kept5 = _cov(sink=1, window=2, k=2, spread="gap"), []    # stage 9: budget 5
    for t in range(1, 61):
        kept5 = cov5.select(_cache_of(kept5 + [t - 1]), t)
    assert kept5 == [0, 25, 49, 58, 59]
    for (w, k), want in {(4, 4): [0, 52, 102, 151, 202], (8, 8): [0, 16, 38, 72, 100, 119, 140, 167, 200],
                         (12, 4): [0, 52, 102, 151, 202],     # stage 12: 1+4+4's spread chunks behind a 12-chunk window
                         (4, 12): [0, 16, 36, 52, 64, 78, 98, 122, 137, 152, 171, 190, 213],
                         # stage 13: the minimal-window end of the split curve
                         (2, 14): [0, 16, 34, 46, 64, 78, 92, 110, 134, 147, 162, 179, 196, 213, 236],
                         (1, 15): [0, 16, 33, 45, 60, 84, 99, 116, 127, 140, 154, 168, 183, 199, 215, 238],
                         # stage 14: the 2-chunk-window rule at 9 and 33
                         (2, 6): [0, 40, 62, 100, 121, 158, 197],
                         (2, 30): [0, 8, 16, 24, 32, 40, 48, 56, 66, 72, 78, 84, 90, 96, 102, 110, 120, 130, 140, 147, 154,
                                   161, 168, 175, 182, 189, 196, 205, 214, 223, 232],
                         # stage 15: the window side of the split at 9
                         (6, 2): [0, 97, 193], (3, 5): [0, 56, 97, 129, 169, 224],
                         # stage 17: the window side of the split at 33
                         (4, 28): [0, 8, 16, 24, 32, 40, 48, 56, 68, 80, 86, 92, 98, 108, 118, 128, 133, 140, 147, 154,
                                   161, 168, 175, 182, 191, 200, 209, 220, 231],
                         (8, 24): [0, 8, 16, 24, 32, 40, 48, 60, 72, 84, 94, 104, 114, 128, 135, 142, 149, 156, 165, 174,
                                   183, 194, 205, 216, 229],
                         (16, 16): [0, 16, 32, 44, 56, 66, 76, 90, 104, 122, 133, 144, 157, 170, 185, 200, 217],
                         # stage 19: the blind test at 25
                         (2, 22): [0, 8, 16, 24, 32, 40, 50, 62, 74, 82, 92, 102, 116, 130, 144, 153, 162, 171, 182, 193,
                                   206, 219, 232],
                         (8, 16): [0, 16, 32, 44, 56, 66, 76, 90, 104, 122, 133, 144, 157, 170, 185, 200, 217]}.items():
        cov, kept = _cov(sink=1, window=w, k=k, spread="gap"), []    # stage 11: the 241-chunk out-and-back scenes
        for t in range(1, 241):
            kept = cov.select(_cache_of(kept + [t - 1]), t)
        assert kept == want + list(range(240 - w, 240))
    for (w, k), want in {(4, 12): [0, 4, 8, 12, 16, 20, 24, 30, 36, 39, 42, 47, 52],     # stage 13: budget 17 splits
                         (1, 15): [0, 4, 8, 12, 16, 20, 24, 28, 33, 36, 39, 42, 45, 48, 51, 55],    # on the loops
                         (2, 6): [0, 8, 18, 26, 33, 40, 49],                                        # stage 14
                         (2, 30): list(range(0, 54, 2)) + [54, 55, 56, 57],
                         (4, 28): list(range(0, 56, 2)) + [55],                                     # stage 17
                         (8, 24): [0] + list(range(4, 50, 2)) + [51],
                         (16, 16): [0, 4, 8, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 35, 38, 41],
                         # stage 19: the blind test at 25
                         (2, 22): [0, 4, 8, 12] + list(range(16, 46, 2)) + [47, 50, 53, 56],
                         (8, 16): [0, 4, 8, 12, 16, 20, 24, 26, 28, 30, 32, 35, 38, 41, 44, 47, 50]}.items():
        cov, kept = _cov(sink=1, window=w, k=k, spread="gap"), []
        for t in range(1, 61):
            kept = cov.select(_cache_of(kept + [t - 1]), t)
        assert kept == want + list(range(60 - w, 60))



def test_coverage_gap_other_splits_of_budget_5():
    # RQ3 stage 10: 1+1+3 spreads 3 slots behind a 1-chunk window; 1+3+1 can't spread one slot irreversibly:
    # the kept chunk a and the chunk leaving the window b = t - 4 leave gaps t - 4 - 0 (dropping a) vs t - 3 - a
    # (dropping b), so once a > 1 the newcomer always goes and a freezes near the start
    import dataclasses

    def irreversible(window, k, name="a", **cfg):
        p = build_policy({"name": "coverage", "sink": 1, "window": window, "k": k, "spread": "gap", **cfg})
        p.reset(dataclasses.replace(_turn_loop(), name=name), seed=0)
        kept, hist = [], []
        for t in range(1, 61):
            kept = p.select(_cache_of(kept + [t - 1]), t)
            hist.append(kept)
        return hist

    assert irreversible(1, 3)[-1] == [0, 21, 32, 52, 59]
    assert irreversible(3, 1)[-1] == [0, 2, 57, 58, 59]
    for name in ("a", "b", "rq2_loop_5", "rq2_loop_72"):
        h = irreversible(3, 1, name, per_scene=True)
        assert all(s[0] == 0 and s[-3:] == list(range(t - 3, t)) for t, s in enumerate(h[3:], start=4))
        slot = h[-1][1]
        assert 2 <= slot <= 9 and all(s[1] == slot for s in h[slot + 4:])     # frozen from chunk slot + 5 on
        h = irreversible(1, 3, name, per_scene=True)
        assert all(len(s) == min(t, 5) and s[-1] == t - 1 for t, s in enumerate(h, start=1))
    assert irreversible(1, 3, "a", per_scene=True) != irreversible(1, 3, "b", per_scene=True)


def test_coverage_short_history_keeps_all():
    assert _cov(sink=1, window=2, k=2, spread="stratified").select(_cache(4), 4) == [0, 1, 2, 3]


def test_coverage_rejects_unknown_spread():
    with pytest.raises(ValueError):
        build_policy({"name": "coverage", "spread": "log"})
