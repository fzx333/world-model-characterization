import importlib.util
import json

from wmh.config import PROJECT_ROOT

spec = importlib.util.spec_from_file_location("evaluate", PROJECT_ROOT / "scripts" / "evaluate.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)


def test_force_recomputes_only_selected_scorers(tmp_path, monkeypatch):
    (tmp_path / "eval.json").write_text(json.dumps({"revisit_lpips": {"0->2": 0.3}, "camera": {"old": 1}}))
    monkeypatch.setattr(ev, "evaluate", lambda run, scorers, done: {**done, "camera": done.get("camera", {"new": 1})})
    assert ev.score_and_write(tmp_path, ["camera"], force=False) is False      # already scored
    assert ev.score_and_write(tmp_path, ["camera"], force=True) is True
    assert json.loads((tmp_path / "eval.json").read_text()) == {"revisit_lpips": {"0->2": 0.3}, "camera": {"new": 1}}


def test_control_pairs_same_gap_not_revisit_seeded():
    from wmh.eval.revisit import control_pairs

    revisits = [(1, 5), (2, 6), (0, 3)]
    ctl = control_pairs(revisits, set(range(10)) - {9}, n_control=3)
    assert set(ctl) == {(1, 5), (2, 6), (0, 3)}
    for (a, b), ps in ctl.items():
        assert len(ps) == 3 and len(set(ps)) == 3
        assert all(d - c == b - a and (c, d) not in revisits and d <= 8 for c, d in ps)
    assert ctl == control_pairs(revisits, set(range(9)), n_control=3)       # deterministic
    # Pairs whose keyframes are missing are skipped; a gap with no non-revisit pair gets [].
    assert control_pairs([(0, 2), (1, 3)], {0, 1, 2, 3}) == {(0, 2): [], (1, 3): []}
    assert control_pairs([(0, 2)], {0, 1}) == {}


def test_revisit_reruns_when_control_missing(tmp_path, monkeypatch):
    import wmh.eval.revisit as rv

    run = tmp_path
    (run / "config.yaml").write_text("workload: {name: w}\nmodel: {name: m}\n")
    (run / "eval.json").write_text(json.dumps({"revisit_lpips": {"0->2": 0.3}}))

    class W:
        revisit_pairs, meta, chunk_actions, poses = [(0, 2)], {}, [], None
    monkeypatch.setattr(ev, "workload_path", lambda name: name)
    monkeypatch.setattr(ev.Workload, "load", staticmethod(lambda p: W))
    monkeypatch.setattr(rv, "score_run", lambda r, p: {"revisit_lpips": {"0->2": 0.3}, "revisit_control": {"0->2": {}},
                                                       "frame_change": {"lpips": {}, "mae": {}}})
    assert ev.score_and_write(run, ["revisit"], force=False) is True
    assert set(json.loads((run / "eval.json").read_text())) == {"revisit_lpips", "revisit_control", "frame_change"}
    assert ev.score_and_write(run, ["revisit"], force=False) is False
