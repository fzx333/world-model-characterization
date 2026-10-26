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
