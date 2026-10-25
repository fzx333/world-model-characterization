import importlib.util
import json

import numpy as np
import pytest

from wmh.config import PROJECT_ROOT
from wmh.workloads import wbench_loader as wl
from wmh.workloads.camera import per_step_actions, trajectory

WBENCH_NAV = PROJECT_ROOT / "third_party" / "WBench" / "src" / "models" / "navigation.py"


@pytest.fixture
def wbench(tmp_path, monkeypatch):
    """A fake data/wbench with one navigation case and one mixed case."""
    root = tmp_path / "data" / "wbench"
    (root / "cases").mkdir(parents=True)
    cases = {
        "7": {"id": "7", "environment_prompt": "A street.", "character_prompt": "A first-person viewer.",
              "perspective_prompt": "First-person view.",
              "settings": {"perspective": "first_person", "initial_image": "images/case_7.jpg"},
              "interactions": [{"turn": 1, "type": "navigation", "action": "W"},
                               {"turn": 2, "type": "navigation", "action": "W+right"},
                               {"turn": 3, "type": "navigation", "action": "S+D"}]},
        "e_2": {"id": "e_2", "environment_prompt": "A room.",
                "settings": {"perspective": "third_person", "initial_image": "images/case_e_2.jpg"},
                "interactions": [{"turn": 1, "type": "navigation", "action": "left"},
                                 {"turn": 2, "type": "event_edit", "action": "It starts raining."}]},
    }
    for cid, c in cases.items():
        (root / "cases" / f"case_{cid}.json").write_text(json.dumps(c))
    monkeypatch.setattr(wl, "WBENCH_ROOT", root)
    monkeypatch.setattr(wl, "PROJECT_ROOT", tmp_path)
    return root


def test_list_cases(wbench):
    assert wl.list_cases() == ["7", "e_2"]
    assert wl.list_cases("navigation") == ["7"]
    assert wl.list_cases(perspective="third_person") == ["e_2"]


def test_load_case(wbench):
    w = wl.load_case(7, chunks_per_turn=2)
    assert w.name == "wbench_7" and w.init_image == "data/wbench/images/case_7.jpg"
    assert w.prompt == "A street. First-person view."      # first-person character prompt dropped
    assert w.num_chunks == 6 and w.meta["turns"] == ["W", "W+right", "S+D"]
    assert w.chunk_actions[0] == {"move": [1, 0], "yaw": 0.0, "pitch": 0.0}
    assert w.chunk_actions[2] == {"move": [1, 0], "yaw": pytest.approx(7.2), "pitch": 0.0}
    assert w.chunk_actions[5]["move"] == [-1, 1]


def test_load_case_takes_navigation_prefix(wbench):
    w = wl.load_case("e_2", chunks_per_turn=1)
    assert w.num_chunks == 1 and w.meta["turns_total"] == 2
    assert w.chunk_actions[0]["yaw"] == pytest.approx(-7.2)


def test_move_vector_matches_named_moves():
    named = trajectory([{"move": "forward"}, {"move": "right"}], move_step=0.3)
    vec = trajectory([{"move": [1, 0]}, {"move": [0, 1]}], move_step=0.3)
    assert np.allclose(named, vec)
    diag = trajectory(per_step_actions([{"move": [1, 1]}], [4]), move_step=0.3)
    assert np.allclose(diag[-1][:3, 3], [1.2, 0, 1.2])


@pytest.mark.skipif(not WBENCH_NAV.exists(), reason="third_party/WBench not checked out")
def test_key_table_matches_wbench():
    spec = importlib.util.spec_from_file_location("wbench_navigation", WBENCH_NAV)
    nav = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nav)
    assert wl.SINGLE_KEY_NAV == nav.SINGLE_KEY_NAV
    for a in ["W", "W+D", "S+left", "up", "stop", "It starts raining."]:
        assert wl.action_to_navigation(a) == nav.action_to_navigation(a)
