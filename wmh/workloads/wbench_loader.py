"""Load WBench cases into the canonical Workload format.

Case data is the Hugging Face dataset meituan-longcat/WBench, downloaded to
`data/wbench/` (cases/case_<id>.json, images/case_<id>.jpg). Only navigation turns
are modeled: a case contributes its leading run of navigation turns.

Mapping (from WBench's navigation intent layer, third_party/WBench/src/models/navigation.py,
and its LingBot reference adapter, examples/lingbot/):
- action keys -> {"move": [forward, right], "yaw": ±1, "pitch": ±1}; "W+D" sums component-wise
- yaw/pitch signs become degrees at `yaw_deg_per_frame` / `pitch_deg_per_frame`
  (WBench's LingBot adapter: 0.6 / 0.3); translation speed is the model's `move_step`
- each 4 s turn becomes `chunks_per_turn` chunks of `frames_per_chunk` frames
  (default 5 x 12 = 3.75 s at 16 fps, the closest fit for LingBot's 12-frame chunks)
- prompt: environment + character + perspective prompts, as in WBench's LingBot adapter
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from wmh.config import DATA_ROOT, PROJECT_ROOT
from wmh.workloads.schema import Workload

WBENCH_ROOT = DATA_ROOT / "wbench"

# Same table as WBench's SINGLE_KEY_NAV (tests/test_wbench_loader.py checks they match).
SINGLE_KEY_NAV = {
    "W":     {"move": [1, 0],  "yaw": 0,  "pitch": 0},
    "S":     {"move": [-1, 0], "yaw": 0,  "pitch": 0},
    "A":     {"move": [0, -1], "yaw": 0,  "pitch": 0},
    "D":     {"move": [0, 1],  "yaw": 0,  "pitch": 0},
    "→":     {"move": [0, 0],  "yaw": 1,  "pitch": 0},
    "right": {"move": [0, 0],  "yaw": 1,  "pitch": 0},
    "←":     {"move": [0, 0],  "yaw": -1, "pitch": 0},
    "left":  {"move": [0, 0],  "yaw": -1, "pitch": 0},
    "↑":     {"move": [0, 0],  "yaw": 0,  "pitch": 1},
    "up":    {"move": [0, 0],  "yaw": 0,  "pitch": 1},
    "↓":     {"move": [0, 0],  "yaw": 0,  "pitch": -1},
    "down":  {"move": [0, 0],  "yaw": 0,  "pitch": -1},
    "stop":  {"move": [0, 0],  "yaw": 0,  "pitch": 0},
}


def action_to_navigation(action: str) -> dict | None:
    """WBench action key(s) -> navigation intent, or None for a non-navigation action."""
    parts = [p.strip() for p in action.split("+")]
    if not all(p in SINGLE_KEY_NAV for p in parts):
        return None
    fwd = right = yaw = pitch = 0
    for p in parts:
        nav = SINGLE_KEY_NAV[p]
        fwd += nav["move"][0]
        right += nav["move"][1]
        yaw += nav["yaw"]
        pitch += nav["pitch"]
    return {"move": [fwd, right], "yaw": yaw, "pitch": pitch}


def _sort_key(case_id: str):
    """Ids are numeric or lettered (1, e_2, ps_10): group by prefix, then number."""
    m = re.search(r"(\d+)$", case_id)
    return (case_id[:m.start()], int(m.group(1))) if m else (case_id, 0)


def _read(case_id: str) -> dict:
    with open(WBENCH_ROOT / "cases" / f"case_{case_id}.json", encoding="utf-8") as f:
        return json.load(f)


def _nav_prefix(case: dict) -> list[dict]:
    """Navigation intents of the case's leading navigation turns."""
    out = []
    for it in case.get("interactions", []):
        nav = action_to_navigation(it.get("action", "")) if it.get("type") == "navigation" else None
        if nav is None:
            break
        out.append(nav)
    return out


def list_cases(split: str | None = None, perspective: str | None = None) -> list[str]:
    """Case ids, sorted. split="navigation": cases whose every turn is navigation.

    perspective: "first_person" or "third_person".
    """
    ids = []
    for p in (WBENCH_ROOT / "cases").glob("case_*.json"):
        cid = p.stem[len("case_"):]
        case = _read(cid)
        if split == "navigation" and len(_nav_prefix(case)) != len(case.get("interactions", [])):
            continue
        elif split not in (None, "navigation"):
            raise ValueError(f"unknown split {split!r}")
        if perspective and case.get("settings", {}).get("perspective") != perspective:
            continue
        ids.append(cid)
    return sorted(ids, key=_sort_key)


def _caption(case: dict) -> str:
    parts = [case.get("environment_prompt", "").strip()]
    char = case.get("character_prompt", "").strip()
    if char and "first-person viewer" not in char.lower():
        parts.append(char)
    parts.append(case.get("perspective_prompt", "").strip())
    return " ".join(p for p in parts if p) or "A 3D scene."


def load_case(case_id: str | int, chunks_per_turn: int = 5, frames_per_chunk: int = 12,
              yaw_deg_per_frame: float = 0.6, pitch_deg_per_frame: float = 0.3) -> Workload:
    """One WBench case's navigation prefix as a Workload."""
    case_id = str(case_id)
    case = _read(case_id)
    turns = _nav_prefix(case)
    if not turns:
        raise ValueError(f"WBench case {case_id} starts with no navigation turn")

    chunk_actions = []
    for nav in turns:
        action = {"move": nav["move"],
                  "yaw": nav["yaw"] * yaw_deg_per_frame * frames_per_chunk,
                  "pitch": nav["pitch"] * pitch_deg_per_frame * frames_per_chunk}
        chunk_actions.extend(dict(action) for _ in range(chunks_per_turn))

    settings = case.get("settings", {})
    image = WBENCH_ROOT / settings.get("initial_image", f"images/case_{case_id}.jpg")
    return Workload(
        name=f"wbench_{case_id}",
        source=f"wbench:case_{case_id}",
        init_image=str(image.relative_to(PROJECT_ROOT)),
        prompt=_caption(case),
        chunk_actions=chunk_actions,
        meta={"wbench_case": case_id,
              "perspective": settings.get("perspective"),
              "turns": [it["action"] for it in case["interactions"][:len(turns)]],
              "turns_total": len(case.get("interactions", [])),
              "chunks_per_turn": chunks_per_turn},
    )
