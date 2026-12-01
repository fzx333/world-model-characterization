"""Run directories: one self-describing folder per (experiment, model, workload, policy, mode, seed).

    runs/<exp>/<model>/<workload>/<policy_tag>/<mode>-seed<k>/
        config.yaml  meta.json  trace.jsonl  video.mp4  keyframes/  status.json  DONE  [eval.json]

`status.json` says how a finished run ended: "complete", or "oom" with the chunk that
ran out of memory. An OOM run is still DONE: hitting the memory wall is the result.
"""

from __future__ import annotations

import json
import platform
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

from wmh.config import PROJECT_ROOT, RunSpec


def run_dir(spec: RunSpec) -> Path:
    root = Path(spec.output_root)
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    return root / spec.run_id


def ended_in_oom(path: Path) -> bool:
    f = path / "status.json"
    return f.exists() and json.loads(f.read_text()).get("status") == "oom"


def is_complete(path: Path) -> bool:
    return (path / "DONE").exists()


def mark_done(path: Path) -> None:
    (path / "DONE").touch()


def write_status(path: Path, status: dict) -> None:
    with open(path / "status.json", "w") as f:
        json.dump(status, f, indent=2)


def read_status(path: Path) -> dict:
    """{} for runs that predate status.json or are still running."""
    p = path / "status.json"
    if not p.exists():
        return {}
    with open(p) as f:
        return json.load(f)


def write_config(path: Path, spec: RunSpec) -> None:
    with open(path / "config.yaml", "w") as f:
        yaml.safe_dump(spec.to_dict(), f, sort_keys=False)


def _git(*args: str) -> str | None:
    try:
        return subprocess.check_output(["git", "-C", str(PROJECT_ROOT), *args],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def collect_meta() -> dict:
    meta = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "host": socket.gethostname(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
        "submodules": _git("submodule", "status"),
    }
    try:
        import torch

        meta["torch"] = torch.__version__
        meta["cuda"] = torch.version.cuda
        if torch.cuda.is_available():
            meta["gpu"] = torch.cuda.get_device_name()
            meta["gpu_mem_bytes"] = torch.cuda.get_device_properties(0).total_memory
    except ImportError:
        pass
    return meta


def write_meta(path: Path) -> None:
    with open(path / "meta.json", "w") as f:
        json.dump(collect_meta(), f, indent=2)
