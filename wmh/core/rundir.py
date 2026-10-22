"""Run directories: one self-describing folder per (experiment, model, workload, policy, mode, seed).

    runs/<exp>/<model>/<workload>/<policy_tag>/<mode>-seed<k>/
        config.yaml  meta.json  trace.jsonl  video.mp4  keyframes/  DONE  [eval.json]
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


def is_complete(path: Path) -> bool:
    return (path / "DONE").exists()


def mark_done(path: Path) -> None:
    (path / "DONE").touch()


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
