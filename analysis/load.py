"""Load run directories into DataFrames for plotting."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

from wmh.config import policy_tag
from wmh.core.rundir import read_status


def _run_columns(run: Path) -> dict:
    with open(run / "config.yaml") as f:
        cfg = yaml.safe_load(f)
    status = read_status(run)
    meta = json.loads((run / "meta.json").read_text()) if (run / "meta.json").exists() else {}
    return {
        "status": status.get("status"),         # complete / oom / None (older or running)
        "oom_chunk": status.get("oom_chunk"),
        "gpu": meta.get("gpu"),                 # keep sites apart: H100 vs B200
        "gpu_mem_bytes": meta.get("gpu_mem_bytes"),
        "experiment": cfg["experiment"],
        "model": cfg["model"]["name"],
        "workload": cfg["workload"]["name"],
        "policy": policy_tag(cfg["policy"]),
        "policy_name": cfg["policy"]["name"],
        **{f"policy_{k}": v for k, v in cfg["policy"].items() if k != "name"},
        "mode": cfg["mode"],
        "seed": cfg["seed"],
    }


def load_traces(root: str | Path, include_partial: bool = False, warmup_chunks: int = 0) -> pd.DataFrame:
    """One row per chunk across all runs under `root`; phase_ms is flattened into t_<phase>_ms
    columns, and (instrumented runs) extra.attn_phase_ms into t_attn_<phase>_ms."""
    frames = []
    for trace in sorted(Path(root).rglob("trace.jsonl")):
        run = trace.parent
        if not include_partial and not (run / "DONE").exists():
            continue
        df = pd.read_json(trace, lines=True)
        if "phase_ms" in df:
            phases = pd.json_normalize(df.pop("phase_ms")).add_prefix("t_").add_suffix("_ms")
            df = pd.concat([df, phases], axis=1)
        if "extra" in df:
            attn = [e.get("attn_phase_ms", {}) if isinstance(e, dict) else {} for e in df["extra"]]
            if any(attn):
                df = pd.concat([df, pd.DataFrame(attn).add_prefix("t_attn_").add_suffix("_ms")], axis=1)
        df = df.assign(**_run_columns(run))
        frames.append(df[df.chunk_idx >= warmup_chunks])
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def load_evals(root: str | Path) -> pd.DataFrame:
    """One row per scored run."""
    rows = []
    for ev in sorted(Path(root).rglob("eval.json")):
        with open(ev) as f:
            scores = json.load(f)
        rows.append({**_run_columns(ev.parent), **pd.json_normalize(scores).iloc[0].to_dict()})
    return pd.DataFrame(rows)
