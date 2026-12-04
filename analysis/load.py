"""Load run directories into DataFrames for plotting."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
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
    columns, and (instrumented runs) extra.attn_phase_ms into t_attn_<phase>_ms. Runs whose
    adapter picks its context inside step() (HY-World's retrieval) also get `ctx_chunks`, the
    list of chunk indices that chunk attended to (None for other runs' rows); evicting policies record it
    too. Re-admission runs (policy `readmit`) also get `readmitted` (chunks restored from host memory
    before that chunk), `host_kv_bytes` and `host_rss_bytes`, and their `t_kv_swap_ms` (clean runs too)."""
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
            ctx = [e.get("ctx_chunks") if isinstance(e, dict) else None for e in df["extra"]]
            if any(c is not None for c in ctx):
                df["ctx_chunks"] = ctx
            for key in ("readmitted", "host_kv_bytes", "host_rss_bytes"):   # re-admission runs (RQ3 stage 2)
                vals = [e.get(key) if isinstance(e, dict) else None for e in df["extra"]]
                if any(v is not None for v in vals):
                    df[key] = vals
        df = df.assign(**_run_columns(run))
        frames.append(df[df.chunk_idx >= warmup_chunks])
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def load_evals(root: str | Path) -> pd.DataFrame:
    """One row per scored run. Per-pair revisit scores and per-chunk fidelity / WBench scores are left out; see
    load_revisit / load_fidelity / load_wbench. WBench's own whole-video scores are kept (`wbench.video.<metric>`)."""
    rows = []
    for ev in sorted(Path(root).rglob("eval.json")):
        with open(ev) as f:
            scores = json.load(f)
        for k in ("revisit_lpips", "revisit_control", "frame_change", "fidelity"):
            scores.pop(k, None)
        if "wbench" in scores:
            scores["wbench"] = {"video": scores["wbench"].get("video", {})}
        flat = pd.json_normalize(scores).iloc[0].to_dict() if scores else {}
        rows.append({**_run_columns(ev.parent), **flat})
    return pd.DataFrame(rows)


def load_revisit(root: str | Path) -> pd.DataFrame:
    """One row per scored revisit pair: run columns + first, revisit, gap (chunks), lpips,
    lpips_control (mean LPIPS of the pair's same-gap, phase-matched control pairs; NaN if it has
    none or the run predates controls), n_control, and offset_deg (actual angle between the
    two views, from the camera scorer; NaN without it)."""
    rows = []
    for ev in sorted(Path(root).rglob("eval.json")):
        with open(ev) as f:
            ev_json = json.load(f)
        scores = ev_json.get("revisit_lpips")
        if not scores:
            continue
        offsets = (ev_json.get("camera") or {}).get("pair_offset_deg", {})
        controls = ev_json.get("revisit_control") or {}
        run = _run_columns(ev.parent)
        for key, value in scores.items():
            first, revisit = map(int, key.split("->"))
            ctl = list((controls.get(key) or {}).values())
            rows.append({**run, "first": first, "revisit": revisit, "gap": revisit - first, "lpips": value,
                         "lpips_control": float(np.mean(ctl)) if ctl else float("nan"), "n_control": len(ctl),
                         "offset_deg": offsets.get(key, float("nan"))})
    return pd.DataFrame(rows)


def load_fidelity(root: str | Path) -> pd.DataFrame:
    """One row per (run, reference, chunk) of the `fidelity` scorer (RQ3 phase B): run columns + ref
    (`<experiment>/<model>/<workload>/<policy>/<mode-seed>` of the reference run), ref_policy, ref_seed,
    chunk, lpips, psnr (inf = identical frames). Instrumented runs are included if they were scored."""
    rows = []
    for ev in sorted(Path(root).rglob("eval.json")):
        with open(ev) as f:
            fid = json.load(f).get("fidelity")
        if not fid:
            continue
        run = _run_columns(ev.parent)
        for ref, sc in fid.items():
            ref_policy, ref_seed = ref.split("/")[3], int(ref.rsplit("seed", 1)[1])
            for c, v in sc["lpips"].items():
                rows.append({**run, "ref": ref, "ref_policy": ref_policy, "ref_seed": ref_seed, "chunk": int(c),
                             "lpips": v, "psnr": sc["psnr"][c]})
    return pd.DataFrame(rows)


def load_wbench(root: str | Path) -> pd.DataFrame:
    """One row per (run, chunk) of the `wbench` scorer (WBench tier-1 metrics per chunk, `wmh/eval/wbench_metrics.py`):
    run columns + chunk + one column per per-chunk metric (NaN where a metric has no anchor in that chunk)."""
    rows = []
    for ev in sorted(Path(root).rglob("eval.json")):
        with open(ev) as f:
            wb = json.load(f).get("wbench")
        if not wb:
            continue
        run = _run_columns(ev.parent)
        per = wb["chunks"]
        for c in sorted({int(c) for m in per.values() for c in m}):
            rows.append({**run, "chunk": c, **{m: per[m].get(str(c), float("nan")) for m in per}})
    return pd.DataFrame(rows)


def load_frame_change(root: str | Path) -> pd.DataFrame:
    """One row per chunk with a previous chunk-end frame: run columns + chunk_idx,
    frame_change_lpips and frame_change_mae (mean |pixel difference|, 0-255) between that
    chunk's last frame and the previous chunk's (revisit scorer)."""
    rows = []
    for ev in sorted(Path(root).rglob("eval.json")):
        with open(ev) as f:
            fc = json.load(f).get("frame_change")
        if not fc:
            continue
        run = _run_columns(ev.parent)
        for c, v in fc["lpips"].items():
            rows.append({**run, "chunk_idx": int(c), "frame_change_lpips": v,
                         "frame_change_mae": fc["mae"].get(c, float("nan"))})
    return pd.DataFrame(rows)


def load_camera(root: str | Path) -> pd.DataFrame:
    """One row per chunk of each camera-scored run: commanded and generated yaw/pitch at the
    chunk's last frame (degrees, relative to the start) and err_deg, the angle between them."""
    from wmh.eval.camera import angle_between

    def rot(yaw, pitch):
        y, p = np.radians(yaw), np.radians(pitch)
        Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
        Rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
        return Ry @ Rx

    rows = []
    for ev in sorted(Path(root).rglob("eval.json")):
        with open(ev) as f:
            cam = json.load(f).get("camera")
        if not cam:
            continue
        run = _run_columns(ev.parent)
        for c, frame in enumerate(cam["chunk_end_frame"]):
            cy, cp = cam["cmd_yaw"][c], cam["cmd_pitch"][c]
            gy, gp = cam["frame_yaw"][frame], cam["frame_pitch"][frame]
            rows.append({**run, "chunk_idx": c, "cmd_yaw": cy, "cmd_pitch": cp, "gen_yaw": gy,
                         "gen_pitch": gp, "err_deg": angle_between(rot(cy, cp), rot(gy, gp))})
    return pd.DataFrame(rows)
