"""Materialize workload configs into data/workloads/<name>.json.

    python scripts/build_workloads.py                    # all configs/workloads/*.yaml
    python scripts/build_workloads.py rq1_case_a_x300    # by config file name

A config with `base_cases: [..]` (instead of `base_case`) builds one workload per case;
its `name` must contain `{case}`.
"""

from __future__ import annotations

import argparse

from wmh.config import CONFIG_ROOT, expand_workload_config, load_yaml, workload_path
from wmh.workloads.builders import BUILDERS
from wmh.workloads.schema import Workload
from wmh.workloads.wbench_loader import load_case


def build(cfg: dict) -> None:
    # `base:` defines the base case inline (Workload fields), for workloads not drawn from WBench.
    # `base_options:` are passed to the WBench loader (chunks_per_turn, yaw_deg_per_frame, ...).
    base = (Workload(**cfg["base"]) if "base" in cfg
            else load_case(cfg["base_case"], **cfg.get("base_options", {})))
    params = {k: v for k, v in cfg.items()
              if k not in ("name", "builder", "base_case", "base", "base_options")}
    workload = BUILDERS[cfg["builder"]](base, name=cfg["name"], **params)
    out = workload_path(cfg["name"])
    workload.save(out)
    print(f"{cfg['name']}: {workload.num_chunks} chunks -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    args = ap.parse_args()
    paths = sorted((CONFIG_ROOT / "workloads").glob("*.yaml"))
    if args.names:
        paths = [p for p in paths if p.stem in args.names]
    for p in paths:
        for cfg in expand_workload_config(load_yaml(p)):
            build(cfg)


if __name__ == "__main__":
    main()
