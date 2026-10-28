"""Materialize workload configs into data/workloads/<name>.json.

    python scripts/build_workloads.py                    # all configs/workloads/*.yaml
    python scripts/build_workloads.py rq1_case_a_x300    # by config file name

A config with `base_cases: [..]` (instead of `base_case`) builds one workload per case;
its `name` must contain `{case}`. `grid: {param: [values]}` builds one per combination.

`mirror: true` flips the base's image left-right (written next to the workload JSON) and
mirrors its actions, before the builder runs: a model that treats left and right alike
should then produce the mirror image of the unmirrored session.

`base_example: "03"` takes the base from LingBot's own examples (image, prompt, camera path;
wmh/workloads/upstream_examples.py) instead of WBench.
"""

from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

from wmh.config import CONFIG_ROOT, PROJECT_ROOT, expand_workload_config, load_yaml, workload_path
from wmh.workloads.builders import BUILDERS, mirror_action
from wmh.workloads.schema import Workload
from wmh.workloads.upstream_examples import load_example
from wmh.workloads.wbench_loader import load_case


def mirrored(base: Workload, name: str) -> Workload:
    from PIL import Image, ImageOps   # only needed here; keeps wmh's own deps to numpy + pyyaml

    src = Path(base.init_image)
    img = Image.open(src if src.is_absolute() else PROJECT_ROOT / src)
    out = workload_path(name).with_suffix(".mirror.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    ImageOps.mirror(img).save(out)
    return dataclasses.replace(base, init_image=str(out.relative_to(PROJECT_ROOT)),
                               chunk_actions=[mirror_action(a) for a in base.chunk_actions],
                               source=f"{base.source} (mirrored)", meta={**base.meta, "mirrored": True})


def build(cfg: dict) -> None:
    # `base:` defines the base case inline (Workload fields), for workloads not drawn from WBench.
    # `base_options:` are passed to the WBench loader (chunks_per_turn, yaw_deg_per_frame, ...).
    # `base_example:` takes it from LingBot's examples/ (image, prompt, camera path).
    if "base" in cfg:
        base = Workload(**cfg["base"])
    elif "base_example" in cfg:
        base = load_example(cfg["base_example"])
    else:
        base = load_case(cfg["base_case"], **cfg.get("base_options", {}))
    if cfg.get("mirror"):
        base = mirrored(base, cfg["name"])
    params = {k: v for k, v in cfg.items()
              if k not in ("name", "builder", "base_case", "base", "base_example", "base_options", "mirror")}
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
