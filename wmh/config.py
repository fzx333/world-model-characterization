"""YAML configs and experiment-grid expansion.

An experiment file names models, workloads, policies, seeds and modes; the
grid is their cartesian product. Entries are either a name (resolved from
`configs/<kind>/<name>.yaml`) or an inline dict. Inside a dict, any list value
is a sweep axis, e.g. `{name: sink_window, sink: 1, window: [2, 4, 8]}`.
"""

from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_ROOT = PROJECT_ROOT / "configs"
DATA_ROOT = PROJECT_ROOT / "data"

MODES = ("clean", "instrumented")


def workload_path(name: str) -> Path:
    """Materialized workload JSON written by scripts/build_workloads.py."""
    return DATA_ROOT / "workloads" / f"{name}.json"


def load_yaml(path: str | Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f) or {}


def expand_workload_config(cfg: dict) -> list[dict]:
    """One workload config per WBench case for `base_cases: [..]` configs (name has `{case}`),
    and per combination of `grid: {param: [values]}` (name has a `{param}` field for each,
    formatted with str.format, e.g. `m{mirror:d}` for a bool)."""
    cases = cfg.get("base_cases")
    grid = cfg.get("grid", {})
    if cases is None and not grid:
        return [cfg]
    if cases is not None:
        assert "{case}" in cfg["name"], f"{cfg['name']}: base_cases needs a {{case}} in the name"
    for k in grid:
        assert "{" + k in cfg["name"], f"{cfg['name']}: grid needs a {{{k}}} in the name"
    rest = {k: v for k, v in cfg.items() if k not in ("base_cases", "grid")}
    out = []
    for case in (cases if cases is not None else [None]):
        for combo in itertools.product(*grid.values()):
            params = dict(zip(grid, combo))
            c = {**rest, **params, "name": cfg["name"].format(case=case, **params)}
            if case is not None:
                c["base_case"] = case
            out.append(c)
    return out


def _expanded_workload(name: str) -> dict:
    for path in sorted((CONFIG_ROOT / "workloads").glob("*.yaml")):
        for cfg in expand_workload_config(load_yaml(path)):
            if cfg["name"] == name:
                return cfg
    raise FileNotFoundError(f"no workload {name!r} in configs/workloads/")


def resolve(kind: str, entry: str | dict) -> dict:
    """Turn a name into the dict from configs/<kind>/<name>.yaml; dicts merge over a named base.

    Workload names may also come from a multi-case config (`base_cases`, see
    `expand_workload_config`).
    """
    if isinstance(entry, str):
        path = CONFIG_ROOT / kind / f"{entry}.yaml"
        if kind == "workloads" and not path.exists():
            return _expanded_workload(entry)
        return load_yaml(path)
    base = resolve(kind, entry["name"]) if (CONFIG_ROOT / kind / f"{entry['name']}.yaml").exists() else {}
    return {**base, **entry}


def expand_sweep(cfg: dict) -> list[dict]:
    keys = [k for k, v in cfg.items() if isinstance(v, list)]
    if not keys:
        return [cfg]
    out = []
    for combo in itertools.product(*(cfg[k] for k in keys)):
        out.append({**cfg, **dict(zip(keys, combo))})
    return out


def policy_tag(policy: dict) -> str:
    """Directory-safe policy id, e.g. `sink_window-sink1-window8`."""
    params = [f"{k}{v}" for k, v in sorted(policy.items()) if k != "name"]
    return "-".join([policy["name"], *params])


@dataclass(frozen=True)
class RunSpec:
    experiment: str
    model: dict
    workload: dict
    policy: dict
    seed: int
    mode: str
    output_root: str = "runs"
    options: dict = field(default_factory=dict)   # experiment-wide, e.g. capture_attn_mass

    @property
    def model_name(self) -> str:
        return self.model["name"]

    @property
    def workload_name(self) -> str:
        return self.workload["name"]

    @property
    def policy_tag(self) -> str:
        return policy_tag(self.policy)

    @property
    def run_id(self) -> str:
        return "/".join([self.experiment, self.model_name, self.workload_name,
                         self.policy_tag, f"{self.mode}-seed{self.seed}"])

    def to_dict(self) -> dict:
        return asdict(self)


def expand_experiment(path: str | Path) -> list[RunSpec]:
    exp = load_yaml(path)
    for mode in exp.get("modes", ["clean"]):
        assert mode in MODES, f"unknown mode {mode!r}"

    models = [resolve("models", m) for m in exp["models"]]
    workloads = [resolve("workloads", w) for w in exp["workloads"]]
    # A policy entry may carry `workloads: [..]` to run on only those of the experiment's workloads
    # (e.g. a regression check on 2 scenes), and `seeds: [..]` to run with those seeds instead of the
    # experiment's (e.g. a different-seed reference). `seeds` may also map workload -> seeds (RQ3 stage 20: one seed of
    # its own per scene; workloads not in the map don't run). `max_chunks: n` stops those runs after n chunks of the
    # session (same noise and path as the whole session; `RunSpec.options`). None of the three is a policy parameter:
    # they are left out of the tag.
    policies = []
    for entry in exp["policies"]:
        cfg = resolve("policies", entry)
        only = cfg.pop("workloads", None)
        seeds = cfg.pop("seeds", exp.get("seeds", [0]))
        max_chunks = cfg.pop("max_chunks", None)
        if only is not None:
            unknown = set(only) - {w["name"] for w in workloads}
            assert not unknown, f"policy {cfg['name']}: workloads {sorted(unknown)} not in the experiment"
        if isinstance(seeds, dict):
            unknown = set(seeds) - {w["name"] for w in workloads}
            assert not unknown, f"policy {cfg['name']}: seeds of workloads {sorted(unknown)} not in the experiment"
        policies += [(p, only, seeds, max_chunks) for p in expand_sweep(cfg)]

    specs = []
    for model, workload, (policy, only, seeds, max_chunks) in itertools.product(models, workloads, policies):
        # A model without an external cache hook (e.g. HY-World) only runs its native policy.
        if policy["name"] not in model.get("supported_policies", [policy["name"]]):
            continue
        if only is not None and workload["name"] not in only:
            continue
        options = {**exp.get("options", {}), **({"max_chunks": max_chunks} if max_chunks else {})}
        own = seeds.get(workload["name"], []) if isinstance(seeds, dict) else seeds
        for seed, mode in itertools.product(own, exp.get("modes", ["clean"])):
            specs.append(RunSpec(exp["name"], model, workload, policy, seed, mode,
                                 exp.get("output_root", "runs"), options))
    return specs


def filter_specs(specs: list[RunSpec], filters: list[str]) -> list[RunSpec]:
    """Keep specs matching the `key=value` filters (keys: model, workload, policy, mode, seed): every key
    must match, and a key given more than once matches any of its values (`policy=a`, `policy=b`)."""
    getters = {
        "model": lambda s: s.model_name,
        "workload": lambda s: s.workload_name,
        "policy": lambda s: s.policy_tag,
        "mode": lambda s: s.mode,
        "seed": lambda s: str(s.seed),
    }
    wanted: dict[str, set[str]] = {}
    for f in filters:
        key, value = f.split("=", 1)
        wanted.setdefault(key, set()).add(value)
    for key, values in wanted.items():
        specs = [s for s in specs if getters[key](s) in values]
    return specs
