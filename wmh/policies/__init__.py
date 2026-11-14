from __future__ import annotations

from wmh.policies.attn_topk import AttnTopKPolicy
from wmh.policies.base import CachePolicy
from wmh.policies.coverage import CoveragePolicy
from wmh.policies.ctx_sources import ContextSourcesPolicy
from wmh.policies.full import FullHistoryPolicy
from wmh.policies.native import NativePolicy
from wmh.policies.sink_window import SinkWindowPolicy
from wmh.policies.view_overlap import ViewOverlapPolicy

POLICIES: dict[str, type[CachePolicy]] = {
    p.name: p
    for p in (NativePolicy, FullHistoryPolicy, SinkWindowPolicy, AttnTopKPolicy, ViewOverlapPolicy,
              CoveragePolicy, ContextSourcesPolicy)
}


def build_policy(cfg: dict) -> CachePolicy:
    params = {k: v for k, v in cfg.items() if k not in ("name", "readmit")}
    policy = POLICIES[cfg["name"]](**params)
    if cfg.get("readmit", False):
        if not policy.external:
            raise ValueError(f"readmit needs an external policy, not {cfg['name']!r}")
        policy.readmit = True
    return policy
