from __future__ import annotations

from wmh.policies.attn_topk import AttnTopKPolicy
from wmh.policies.base import CachePolicy
from wmh.policies.ctx_sources import ContextSourcesPolicy
from wmh.policies.full import FullHistoryPolicy
from wmh.policies.native import NativePolicy
from wmh.policies.sink_window import SinkWindowPolicy
from wmh.policies.view_overlap import ViewOverlapPolicy

POLICIES: dict[str, type[CachePolicy]] = {
    p.name: p
    for p in (NativePolicy, FullHistoryPolicy, SinkWindowPolicy, AttnTopKPolicy, ViewOverlapPolicy,
              ContextSourcesPolicy)
}


def build_policy(cfg: dict) -> CachePolicy:
    params = {k: v for k, v in cfg.items() if k != "name"}
    return POLICIES[cfg["name"]](**params)
