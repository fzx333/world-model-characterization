"""Adapter registry. Adapters are imported lazily: each one pulls in its model's
dependencies, which only exist in that model's conda env."""

from __future__ import annotations

import importlib

from wmh.core.adapter import ModelAdapter

ADAPTERS = {
    "lingbot": "wmh.adapters.lingbot:LingBotAdapter",
    "matrixgame": "wmh.adapters.matrixgame:MatrixGameAdapter",
    "hyworld": "wmh.adapters.hyworld:HYWorldAdapter",
}


def make_adapter(model_cfg: dict) -> ModelAdapter:
    module, cls = ADAPTERS[model_cfg["adapter"]].split(":")
    return getattr(importlib.import_module(module), cls)(model_cfg)
