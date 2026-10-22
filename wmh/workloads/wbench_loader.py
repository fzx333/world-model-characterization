"""Load WBench cases (third_party/WBench) into the canonical Workload format."""

from __future__ import annotations

from wmh.workloads.schema import Workload


def list_cases(split: str | None = None) -> list[str]:
    """Case ids in WBench, optionally restricted to a split (e.g. navigation)."""
    # TODO
    raise NotImplementedError


def load_case(case_id: str) -> Workload:
    """One WBench case as a Workload (init image, prompt, actions mapped to canonical form)."""
    # TODO
    raise NotImplementedError
