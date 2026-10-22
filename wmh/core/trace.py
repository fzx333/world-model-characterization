"""Per-chunk trace records, written as JSON lines.

One line per generated chunk, flushed immediately, so a crashed or preempted
run still leaves a usable partial trace. `analysis/load.py` turns these into
a pandas DataFrame.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class ChunkRecord:
    chunk_idx: int
    frames_total: int            # frames generated so far in the session, including this chunk
    ctx_chunks_attended: int     # cached chunks visible to this chunk after the policy
    ctx_tokens: int
    kv_bytes: int
    mem_alloc_bytes: int
    mem_reserved_bytes: int
    mem_peak_bytes: int          # peak during this chunk (peak stats reset before each chunk)
    t_chunk_ms: float
    t_attn_ms: float | None = None           # only in instrumented mode
    phase_ms: dict[str, float] = field(default_factory=dict)
    extra: dict = field(default_factory=dict)


class TraceWriter:
    def __init__(self, path: Path, run_id: str):
        self.path = Path(path)
        self.run_id = run_id
        self._f = None

    def __enter__(self) -> TraceWriter:
        self._f = open(self.path, "w")
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def write(self, rec: ChunkRecord) -> None:
        row = {"run_id": self.run_id, **asdict(rec)}
        self._f.write(json.dumps(row) + "\n")
        self._f.flush()

    def close(self) -> None:
        if self._f is not None:
            self._f.close()
            self._f = None


def read_trace(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]
