# CLAUDE.md

CS 6501 (AI Systems) course project, two people (Zhenxing Fan, Yujie Zhang):
characterizing KV-cache bottlenecks in interactive world models
(LingBot-World-Fast, Matrix-Game 2.0, HY-World 1.5) on WBench workloads.

**Read `docs/design.md` first** — it has the research questions, architecture,
interfaces, design decisions with rationale, and the current done/TODO status.
Keep its Status section up to date when you finish or start a piece of work, one line per
item (what, headline result, link). Numbers, tables, job IDs and caveats go in
`docs/results/rq<N>.md`; cluster/env/data setup notes go in `docs/setup.md`.

## Conventions

- `wmh` must stay importable without torch or any model code: no top-level torch
  imports outside `wmh/adapters/`; adapters are loaded lazily via `wmh/adapters/__init__.py`.
- Model-specific code goes only in `wmh/adapters/<model>.py`. Never edit `third_party/`
  in place; put unavoidable changes in `patches/` and document them there.
- New experiments are YAML in `configs/experiments/`, not new scripts.
- New figures: `analysis/<script>.py` exposing `make(runs, out, **options) -> list[Path]`, styled
  with `analysis/style.py`, plus an entry in `configs/figures.yaml`; never plot ad hoc.
- `apply_policy` must physically evict K/V and preserve original positional indices.
- Report FPS/latency from `clean` runs only; `instrumented` runs are for attention breakdown.
- `data/` and `runs/` are gitignored (large; symlink to scratch).

## Commands

```bash
pip install -e ".[dev]"                     # in each env
pytest -q                                   # plumbing tests (no GPU needed)
python scripts/run.py configs/experiments/rq1_scaling.yaml --dry-run
python scripts/run.py <exp.yaml> --filter model=lingbot [--index N]
python scripts/evaluate.py runs/<exp>       # in the eval env
python scripts/make_figures.py              # in wm-analysis: rebuild stale figures
```

The login node has no GPU; model runs go through SLURM (`scripts/slurm/run_array.sbatch`).
