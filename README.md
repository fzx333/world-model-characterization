# Characterizing KV-Cache Bottlenecks in Interactive World Models

CS 6501 (AI Systems) course project — Zhenxing Fan, Yujie Zhang.

A common profiling harness (`wmh`) that runs open-weight interactive world models
on WBench-derived workloads and records per-chunk system cost (KV-cache bytes,
peak memory, attention / denoise / cache-update / VAE time, FPS) alongside
long-horizon consistency metrics.

Models: LingBot-World-Fast (primary, configurable cache), Matrix-Game 2.0
(short sliding window), HY-World 1.5 (retrieval-based memory).

Design rationale, conventions and current status: [docs/design.md](docs/design.md).

## Layout

```
wmh/                 harness package (installed into every model env)
  core/              model-agnostic: adapter interface, runner loop, trace, timing, memory, attn hooks
  adapters/          the ONLY model-specific code (one file per model)
  policies/          cache retention policies: full, sink_window, (RQ3: attn_topk, view_overlap)
  workloads/         canonical workload schema, WBench loader, builders (repeat / loop / out-and-back)
  eval/              WBench metrics wrapper, revisit LPIPS (runs in the eval env)
configs/             models/ workloads/ policies/ experiments/  (YAML)
scripts/             run.py, evaluate.py, build_workloads.py, slurm/
analysis/            trace + eval -> figures, one script per RQ
envs/                one conda env file per model + eval env
third_party/         upstream model repos + WBench as pinned git submodules
patches/             minimal diffs against upstream (only if hooks are not enough)
tests/
data/  runs/         gitignored; symlink to scratch storage
figures/  report/
```

## Pipeline

```
build_workloads.py  ->  data/workloads/*.json            (any env)
run.py              ->  runs/<exp>/<model>/<workload>/<policy>/seed<k>/
                          config.yaml meta.json trace.jsonl video.mp4 poses.npy status.json DONE
evaluate.py         ->  .../eval.json                     (eval env)
make_figures.py     ->  figures/<name>/  *.png summary.csv manifest.json  (analysis env)
```

`scripts/make_figures.py` runs the `analysis/rq*.py` scripts listed in
`configs/figures.yaml` and rebuilds only the figure sets whose finished runs (or
analysis code) changed. After new results land:

```bash
conda activate wm-analysis            # envs/analysis.yml, CPU only
python scripts/make_figures.py        # --list to see what's stale, --force to rebuild all
sbatch --dependency=afterany:$JOB scripts/slurm/figures.sbatch   # or chain it after a GPU job
```

To add a plot: write `analysis/<script>.py` with `make(runs, out, **options) -> list[Path]`
(use `analysis/style.py` for the shared look) and add an entry to `configs/figures.yaml`.

Generation, evaluation and plotting are separate stages so that re-scoring or
re-plotting never requires regenerating video.

## Setup

```bash
# 1. upstream code (see third_party/README.md for URLs)
git submodule update --init          # not --recursive: WBench pins 7 scorer repos only the eval env needs

# 2. one env per model, each with the harness installed editable
conda env create -f envs/lingbot.yml
conda activate wm-lingbot
pip install -e .

# 3. large storage on scratch
ln -s /path/to/scratch/wm-data data
ln -s /path/to/scratch/wm-runs runs
```

Two sites are supported from the same checkout:

| site | GPU | env file / name | sbatch |
|---|---|---|---|
| UVA CS cluster | H100 NVL | `envs/lingbot.yml` / `wm-lingbot` | script defaults |
| UVA HPC | B200 | `envs/lingbot-b200.yml` / `wm-lingbot-b200` | `--gres=gpu:b200:1 --export=ALL,ENV=wm-lingbot-b200` (run `module load miniforge` first) |

B200 needs torch ≥ 2.7 / CUDA 12.8, hence the separate env. Keep timings from the two sites apart.

## Running

```bash
python scripts/run.py configs/experiments/rq1_scaling.yaml --dry-run       # list the grid
python scripts/run.py configs/experiments/rq1_scaling.yaml --filter model=lingbot
python scripts/run.py configs/experiments/rq2_sweep.yaml --index $SLURM_ARRAY_TASK_ID
python scripts/evaluate.py runs/rq2
```

Runs with a `DONE` marker are skipped, so a preempted job grid can simply be resubmitted.
A run that hits CUDA OOM is recorded (`status.json`: `oom`, `oom_chunk`) and still marked `DONE`.

## Measurement modes

- `clean`: per-chunk timing only — use for FPS / latency numbers.
- `instrumented`: attention hooks + per-phase CUDA events — use for attention share
  and (RQ3) attention mass. Adds syncs; don't report its FPS.
