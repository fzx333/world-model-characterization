# Harness Design Notes

Living document: why the harness is organized this way, which conventions to
follow, and what's done vs. still to do. Update the **Status** section as work lands.

## Project in one paragraph

We measure how the KV-cache design of interactive world models trades GPU cost
(KV bytes, peak memory, attention/step latency, FPS) against long-horizon
consistency (WBench metrics + revisit LPIPS) as sessions get longer.
Models: **LingBot-World-Fast** (block-causal, configurable cache — primary testbed
for budget sweeps), **Matrix-Game 2.0** (6-latent-frame sliding window — small-window
baseline), **HY-World 1.5** (retrieval-based memory — run as-is). Hardware: 1–2× H100 94 GB.

| RQ | Question | Experiment config |
|----|----------|-------------------|
| RQ1 | How do KV bytes, peak memory, attention time, chunk latency and FPS grow with interaction length? When does attention dominate step time? | `configs/experiments/rq1_scaling.yaml` |
| RQ2 | How does cache budget trade memory/FPS against revisit consistency? Does a small retained history recover most of full history? | `configs/experiments/rq2_sweep.yaml` |
| RQ3 | Where does attention mass go (by chunk age, by view overlap)? Do attention- or view-based retention beat a sliding window at equal budget? | `configs/experiments/rq3_attention.yaml` |

## Design principles

1. **One env per model; the harness installs into all of them.** The model repos pin
   different torch/flash-attn versions, so `wmh` depends only on numpy + pyyaml and never
   imports torch or model code at module load time. Adapters are imported lazily.
2. **Generate → evaluate → analyze are separate stages.** Generation (model env) writes
   video + trace; evaluation (eval env) writes `eval.json`; analysis reads both.
   Re-scoring or re-plotting never requires regenerating video.
3. **Upstream code is never edited in place.** Model repos are pinned git submodules under
   `third_party/`. Instrumentation wraps them from `wmh/adapters/`; unavoidable changes go
   in `patches/` as `.patch` files with a stated reason.
4. **Every run is a self-describing folder** keyed by
   experiment × model × workload × policy × mode × seed, containing the resolved config
   and environment metadata, so any plot traces back to exactly what produced it.
5. **Only adapters are model-specific.** The runner, policies, trace, and analysis are
   identical for all models. Adding a model = writing one adapter + one model config.

## Pipeline

```
scripts/build_workloads.py  configs/workloads/*.yaml -> data/workloads/<name>.json
scripts/run.py              experiment grid -> runs/<exp>/<model>/<workload>/<policy_tag>/<mode>-seed<k>/
                              config.yaml  meta.json  trace.jsonl  video.mp4  keyframes/  DONE
scripts/evaluate.py         -> eval.json in each finished clean run
analysis/rq*.py             -> figures/
```

## Key interfaces

**`ModelAdapter`** (`wmh/core/adapter.py`) — the only thing the runner calls:
`load()`, `reset(workload, seed)`, `step(actions, timer) -> StepOutput`,
`cached_chunks() -> list[ChunkMeta]`, `apply_policy(keep)`, `kv_cache_bytes()`,
`attention_modules()`, `phases()`.

**`CachePolicy`** (`wmh/policies/base.py`) — `select(cached, step) -> idx to keep`.
Policies: `native`, `full`, `sink_window` (done); `attn_topk`, `view_overlap` (RQ3, stubs).

**Runner loop** (`wmh/core/runner.py`), per chunk:
read cache → `policy.select` → reset peak memory → [timed: `apply_policy` + `step`]
→ sync → write one `ChunkRecord` → append video → save keyframes if revisit chunk.

**`Workload`** (`wmh/workloads/schema.py`) — canonical per-chunk actions
(`{"move", "yaw", "pitch"}`, to be finalized against WBench), optional poses,
and `revisit_pairs` for LPIPS. Adapters translate canonical actions to their model's format.

**Trace row** (`wmh/core/trace.py`) — `chunk_idx, frames_total, ctx_chunks_attended,
ctx_tokens, kv_bytes, mem_alloc/reserved/peak_bytes, t_chunk_ms, t_attn_ms, phase_ms{...}, extra{...}`.

## Decisions and why

| Decision | Reason |
|----------|--------|
| `native` policy separate from `full` | RQ1 measures each model's *own* design (`native`); `full` forces unbounded history. With `native`, the runner never calls `apply_policy`. |
| HY-World supports only `native` | Its retrieval memory is the design under study; we don't override it. Set via `supported_policies` in the model config; the grid expansion skips unsupported combinations. |
| Two modes: `clean` and `instrumented` | Per-call CUDA events and attention wrapping add syncs and may break `torch.compile`/CUDA graphs. Report FPS/latency from `clean`; attention share and attention mass from `instrumented`. |
| Only `clean` runs are scored by `evaluate.py` | Instrumented runs exist for timing breakdown; scoring both is duplicate work. |
| Trace is JSON lines, flushed per chunk | Partial traces survive crashes/preemption; no pyarrow dependency in model envs. |
| Warmup chunks are recorded, dropped in analysis | Keeps the raw trace complete; `load_traces(warmup_chunks=N)` filters. |
| Plain YAML + dataclasses, not Hydra | Minimal dependencies in every env; experiment grids are simple cartesian products. |
| `DONE` marker; `run.py` skips finished runs | Resubmitting a preempted SLURM array is safe and idempotent. |

## Measurement pitfalls to respect

- **Masking ≠ eviction.** `apply_policy` must physically free/shrink K/V tensors, otherwise
  the RQ2 memory axis is wrong.
- **Keep original positions.** When evicting, kept chunks must retain their original
  positional (RoPE) indices, or quality drops for reasons unrelated to memory.
- **Time the cache-update phase separately.** Block-causal models often re-run the finished
  chunk to write clean K/V into the cache; that cost also grows with history.
- **Sync once per chunk**, not per attention call, in `clean` mode.
- **Parity first.** Before measuring anything, harness output (same seed, `full`/`native`)
  must match the upstream inference script — `tests/test_parity.py`.

## Status

Done (plumbing, tested):
- Config loading, experiment grid expansion with sweeps, `--filter` / `--index` / `--dry-run`
- Run directories, metadata capture, `DONE` handling
- Trace writer/reader; `analysis/load.py` (traces + evals → DataFrames)
- Policies `native`, `full`, `sink_window`
- `Workload` schema + save/load; `repeat()` builder
- SLURM array template; env file templates

TODO (stubs raise `NotImplementedError`):
- Adapters: `lingbot`, `matrixgame`, `hyworld`
- `core/timing.py` (CUDA events), `core/memory.py` (snapshot/reset), `core/attn_hooks.py`, `core/media.py`
- `workloads/wbench_loader.py`; builders `loop`, `out_and_back`
- `eval/wbench_metrics.py`, `eval/revisit.py`
- `analysis/rq1_scaling.py`, `rq2_pareto.py`, `rq3_attention.py`
- Policies `attn_topk`, `view_overlap`; parity test

Placeholders to fill:
- Upstream repo URLs + pinned commits — `third_party/README.md`
- Checkpoint paths, output fps — `configs/models/*.yaml`
- WBench case IDs — `configs/workloads/*.yaml`
- SLURM partition — `scripts/slurm/run_array.sbatch`
- Upstream Python/requirements paths — `envs/*.yml`
- `data/` and `runs/` symlinks to scratch (gitignored)

## Next steps

1. Add the LingBot submodule; run its upstream demo in the `wm-lingbot` env without the harness.
2. Implement `timing.py` and `memory.py`, then `adapters/lingbot.py`; pass the parity test.
3. Implement `wbench_loader.py`; build `rq1_case_a_x300`; produce the first RQ1 curve.
4. Real eviction in `apply_policy` + `sink_window` runs; implement `evaluate.py` scorers.
5. Matrix-Game and HY-World adapters.
