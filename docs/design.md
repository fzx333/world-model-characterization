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
                              config.yaml  meta.json  trace.jsonl  video.mp4  keyframes/  status.json  DONE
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
Revisit workloads also carry `poses`: each chunk's nominal end pose (row-major 4x4, 1 unit =
one chunk of forward motion). A revisit pair is two chunks with the same end pose, compared on
their last frames, the only frames saved to `keyframes/chunk<idx>.png`.

**Trace row** (`wmh/core/trace.py`) — `chunk_idx, frames_total, ctx_chunks_attended,
ctx_tokens, kv_bytes, mem_alloc/reserved/peak_bytes, t_chunk_ms, t_attn_ms, phase_ms{...}, extra{...}`.
Instrumented rows also carry `extra.attn_phase_ms{phase: ms}` (attention time per phase).

**`AttentionHooks`** (`wmh/core/attn_hooks.py`, instrumented mode only) — wraps each module from
`attention_modules()`. If the module has `_wmh_attention` (the bare attention-kernel call; LingBot
sets this), only that call is timed, so `t_attn_ms` excludes QKV/O projections, RoPE and KV writes;
otherwise the whole `forward` is timed. CUDA events go through the chunk's `ChunkTimer` (read only
after its one sync) and each call is tagged with `timer.current_phase`.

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
| LingBot: pin v1 `lingbot-world` (Fast, 14B), not v2 | It is the model the proposal names; v2's code is nearly identical. v2 (sink 6 + window 18 native cache, or the 1.3B model with ~5x smaller KV) can be added later as another model config. |
| LingBot adapter owns the self-attention KV cache | Upstream preallocates K/V for the whole session, which makes `kv_bytes` flat and evicting chunks impossible. The adapter swaps in a contiguous per-layer buffer of retained chunks (grown exactly one chunk at a time, timed as `kv_alloc`; compacted on eviction). Keys are cached post-RoPE, so kept chunks keep their positions. Without eviction it attends to exactly upstream's tokens, so parity is bit-exact. |
| LingBot: conditioning built in `reset()`, decode streamed in `step()` | Mirrors upstream, which encodes `y` (image + zero frames) and draws all noise before the loop. Encoding runs 4 frames at a time, so long sessions never hold F pixel frames. Each chunk is decoded right away using the causal VAE's feature cache. T5 runs once and goes back to the CPU. |
| Revisit pairs come from poses, not from how the path was built | `loop` and `out_and_back` integrate the actions into per-chunk end poses and pair every two chunks ≥ 2 apart whose poses match (5% of a chunk's travel, 2°). Combined move+turn chunks are only approximately undone by their inverse, and closed paths revisit in ways the construction doesn't predict (laps, later legs retracing earlier ones); matching poses catches both. |
| Pairs compare each chunk's last frame | The last frame is at the chunk's end pose whatever the model's frames per chunk, so pairs are model-independent. It also keeps keyframes to one PNG per chunk (all frames would be ~1.4 GB per 241-chunk run). |
| Revisit workloads start with one still chunk | Actions are per chunk but translation is per frame, and LingBot's first chunk is shorter (9 frames vs 12), so a moving chunk 0 would travel 2/3 as far as the chunk that retraces it. |
| Canonical actions → camera path via LingBot's act2cam convention (`wmh/workloads/camera.py`) | One trajectory integrator shared by adapters and builders (`loop` needs poses for revisit pairs). A workload can instead carry `meta.camera_dir` (upstream `poses.npy` + `intrinsics.npy`), used for parity. |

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
- **LingBot KV is huge.** At 480p, 14B: 1560 tokens/latent frame × 40 layers × 2 × 5120 × 2 B
  ≈ 1.28 GB per latent frame, 3.8 GB per 12-frame chunk. With ~37 GB of bf16 weights, full
  history fits ~12–13 chunks (~10 s) on a 94 GB H100. RQ1 `native`/`full` on `x300` will OOM
  there (~35 chunks on a 183 GB B200, estimated), so the runner records the OOM chunk as a
  result instead of crashing: the trace keeps the chunks that fit, `status.json` gets
  `{status: oom, oom_chunk, kv_bytes_before, mem_peak_bytes, ...}`, and the run is still DONE
  (resubmitting won't retry it). Non-OOM errors still raise and leave no DONE.
  RoPE also caps sessions at 1024 latent frames (341 chunks).
- **`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`** (set in the sbatch scripts): growing KV
  one chunk at a time otherwise fragments the caching allocator and inflates `reserved`.

## Status

Done (plumbing, tested):
- Config loading, experiment grid expansion with sweeps, `--filter` / `--index` / `--dry-run`
- Run directories, metadata capture, `DONE` handling, `status.json`
- Runner OOM handling (`memory.is_oom`; `tests/test_runner.py` with a fake adapter);
  `analysis/load.py` adds `status` / `oom_chunk` columns. Verified on a real B200 OOM (smoke run)
- Trace writer/reader; `analysis/load.py` (traces + evals → DataFrames)
- Policies `native`, `full`, `sink_window`
- `Workload` schema + save/load; `repeat()` builder
- SLURM array template (partition/GRES for serval H100s) + `gpu_cmd.sbatch` for one-off GPU commands
- `core/timing.py` (CUDA events, wall-clock fallback), `core/memory.py`, `core/media.py`
- `workloads/camera.py`: canonical actions → c2w trajectory
- LingBot: submodule pinned, checkpoints in `data/checkpoints/`, `wm-lingbot` env built
  (`envs/lingbot.yml`), `adapters/lingbot.py` written incl. eviction; `tests/test_parity.py`
  (full cache vs upstream, and sink_window vs upstream's rolling cache)

In progress:
- H100 (CS cluster): upstream demo + parity test queued as of 2026-10-21, not yet run there.

Done on B200 (UVA HPC, 2026-10-24):
- Site setup: `envs/lingbot-b200.yml` (torch 2.7.1+cu128; 2.5.1+cu124 has no sm_100 kernels),
  flash-attn 2.8.3 built from source by `scripts/slurm/build_flash_attn.sbatch` (release wheels
  need GLIBC_2.32, nodes have 2.28; flash-attn is required because `model_fast.py` cross-attn
  calls `flash_attention` directly). `data/` and `runs/` → `/scratch/fjy3ws/` (purged after
  90 days unused). Submit with `--gres=gpu:b200:1 --export=ALL,ENV=wm-lingbot-b200`.
- Upstream demo (ex03, 81 frames, seed 42, 1 GPU): 33 s generation,
  `runs/upstream/lingbot/demo_ex03_81f_seed42_b200.mp4` (81×464×832, 16 fps).
- `tests/test_parity.py` passes bit-exact (latent and pixel max|diff| = 0) for full cache
  and sink1_window2. Full cache: 7 chunks, 1.67 → 3.31 s/chunk, KV 3.5 → 24.2 GiB
  (+3.46 GiB/chunk); window: flat at 2.31 s/chunk, 13.8 GiB after chunk 3.
- Smoke run, `configs/experiments/smoke.yaml` (`run.py`, canonical actions, 100 chunks, clean):
  `full` OOMs at chunk 38 (KV 131.2 GiB before it; non-KV peak a constant ~43.9 GiB), recorded
  in `status.json` as designed; `sink_window` (sink 1, window 8) then runs all 100 chunks in the
  same process, flat at 3.53 s/chunk (3.4 fps), KV 34.5 GiB, peak 78.4 GiB. `full` time grows
  ~0.2 s/chunk to chunk 30, then jumps (10.5 s at 35, 13.0 s at 37) as reserved memory nears
  capacity: treat the last few chunks before an OOM as allocator effects, not attention cost.
- RQ1, LingBot, clean (`rq1_case_a_x300` = WBench case 72 repeated to 300 chunks): `native`
  and `full` both OOM at chunk 38 (LingBot's native cache is unbounded, so they are the same
  run). Instrumented `native` (2026-10-25, job 21929666): also OOMs at chunk 38; per-chunk time
  matches the clean run to ~1%. Attention kernel time grows linearly, ~200 ms per cached chunk
  (4:1 denoise:cache_update), and is >50% of chunk time from chunk 7, peaking at 79% at chunk 29. The share
  drops after chunk 32 because `kv_alloc` jumps (0.7 → 3.4 s) as memory nears capacity, not
  because attention slows. Instrumented `full` (index 3) not run: same run as `native` for LingBot.
- Don't mix H100 and B200 timings in one figure; `meta.json` records the GPU.

Figures (2026-10-24):
- `scripts/make_figures.py` + `configs/figures.yaml`: each entry runs an `analysis/<script>.py`
  `make(runs, out)` on the finished runs of one experiment and writes `figures/<name>/` with a
  `manifest.json` (input fingerprint, runs, git commit). Rebuilds only when finished runs or
  analysis code change; stubs report "not implemented". `envs/analysis.yml` (CPU, `wm-analysis`),
  `scripts/slurm/figures.sbatch` to chain after GPU jobs. `rq1_scaling` implemented;
  `rq2_pareto`, `rq3_attention` are stubs with the same interface.
- First RQ1 figure: `figures/rq1/` (LingBot, B200). `native` and `full` overlap, so timing
  repeats to within a few percent across two identical runs.
- RQ1 attention figure (2026-10-25): `figures/rq1/<model>_<gpu>_attention.png` from instrumented
  runs, one row per policy: stacked chunk time (attention kernel / `kv_alloc` / everything else)
  and attention share. `summary.csv` gains `attn_ms_per_chunk`, `attn_share_first/peak/peak_chunk`,
  `attn_over_half_from_chunk`, `attn_cache_update_frac` (blank for clean runs). `load_traces`
  flattens `extra.attn_phase_ms` into `t_attn_<phase>_ms`.

WBench (2026-10-24):
- Submodule `third_party/WBench` @ 01cd5fc; case data from HF `meituan-longcat/WBench` @ bb6dee5
  in `data/wbench/` (289 cases, 149 navigation-only: 78 first-person, 71 third-person).
- `wbench_loader.py`: navigation prefix of a case -> Workload. Key table mirrors WBench's
  `navigation.py` (tested against it). Canonical `move` is now WBench's `[forward, right]`
  vector (named moves still accepted); yaw/pitch 0.6/0.3 deg per frame and translation
  `move_step` 0.3 per frame (model config) follow WBench's LingBot adapter; one 4 s turn =
  5 chunks (3.75 s). Third-person cases get a first-person camera path for now (WBench's
  LingBot adapter orbits the subject instead) — matters for RQ2 quality, not RQ1 cost.
- `move_step` changed 0.05 -> 0.3 for LingBot, so canonical workloads (e.g. the smoke run)
  now move 6x faster than when the smoke results above were recorded.

Attention timing (2026-10-25; B200 parity still bit-exact after the `_wmh_attention` change):
- `core/attn_hooks.py` timing: `t_attn_ms` + `extra.attn_phase_ms` per chunk in instrumented runs.
  LingBot's self-attn forward calls the kernel through `self._wmh_attention` so only the kernel
  is timed. `ChunkTimer.event()` / `elapsed_ms()` are public and it tracks `current_phase`.
  `tests/test_attn_hooks.py` + instrumented-run tests in `tests/test_runner.py`.
- `capture_attn_mass: true` raises `NotImplementedError` at hook construction (fails fast), so
  `rq3_attention.yaml` can't run until mass capture is done.

RQ2 workloads and revisit scoring (2026-10-25):
- Builders `loop` and `out_and_back` (`wmh/workloads/builders.py`), revisit pairs from poses.
  `configs/workloads/rq2_revisit.yaml`: 5 first-person cases that turn while moving
  (83, 103, 141, 151, 168), out-and-back legs of 20 then 100 chunks = 241 chunks, gaps 2..240,
  ~200-375 pairs each. `rq2_loops.yaml`: 20 closed-path first-person cases (4 each: turn,
  forward/back, strafe, pitch; plus squares 72, 179), cycled to 61 chunks (3 laps), gaps 2..60.
  A workload config with `base_cases: [..]` and `{case}` in its name expands to one workload per
  case (`config.expand_workload_config`); experiments name the expanded workloads.
- `rq2_sweep.yaml` lists the 25 workloads: 175 LingBot runs (7 policies x 25). Estimated ~18
  B200 GPU-hours (the 241-chunk scenes dominate; `window: 32` holds ~33 chunks ≈ 114 GiB KV,
  just under where `full` OOMs). For LingBot, `native` = `full`; both OOM at chunk 38.
- `eval/revisit.py`: LPIPS (AlexNet) per pair on the saved last frames, skipping pairs past an
  OOM. `evaluate.py --scorers revisit|wbench` keeps scores already in `eval.json`, so WBench
  metrics can be added later without recomputing LPIPS. `wm-eval` env not built yet.
- End-to-end check (job 21933280, B200): `rq2_loop_5`, window 8 ran all 61 chunks at 3.53 s/chunk,
  KV 34.5 GiB, peak 78.3 GiB (same as the smoke run), 61 keyframes. Each chunk's last latent
  is conditioned on exactly its end pose (frame 12c+8), so pairs compare the intended frames.
  But LingBot doesn't follow turns exactly: chunks 9 and 11 (same commanded pose, gap 2, inside the
  window) differ by a few degrees of yaw. Revisit LPIPS therefore has a camera-following error
  floor that doesn't depend on the cache; compare policies against `full` (gaps < 38), not 0.
- LingBot sweep done (array job 21936572, 2026-10-25 01:33-05:05): all 175 runs DONE, 21.8 B200
  GPU-hours, longest task 34 min, 23 GB in `runs/rq2_sweep`. Every `sink_window` run completes;
  `full`/`native` OOM at chunk 38 (out-and-back) / 39 (loops). Keyframes exist exactly for the
  workload's revisit chunks (squares 72/179 have few). Medians, chunks >= 2:

  | policy | s/chunk | KV GiB | peak GiB |
  |--------|---------|--------|----------|
  | window 2 | 2.3 | 13.8 | 58 |
  | window 4 | 2.7 | 20.7 | 65 |
  | window 8 | 3.5 | 34.5 | 78 |
  | window 16 | 4.7-5.0 | 62.1 | 106 |
  | window 32 | 6.7-8.0 | 117.4 | 161 |
  | full / native (until OOM) | 5.9-6.3 | 131-135 | 176 |

  Window 32 is slower per chunk than `full` was, since it sits at ~33 chunks of history for the
  whole session. No `eval.json` yet.
- Third-person cases are excluded from RQ2 until orbit camera paths exist.

TODO (stubs raise `NotImplementedError`):
- Adapters: `matrixgame`, `hyworld`
- `AttentionHooks.attention_mass_by_chunk` (RQ3): explicit softmax on sampled heads/queries,
  plus a way for the adapter to expose cached-chunk -> token-range layout
- Third-person (orbit) camera paths for WBench cases
- `eval/wbench_metrics.py` (WBench needs SAM2 / MegaSAM / Depth-Anything weights and a VLM API
  key for some metrics; decide which consistency metrics we need before wiring them)
- `analysis/rq2_pareto.py`, `rq3_attention.py` (`rq1_scaling.py` done)
- Policies `attn_topk`, `view_overlap`

Placeholders to fill:
- Upstream repo URLs + pinned commits — `third_party/README.md` (LingBot, WBench done)
- Checkpoint paths, output fps — `configs/models/*.yaml` (LingBot done)
- WBench case IDs — `configs/workloads/*.yaml` (`rq1_case_a_x300`: case 72; RQ2 done)
- Upstream Python/requirements paths — `envs/*.yml` (LingBot done)

## Next steps

1. ~~Upstream demo + `tests/test_parity.py`~~ — passing on B200; H100 still pending.
2. ~~Runner OOM handling; canonical-action smoke run through `scripts/run.py`~~ (B200).
3. ~~`wbench_loader.py`; build `rq1_case_a_x300`; first RQ1 runs~~ (B200, clean); ~~RQ1 figure~~ (`figures/rq1/`).
4. RQ2: ~~`loop` / `out_and_back` builders and revisit workloads~~; ~~revisit LPIPS~~;
   ~~LingBot sweep~~ (done); build `wm-eval` env, then `evaluate.py runs/rq2_sweep --scorers revisit`; `analysis/rq2_pareto.py` (LPIPS vs revisit gap per window,
   and memory/FPS vs mean LPIPS); WBench scorers.
5. Matrix-Game and HY-World adapters.
