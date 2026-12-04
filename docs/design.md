# Harness Design Notes

Living document: why the harness is organized this way, which conventions to
follow, and what's done vs. still to do. Update the **Status** section as work lands,
one line per item; results and run details go in `docs/results/`, setup notes in `docs/setup.md`.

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
`attention_modules()`, `phases()`; for re-admission (RQ3 stage 2, Matrix-Game only) `enable_offload()`,
`offloaded_chunks()`, `host_kv_bytes()`.

**`CachePolicy`** (`wmh/policies/base.py`) — `select(cached, step) -> idx to keep`. Any external policy
can take `readmit: true` (in the config, kept in the tag): evicted chunks go to host memory, `select` sees cached + offloaded
chunks, and `apply_policy` restores the offloaded ones it keeps, at their original positions and in session order.
Policies: `native`, `full`, `sink_window`, `ctx_sources` (HY-World context ablation), `view_overlap`, `coverage` (RQ3 phase B) (done); `attn_topk` (stub, dropped).

A policy entry may also carry `workloads`, `seeds` (a list, or a workload -> seeds map: one seed per scene) and `max_chunks` (stop after n
chunks of the session, same noise and path); none is a policy parameter.

**Runner loop** (`wmh/core/runner.py`), per chunk:
read cache (+ offloaded, with `readmit`) → `policy.select` → reset peak memory → [timed: `apply_policy`
(as phase `kv_swap` with `readmit`, also in clean runs) + `step`]
→ sync → write one `ChunkRecord` → append video → save keyframes if revisit chunk.

**`Workload`** (`wmh/workloads/schema.py`) — canonical per-chunk actions
(`{"move", "yaw", "pitch"}`, to be finalized against WBench), optional poses,
and `revisit_pairs` for LPIPS. Adapters translate canonical actions to their model's format.
Revisit workloads also carry `poses`: each chunk's nominal end pose (row-major 4x4, 1 unit =
one chunk of forward motion). A revisit pair is two chunks with the same end pose, compared on
their last frames, the only frames saved to `keyframes/chunk<idx>.png`.

**Trace row** (`wmh/core/trace.py`) — `chunk_idx, frames_total, ctx_chunks_attended,
ctx_tokens, kv_bytes, mem_alloc/reserved/peak_bytes, t_chunk_ms, t_attn_ms, phase_ms{...}, extra{...}`.
Instrumented rows also carry `extra.attn_phase_ms{phase: ms}` (attention time per phase); rows of evicting
policies and of adapters that choose their context in `step()` carry `extra.ctx_chunks` (the chunk indices attended to);
`readmit` rows carry `phase_ms.kv_swap`, `extra.readmitted` (chunks restored before this one), `extra.host_kv_bytes`
and `extra.host_rss_bytes`.

**`StepOutput.ctx`** — optional list of `ChunkMeta`: the chunks this step attended to, for adapters that
choose their context inside `step()` (HY-World's retrieval). If set, the runner records it as the chunk's
context instead of what `cached_chunks()` reported before the step.

**`AttentionHooks`** (`wmh/core/attn_hooks.py`, instrumented mode only) — wraps each module from
`attention_modules()`. If the module has `_wmh_attention` (the bare attention-kernel call; LingBot,
Matrix-Game and HY-World set this; HY-World's vision attention reaches it through a patched copy of upstream's
`sequence_parallel_attention_vision`, active only inside `step()`; for Matrix-Game it is self-attention only, not the action module's), only that call is timed, so `t_attn_ms` excludes QKV/O projections, RoPE and KV writes;
otherwise the whole `forward` is timed. CUDA events go through the chunk's `ChunkTimer` (read only
after its one sync) and each call is tagged with `timer.current_phase`. With `options.capture_attn_mass`
(RQ3) each kernel call's softmax is recomputed on sampled heads/queries (`core/attn_mass.py`) and
summed over the key spans from **`ModelAdapter.attention_key_layout()`**: `(label, start, end)` over the
key axis of the call in flight, label = session chunk idx (the chunk being generated included) or
negative for non-chunk keys (HY-World text = -1). Trace: `extra.attn_mass{phase: {chunk: mass}}`,
`extra.attn_mass_layer`.

## Decisions and why

| Decision | Reason |
|----------|--------|
| `native` policy separate from `full` | RQ1 measures each model's *own* design (`native`); `full` forces unbounded history. With `native`, the runner never calls `apply_policy`. |
| HY-World: `native` plus `ctx_sources` only | Its retrieval memory is the design under study, so no budget policies. `ctx_sources` ablates it from inside: it keeps a subset of the context upstream would select (chunk 0, the 3 recent chunks, the retrieved chunk), tagged by role in `step()`, so every variant's context is a subset of native's and native's retrieval choice is unchanged. Adapters that pick context in `step()` set `context_in_step` and get the policy via `set_context_policy`, not `apply_policy`. Positions stay upstream's "temporal reframing" (0..n-1 over the kept frames), which is what upstream itself does with a short context. |
| Two modes: `clean` and `instrumented` | Per-call CUDA events and attention wrapping add syncs and may break `torch.compile`/CUDA graphs. Report FPS/latency from `clean`; attention share and attention mass from `instrumented`. |
| Only `clean` runs are scored by `evaluate.py` | Instrumented runs exist for timing breakdown; scoring both is duplicate work. |
| Trace is JSON lines, flushed per chunk | Partial traces survive crashes/preemption; no pyarrow dependency in model envs. |
| Warmup chunks are recorded, dropped in analysis | Keeps the raw trace complete; `load_traces(warmup_chunks=N)` filters. |
| Plain YAML + dataclasses, not Hydra | Minimal dependencies in every env; experiment grids are simple cartesian products. |
| `DONE` marker; `run.py` skips finished runs | Resubmitting a preempted SLURM array is safe and idempotent. |
| LingBot: pin v1 `lingbot-world` (Fast, 14B), not v2 | It is the model the proposal names; v2's code is nearly identical. v2 (sink 6 + window 18 native cache, or the 1.3B model with ~5x smaller KV) can be added later as another model config. |
| LingBot adapter owns the self-attention KV cache | Upstream preallocates K/V for the whole session, which makes `kv_bytes` flat and evicting chunks impossible. The adapter swaps in a contiguous per-layer buffer of retained chunks (grown exactly one chunk at a time, timed as `kv_alloc`; compacted on eviction). Keys are cached post-RoPE, so kept chunks keep their positions. Without eviction it attends to exactly upstream's tokens, so parity is bit-exact. |
| LingBot `host_kv`: first G chunks on the GPU, the rest in host memory, one staging buffer | Opt-in, for a `full` reference longer than GPU memory (RQ3 stage 22). Each layer's whole context is assembled in session order in a staging buffer shared by all layers, then passed to the same kernel call, so nothing changes but where the bytes wait; splitting the attention over two calls would not be exact. No prefetch (0.33 s per host chunk per chunk). Policies whose budget is below G never leave the all-GPU path; evicting streamed chunks is refused. |
| LingBot: conditioning built in `reset()`, decode streamed in `step()` | Mirrors upstream, which encodes `y` (image + zero frames) and draws all noise before the loop. Encoding runs 4 frames at a time, so long sessions never hold F pixel frames. Each chunk is decoded right away using the causal VAE's feature cache. T5 runs once and goes back to the CPU. |
| Matrix-Game: the adapter owns all three per-frame caches | Besides self-attention, each action block (0-14) caches mouse K/V ([880, frames, 16, 64], ~1/3 of self-attn bytes) and keyboard K/V. All three are frame-indexed with the same 6-frame window, so a budget that only evicted self-attention would misstate memory and leave the model seeing a different history per pathway. They are one chunk-granular cache, grown and compacted in lockstep (619 MiB/chunk). The action module runs upstream code on dicts pointing into our buffers (no copied code); self-attention uses our forward, like LingBot. |
| Re-admission: copy on first eviction into a registered host pool | A committed chunk's K/V never changes, so it is copied to host once, the first time it is evicted, and later evictions just drop it. Host slots are plain pageable memory page-locked with `cudaHostRegister`, one per session chunk (61 x 619 MiB = 37 GiB), registered once per process before the first chunk: torch's pinned allocator rounds each block up to a power of two (619 MiB -> 1 GiB). Restored chunks go back into their session-order slot, so the GPU layout depends only on the kept set, and the GPU cache never holds more than `keep`. Copies are synchronous on the compute stream (no prefetch), so `kv_swap` is the unhidden cost. |
| Matrix-Game `native` = adapter-side eviction | Upstream's native cache is a rolling window (previous chunk + current), not unbounded. With `native` the runner never calls `apply_policy`, so after each chunk the adapter itself evicts down to `local_attn_size // 3 - 1` previous chunks, unless an external policy has called `apply_policy` this session. Same path as external eviction, so parity covers both. |
| Matrix-Game actions: WBench's sign-based keyboard/mouse mapping | WBench's reference controller mapping (`src/models/action/actions.py`): keyboard [W,S,A,D] from the sign of `move`, mouse [pitch, yaw] = ±0.1 (= upstream `CAM_VALUE`) from the sign of pitch/yaw; magnitudes ignored. `meta.action_file` (per-frame npz) overrides it; used for parity with upstream's random benchmark actions. Cached-chunk poses are the nominal canonical trajectory. |
| HY-World: upstream builds the conditioning, the adapter runs the loop | `reset()` runs upstream's pipeline `__call__` with `ar_rollout` mocked to capture its arguments (text/image/byT5/SigLIP embeddings, noise, camera tensors), so conditioning is upstream's own code. `step()` then repeats one `ar_rollout` iteration per chunk: retrieval, context rebuild, denoise, plus a streamed VAE decode (per latent frame with the causal feature cache, bit-identical to upstream's decode at the end). |
| HY-World `kv_bytes` = vision K/V only | Text K/V (360 MiB) is computed once per session and never changes. The vision cache is rebuilt from scratch each chunk over the retrieved frames; the old one stays referenced during the rebuild, as upstream, so peak memory includes both. |
| HY-World retrieval points are seeded | Upstream draws the 50k FOV Monte-Carlo points from the unseeded global CPU RNG, so retrieval (and output) varies run to run. The adapter (and the parity test, for upstream) draws them from the session seed. |
| HY-World actions: WBench's HY-WorldPlay mapping | Sign-based, per latent frame: ±0.08 forward/right, ±3° yaw/pitch, integrated by upstream's `generate_camera_trajectory_local` into poses, then upstream `pose_to_input`. `meta.pose` (upstream pose string or JSON) overrides it; used for parity. |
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
- **Pre-OOM chunks are allocator effects.** Chunk time jumps in the last few chunks before an OOM
  as reserved memory nears capacity (`kv_alloc` too); don't read that as attention cost.
- **After a near-OOM, a LingBot process no longer reproduces.** Sessions that follow an OOM (or a peak within ~2 GiB of capacity) in the same process differ from chunk 0, even though memory was freed
  (RQ3 stage 23). On A100 the VAE does exactly this: after an OOM a process whose cuDNN plans were already cached keeps a fallback plan (other kernels, ≤ 1 grey level on 0.9% of pixels); a cold process doesn't, so warming plans at load is no guard (B200 not yet tested; `tests/test_lingbot_cudnn.py`). One run per process is safe; for sharded sweeps use `run.py --fail-on-oom` and check that sessions reproduce known keyframes. An OOM run is DONE and its job exits 0
  without that flag, so `afterok` doesn't catch it.
- **`host_kv` runs are references, not timings.** Their chunk time includes PCIe copies and (first session of a process) page-locking; `kv_bytes` is the GPU part only (`extra.host_kv_bytes` is the rest).
- **Don't mix H100 and B200 timings** in one figure; `meta.json` records the GPU.
- **Commanded camera ≠ generated camera.** LingBot doesn't follow camera commands exactly, so
  nominal-pose revisit pairs often show different views. Compare policies against `full`, not 0,
  and use camera-aligned pairs where possible (`docs/results/rq2.md`).
- **Low revisit LPIPS ≠ memory.** A video that changes slowly scores low on every pair. Read revisit
  LPIPS against the same-gap control (`revisit_minus_control`) and frame change. The control must be
  phase-matched (drawn within a few chunks of the revisit, not at the same place): a control from
  anywhere in the run mixes calm and busy parts of the session (Matrix-Game oab read +0.03 from that
  alone; `docs/results/rq2.md`, 2026-11-05).
- **Attention-mass capture runs inside the model's bf16 autocast.** Anything computed in a hooked
  kernel call is bf16 unless autocast is turned off (`attn_mass._true_fp32`); it was, at first
  (2% error in p). Chunk time in capture runs includes the capture (phase A: LingBot +5-7%, HY-World +3-5%,
  Matrix-Game +25-29%; up to twice that with `attn_mass_verify`).
- **Matrix-Game frames aren't bit-reproducible across processes.** Its VAE decoder is compiled with `max-autotune`,
  which picks conv kernels per process, so the same latents decode to frames ~1% of whose pixels differ by 1/255
  (max 4). Compare Matrix-Game runs across jobs with a tolerance; within a process, output is bit-exact
  (`docs/results/rq3.md`, 2026-11-10).
- **`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`** (set in the sbatch scripts): growing KV
  one chunk at a time otherwise fragments the caching allocator and inflates `reserved`.

## Status

One line per item: what's done, the headline result, and where the details are.
Numbers, job IDs and caveats go in `docs/results/rq<N>.md`; setup notes in `docs/setup.md`.

Done (plumbing, tested):
- Config loading, experiment grid expansion with sweeps, `--filter` / `--index` / `--dry-run`
- Run directories, metadata capture, `DONE` handling, `status.json`, runner OOM handling
  (`memory.is_oom`, `status`/`oom_chunk` columns in `load.py`; `tests/test_runner.py`; verified on a real B200 OOM)
- Trace writer/reader; `analysis/load.py` (traces, evals, revisit pairs, camera → DataFrames)
- Policies `native`, `full`, `sink_window`
- `Workload` schema; builders `repeat`, `loop`, `out_and_back`, `turn_swing`, `upstream_camera`;
  `mirror`, `grid:` and `base_example:` (LingBot's own examples) workload options; `wbench_loader.py` ([setup](setup.md#wbench-2026-10-24))
- SLURM array template + `gpu_cmd.sbatch`; `core/timing.py`, `core/memory.py`, `core/media.py`;
  `workloads/camera.py` (canonical actions → c2w trajectory)
- `core/attn_hooks.py` attention timing for instrumented runs ([setup](setup.md#attention-timing-2026-10-25))
- LingBot: submodule pinned, checkpoints in `data/checkpoints/`, `wm-lingbot` env (`envs/lingbot.yml`),
  `adapters/lingbot.py` incl. eviction; `tests/test_parity.py` bit-exact vs upstream on B200
  ([rq1](results/rq1.md#parity-and-upstream-demo-lingbot-b200-2026-10-24))
- Matrix-Game 2.0 (universal): submodule pinned, checkpoints in `data/checkpoints/matrix-game-2.0/`,
  `wm-matrixgame` env (`envs/matrixgame.yml`), `adapters/matrixgame.py` incl. eviction of self-attn +
  mouse + keyboard caches; `tests/test_parity_matrixgame.py` bit-exact vs upstream on B200, native
  and a widened window, 50 chunks each ([rq1](results/rq1.md#parity-matrix-game-20-b200-2026-10-29))
- HY-World 1.5 (WorldPlay, ar distilled): submodule pinned, checkpoints in `data/checkpoints/hy-world-1.5/`,
  `wm-hyworld` env (`envs/hyworld.yml`), `adapters/hyworld.py` (`native` only); `tests/test_parity_hyworld.py`
  bit-exact vs upstream `generate_video` on B200, 32 chunks with retrieval exercised
  ([rq1](results/rq1.md#parity-hy-world-15-b200-2026-11-07), [setup](setup.md#hy-world-env-2026-11-07))
- B200 site setup ([setup](setup.md#uva-hpc-b200-2026-10-24)); `wm-eval` env; scorers `revisit` (incl. phase-matched
  same-gap control pairs and consecutive-frame change), `camera`
- `AttentionHooks.attention_mass_by_chunk` (RQ3): sampled explicit softmax per key span, key layouts in all
  three adapters; LingBot B200: frames bit-identical with capture, p @ V matches the kernel to 1.9e-3,
  +10% chunk time at 3 cached chunks; first look: self 55-60%, chunk 0 ~11%, older chunks fall with age
  ([rq3](results/rq3.md#attention-mass-capture-2026-11-09)). Matrix-Game / HY-World layouts pass the same GPU test
  unchanged (frames bit-identical, verify_err <= 1.8e-3) ([rq3](results/rq3.md#key-layout-check-matrix-game-and-hy-world-b200-2026-11-10))
- Figures pipeline (`scripts/make_figures.py`); `rq1_scaling`, `rq2_pareto` (incl. cross-model `models_gap.png`), `cam_bias` (incl. leg x window view), `hy_ablation`, `rq3_attention` implemented

Results so far (LingBot, B200):
- RQ1: `native`/`full` OOM at chunk 38; attention kernel is >50% of chunk time from chunk 7,
  peaking at 79% ([rq1](results/rq1.md))
- RQ2: revisit LPIPS is flat across cache budgets (58 → 154 GiB, 5.2 → 1.5 fps for the same LPIPS)
  ([rq2](results/rq2.md#results-lingbot-b200-2026-10-25-figuresrq2-summarycsv))
- RQ2: LingBot doesn't follow camera commands (right ~1.3x, left ~0.85x); more cache, worse following;
  on the few truly aligned pairs there is still no cache benefit ([rq2](results/rq2.md))
- RQ2: the left/right bias is in the model, not the scene (mirror experiment); the first turn
  is symmetric (1.05 / 1.10), the bias appears from the second leg on
  ([rq2](results/rq2.md#leftright-bias-model-or-scene-2026-10-25))
- RQ2: on upstream's own camera paths (rotation-only) the bias doesn't reproduce: LingBot
  follows the first turn ~0.7x, later ones ~0.05-0.2x, either direction; only example 04 tracks
  reliably ([rq2](results/rq2.md#leftright-bias-on-upstreams-own-camera-paths-2026-10-28))
- RQ2: the cam_swing bias depends on the KV cache: windows 1-2 follow every leg nearly
  symmetrically; the right-left gap grows with the window and saturates once it holds a whole
  leg (legs 2-4: 0.14 at window 1 -> 0.78 at 16); window 0 breaks at chunk boundaries
  ([rq2](results/rq2.md#leftright-bias-vs-kv-cache-budget-2026-10-28), `figures/cam_bias_window/`)
- RQ2: a still pause longer than the window does not reset the cam_swing bias (window 4,
  pause 12: legs 2-4 gap 0.48 vs leg 1 0.13); pauses shrink it as much when the turn stays in
  cache (window 32), so it is not only the cached turns; same-seed sessions of different
  length get different noise ([rq2](results/rq2.md#does-a-still-pause-reset-the-bias-2026-10-28),
  `figures/cam_bias_pause/`)

Results so far (Matrix-Game, B200):
- RQ1: `native` is flat (KV 1.21 GiB, 311 ms/chunk, 38.6 fps, attention ~15.5%) for all 300 chunks; `full`
  OOMs at chunk 273 (after fixing an adapter bug that OOMed it at 224), attention kernel >50% of chunk time from
  chunk 15, peaking at 87% ([rq1](results/rq1.md#rq1-scaling-matrix-game-20-clean--instrumented-b200-2026-10-30))
- RQ2: all 175 runs complete (`full` fits 241 chunks); revisit LPIPS falls with the budget (0.60-0.63 `native`
  -> 0.40-0.41 `full`, levelling off at window 8 for 1/5 the memory), but revisits are no closer than any
  same-gap frame pair (pixel MAE ratio 0.92-1.03): more cache makes the video change less, not remember places
  ([rq2](results/rq2.md#matrix-game-20-sweep-b200-2026-11-03), `figures/rq2/matrixgame_*`)

Results so far (HY-World, B200):
- RQ1: `native` completes 300 chunks; KV flat at 25.7 GiB and peak at 81.2 GiB from chunk 5-6, but chunk time grows
  8.0 -> 10.1 s (2.0 -> 1.6 fps), all from context retrieval (+7.6 ms per chunk of history, 2.24 s at chunk 299);
  attention peaks at 55% of chunk time ([rq1](results/rq1.md#rq1-scaling-hy-world-15-clean--instrumented-b200-2026-11-07))
- RQ2: all 25 `native` runs complete; HY-World has a long-gap revisit advantage the others lack (revisit - control at
  gaps >= 16: loops -0.16, all 20 scenes; oab -0.04; LingBot and Matrix-Game within 0.01 of 0 at every budget), but it
  is mostly not the retrieved view (loops -0.185 with an earlier view of the place in context vs -0.193 without; oab
  -0.088 vs -0.049), and it follows camera commands (83-86% of rotation-loop revisits within 5° vs 3-8% for LingBot), so
  LingBot's long-gap null is untestable rather than negative ([rq2](results/rq2.md#hy-world-15-sweep-does-retrieval-memory-give-a-revisit-advantage-b200-2026-11-07),
  `figures/rq2/models_gap.png`)
- RQ2 context ablation (`ctx_sources`, 2^3 variants x 25 workloads, all on = native bit-for-bit): chunk 0 adds nothing
  at gaps >= 16 (dropping it: loops -0.165 vs -0.160, oab -0.060 vs -0.038, 11 GiB less peak); retrieval carries about half
  the loop advantage (off: -0.079), as much when it doesn't retrieve the place itself; recent chunks alone leave -0.042
  (`none` ~0); long-range sources only help on top of the recent chunks
  ([rq2](results/rq2.md#hy-world-context-ablation-which-source-gives-the-long-gap-advantage-b200-2026-11-07), `figures/rq2_hy_ablation/`)

Results so far (both models, B200):
- RQ2 same-gap control in LPIPS (all 350 `rq2_sweep` runs): Matrix-Game windows >= 8 revisits are no closer than
  same-gap non-revisit pairs (loops -0.006..+0.001), and its LPIPS gain tracks frame change (0.36-0.38 -> 0.18-0.21
  LPIPS/chunk); both models keep a small revisit advantage (~-0.03, from gaps < ~16) that is the same at every
  budget (for Matrix-Game only windows <= 4, see the next line). Matrix-Game oab windows >= 8 read +0.02-0.03 only because controls come from calmer parts of the session
  (post-hoc filter: -0.028, superseded by the next line) ([rq2](results/rq2.md#same-gap-revisit-control-lingbot--matrix-game-b200-2026-11-04),
  `figures/rq2/*_gap.png`, `summary.csv` `revisit_minus_control`, `frame_change_*`)
- RQ2 phase-matched control (controls within 8 chunks of the revisit, not near the same place; all 350 runs rescored):
  the Matrix-Game oab artefact goes away without the filter (windows >= 8: +0.007..+0.031 -> -0.001..+0.001, ~0 at
  every gap), so Matrix-Game windows >= 8 have no revisit advantage at all; the short-gap advantage (-0.1..-0.2 at
  gaps 2-4) stays for every LingBot budget and Matrix-Game windows <= 4
  ([rq2](results/rq2.md#phase-matched-revisit-control-b200-2026-11-05))

Results so far (all three models, B200):
- RQ3 phase A runs: all 60 complete (20 loops x LingBot `sink_window` 1+32 / Matrix-Game `full` / HY-World `native`,
  arrays 22778032/33/41); LingBot and HY-World keyframes byte-identical to `rq2_sweep`; Matrix-Game within 1-4/255
  from VAE decode noise between processes (`max-autotune` compile; `rq2_sweep` runs differ among themselves the same way,
  latents identical); capture overhead +5-7% / +25-29% / +3-5% ([rq3](results/rq3.md#phase-a-runs-b200-2026-11-10))
- RQ3 phase A analysis (`analysis/rq3_attention.py`, `figures/rq3/`): past-chunk mass is diffuse and flat with age beyond
  the previous 1-2 chunks (LingBot previous chunk 4.9x uniform, Matrix-Game 2.3x, HY-World 1.7x; ages >= 3 0.8-1.15x);
  chunk 0 is no sink (0.85-0.94x); 90% of it needs 80-85% of the chunks even for an oracle top-k, which beats
  `sink_window` by only 2-8 points of coverage at 4-16 chunks. Mass rises with view overlap at fixed age in LingBot
  (estimated camera, r 0.57; 0.07 with the command) and HY-World (r 0.64), not Matrix-Game (unverified poses); revisits draw
  +8% back to the first view at gaps 2-4 (LingBot), ~0 from gap 9; HY-World gives chunk 0 and the retrieved chunk the same
  mass (0.10 / 0.11) though only retrieval matters causally. Phase B's precondition is only weakly met
  ([rq3](results/rq3.md#phase-a-analysis-where-attention-mass-goes-2026-11-11))
- RQ3 phase B stage 0 (no GPU): `view_overlap` policy, `fidelity` scorer, all `rq2_sweep` runs scored. Every budget leaves the
  full-history session at its first eviction; afterwards Matrix-Game stays ~0.05 LPIPS closer per budget doubling, LingBot 5 vs 9
  not at all (only 17 has room). Offline, commanded-pose `view_overlap` picks different chunks (22-64%) but keeps no more phase A
  mass than `sink_window`, loses 60-80% of its best views to eviction, and for LingBot mostly not the chunks its actual camera
  would pick ([rq3](results/rq3.md#phase-b-stage-0-gates-2026-11-11), `figures/rq3_retention/`, `figures/rq3_selection/`)
- RQ3 phase B stage 1, Matrix-Game pilot (82 runs, 1.4 B200-h, `rq3_retention.yaml`): at equal KV bytes, chunks 45-60, `view_overlap`
  beats `sink_window` at 9 (-0.020 LPIPS) and 17 (-0.174, 20/20, ≈ `sink_window` at ~24) but beats `random` only at 17 (-0.052);
  by the pre-set rule (win over `random` at 9) no view effect. Mostly "keep older chunks at all"; at 9 eviction leaves only
  chunks just past the window. Regression vs `rq2_sweep` within decode noise
  ([rq3](results/rq3.md#phase-b-stage-1-matrix-game-pilot-b200-2026-11-12), `figures/rq3_retention/`)
- RQ3 phase B stage 2, Matrix-Game re-admission at budget 9 (42 runs, `readmit: true`; evicted K/V in host memory, restored on
  demand): same GPU memory, LPIPS to full history 0.45 (`view_overlap`) / 0.43 (`random`) vs 0.54 / 0.53 irreversible and 0.56
  `sink_window` (≈ `sink_window` at 19-20), but view choice is no better than random (+0.025 [0.001, 0.052]): matching views
  concentrates the slots (95% keep c-20 and c-40), random keeps a spread. Cost: 37 GiB host, `kv_swap` 46 / 60 ms median (+10 / 16%
  chunk time; 17.8 ms per 619 MiB offload, ~13-14 ms per restore) ([rq3](results/rq3.md#phase-b-stage-2-re-admission-matrix-game-budget-9-b200-2026-11-12))
- RQ3 phase B stage 3, Matrix-Game budget 9 (60 runs): `coverage` policy readmit (k slots evenly spaced / one random per age stratum)
  is no better than `view_overlap` readmit and slightly worse than `random` readmit (0.466 / 0.483 vs 0.427, chunks 45-60); all four
  re-admission rules within ~one budget doubling (eq. `sink_window` 18-20), so the selection rule barely matters and "spread beats
  match" is withdrawn. `even` is cheapest (43 ms `kv_swap`, 1.6 restores/chunk). Seed-1 `full` is *not* a ceiling: 0.30 to the seed-0
  reference, below every budget <= 17 (truncated context drifts beyond seed spread; only 1+32 stays within)
  ([rq3](results/rq3.md#phase-b-stage-3-coverage-policies-and-the-seed-1-ceiling-matrix-game-budget-9-b200-2026-11-13))
- RQ3 phase B stage 4, Matrix-Game budget 9 (20 runs, `view_overlap` `policy_seed`): a second `random` readmit draw is 0.456 vs 0.427
  (draw 1 - draw 2 = -0.029 [-0.050, -0.010], 18/20), as large as the 0.03-0.06 between readmit rules, so the rule ranking is
  within draw-to-draw noise (each random arm is one chunk schedule shared by all 20 scenes). Stands: re-admission ≈ 2x GPU cache
  (all arms eq. `sink_window` 18-20); no rule better than another
  ([rq3](results/rq3.md#phase-b-stage-4-draw-to-draw-variability-of-random-readmit-matrix-game-budget-9-b200-2026-11-14))
- RQ3 phase B stage 5, Matrix-Game budget 17 (60 runs, `per_scene: true` = one random schedule per scene, valid scene CIs):
  `view_overlap` beats random by 0.096 [0.066, 0.128], 20/20 (stage 1's shared draw understated it); `random` readmit is best
  (0.314, eq. `sink_window` ~25; -0.122 vs irreversible random); view match + readmit gains nothing (+0.001) and loses to random
  readmit (+0.027 [0.007, 0.048]). Reach into history, not the view match, is the effect
  ([rq3](results/rq3.md#phase-b-stage-5-budget-17-with-per-scene-draws-matrix-game-b200-2026-11-14))
- RQ3 phase B stage 6, Matrix-Game budget 17 (20 runs, `coverage spread: gap` = irreversibly evict the chunk leaving the smallest
  gap; pose-free, no host memory): 0.303, at the seed spread (eq. `sink_window` ~26); beats `view_overlap` by 0.037 [0.018, 0.059]
  (18/20) and per-scene random by 0.133 (20/20), ties `random` readmit (-0.011 [-0.030, +0.007]). Spread over history is the
  effect, with or without re-admission (caveat: one schedule for all scenes)
  ([rq3](results/rq3.md#phase-b-stage-6-reach-without-view-match-or-re-admission-matrix-game-budget-17-b200-2026-11-15))
- RQ3 phase B stage 7, Matrix-Game budget 9 (20 runs, `coverage gap` 1+4+4, irreversible): 0.434, eq. `sink_window` ~20;
  beats irreversible `view_overlap` / random 9 by 0.107 / 0.099 (18/20 each) and matches the `random` readmit draws' mean
  (-0.008 [-0.038, +0.016]; pre-set rule R1 + R2 hold). Re-admission's gain at 9 too, without host memory (caveat: one schedule)
  ([rq3](results/rq3.md#phase-b-stage-7-the-spread-rule-at-budget-9-irreversible-matrix-game-b200-2026-11-15))
- RQ3 phase B stage 8, Matrix-Game budgets 9 and 17 (40 runs, `coverage gap` with `per_scene: true` = equal-gap ties broken per
  scene, one schedule per scene, same coverage): 0.451 / 0.292 (eq. `sink_window` ~19 / ~26). Pre-set rule R1 + R2 + R3 hold:
  beats irreversible `view_overlap` / random 9 (-0.090 / -0.081) and per-scene random 17 (-0.144); beats `view_overlap` 17 by
  0.048 [0.030, 0.069] (19/20); matches re-admission (17: -0.022 [-0.040, -0.007]; 9: +0.010 [-0.006, +0.028]). The one-schedule
  caveat on stages 6-7 is lifted
  ([rq3](results/rq3.md#phase-b-stage-8-rule-or-schedule-gap-with-per-scene-tie-breaks-matrix-game-budgets-9-and-17-b200-2026-11-16))
- RQ3 phase B stage 9, Matrix-Game budget 5 (20 runs, `coverage gap` 1+2+2 per scene): 0.593, eq. `sink_window` 6.3. Pre-set
  rule fails: R1 -0.021 [-0.053, +0.010] vs `sink_window` 5 (13/20; -0.043 over chunks 18-60), R2 +0.031 [-0.020, +0.092] vs
  `sink_window` 9. The spread stops paying between 5 and 9 (gain -0.110 at 9 → -0.021 at 5); coverage doesn't replace the window
  ([rq3](results/rq3.md#phase-b-stage-9-where-does-the-spread-stop-paying-gap-per-scene-at-budget-5-matrix-game-b200-2026-11-16))
- RQ3 phase B stage 10, Matrix-Game budget 5 (40 runs, `coverage gap` per scene split 1+1+3 and 1+3+1): 0.585 / 0.606
  (eq. `sink_window` 6.9 / 5.4). Pre-set rule: R1 fails narrowly (1+1+3 - `sink_window` 5 = -0.028 [-0.060, +0.001]); R2 covers 0
  (1+1+3 - 1+2+2 = -0.007); R3 1+3+1 (one slot frozen on an early chunk) ≈ `sink_window` 5 (-0.008). Stage 9's failure was the
  budget, not the split
  ([rq3](results/rq3.md#phase-b-stage-10-the-window--k-split-at-budget-5-matrix-game-b200-2026-11-16))
- RQ3 phase B stage 11, Matrix-Game, the 5 out-and-back scenes (241 chunks; 15 runs, `coverage gap` per scene 1+4+4 / 1+8+8,
  `full` seed 1): off the loops the spread rule is weaker. Pre-set rule (chunks 141-240, t CIs over 5 scenes): R1 fails, gap 9
  - `sink_window` 9 = +0.010 [-0.106, +0.127] (the 4-chunk window costs what the slots gain: c-5..c-8 are worth 0.22 here vs
  0.05 on loops); R2 fails, gap 17 - `sink_window` 17 = -0.060 [-0.147, +0.027], 3/5, though over 18-240 it is -0.116, 5/5, and
  beyond `sink_window` 33. Seed spread 0.255, so there is room. `analysis/rq3_retention.py` takes the workload set as an option
  ([rq3](results/rq3.md#phase-b-stage-11-the-spread-rule-on-out-and-back-paths-matrix-game-budgets-9-and-17-b200-2026-11-17),
  `figures/rq3_retention_oab/`)
- RQ3 phase B stage 12, Matrix-Game, the 5 out-and-back scenes (10 runs, `coverage gap` per scene 1+12+4 / 1+4+12 at 17):
  the more spread slots the better, 1+4+12 0.319 < 1+8+8 0.350 < 1+12+4 0.365 < `sink_window` 17 0.411 (chunks 141-240).
  Pre-set rule (t CIs): R1, R2, R3 all fail at 5 scenes; R2 (1+4+12 - 1+8+8 = -0.031, 4/5) and R3 (1+12+4 - `sink_window` 17 =
  -0.045, 4/5) point the same way but aren't shown. Over 18-240 1+4+12 beats 1+8+8 (-0.069 [-0.134, -0.004]) and is below the
  seed spread. Stage 11's "size the window first" is wrong at 17
  ([rq3](results/rq3.md#phase-b-stage-12-the-window--k-split-at-17-on-the-out-and-back-paths-matrix-game-b200-2026-11-18))
- RQ3 phase B stage 13, Matrix-Game, the end of the split curve at 17 (50 runs, `coverage gap` per scene: 1+2+14 / 1+1+15 on
  the out-and-back scenes, 1+4+12 / 1+1+15 on the loops): R3 holds, 1+4+12 beats 1+8+8 on the loops too (0.236 vs 0.292,
  -0.056 [-0.082, -0.030], 17/20; eq. `sink_window` ~30). Out-and-back: 1+2+14 = 1+4+12 (R1 flat, 0.316 vs 0.319), 1+1+15
  turns back (R2 +0.047, 4/5; 5/5 behind 1+2+14). Loops: 1+1+15 ≈ 1+4+12 (R4 flat). Recommended at 17: sink + 2-4 recent
  chunks + spread the rest ([rq3](results/rq3.md#phase-b-stage-13-the-end-of-the-split-curve-at-17-out-and-back-scenes-and-loops-matrix-game-b200-2026-11-18), `figures/rq3_retention*/`)
- RQ3 phase B stage 14, Matrix-Game, the 2-chunk-window rule at 9 and 33 (50 runs, `coverage gap` per scene 1+2+6 / 1+2+30 on
  both sets): at 33 it beats `sink_window` 33 on both (R3 out-and-back 0.165 vs 0.402, -0.237 [-0.331, -0.143], 5/5; R5 loops
  0.073 vs 0.182, 20/20; both below the seed spread). At 9 it beats 1+4+4 on the loops (R4 -0.034 [-0.080, -0.001], 13/20) but
  not on the out-and-back scenes (R1 +0.064 vs `sink_window` 9, no difference; R2 +0.053 vs 1+4+4, 4/5 farther, not shown).
  The rule holds at 17-33; at 9 it depends on the path ([rq3](results/rq3.md#phase-b-stage-14-the-2-chunk-window-rule-at-budgets-9-and-33-out-and-back-scenes-and-loops-matrix-game-b200-2026-11-24))
- RQ3 phase B stage 15, Matrix-Game, 15 held-out out-and-back scenes (`rq3_oab_*`, 280 runs: every stage 11-14 arm, plus
  1+6+2 / 1+3+5 at 9 on all 20). At 17 / 33 the 5-scene directions are shown: 1+8+8 - `sink_window` 17 -0.098, 15/15;
  1+4+12 - 1+8+8 -0.058, 13/15; 1+12+4 - `sink_window` 17 -0.026, 12/15; 1+2+30 - `sink_window` 33 -0.353, 15/15 (0.62 of
  the seed spread). At 9 nothing is told apart (A1 1+2+6 - 1+4+4 +0.022, 11/15 farther; splits vs `sink_window` 9 within
  ±0.04, all at 1.7-1.9x the seed spread), so the 2-chunk rule stays, with no gain at 9 on these paths
  ([rq3](results/rq3.md#phase-b-stage-15-15-more-out-and-back-scenes-and-the-window-side-of-the-split-at-9-matrix-game-b200-2026-11-24), `figures/rq3_retention_oab15/`)
- RQ3 phase B stage 16, Matrix-Game, a second seed at budget 9 on the 15 held-out out-and-back scenes (75 runs, 3.7 B200-h;
  seed-1 arms vs `full` seed 1). Two-seed means: no split told apart from `sink_window` 9 (1+4+4 +0.016, 1+6+2 -0.018), A1
  1+2+6 - 1+4+4 +0.019 [-0.005, +0.043] not shown, 1+3+5 ≡ 1+4+4 (equivalent, +0.005), stage 15's window trend withdrawn on
  seed 1. The scatter at 9 splits: spread vs `sink_window` is a scene effect (noise share 0.20-0.33), split vs split is noise
  (0.56-1.00), so the rows vs `sink_window` 9 need ~50-100 scenes, not seeds. The 2-chunk rule stays
  ([rq3](results/rq3.md#phase-b-stage-16-a-second-seed-at-budget-9-the-15-new-out-and-back-scenes-matrix-game-b200-2026-11-24), `figures/rq3_retention_oab15_2s/`)
- RQ3 phase B stage 17, Matrix-Game, the window / k split at 33 (120 runs, 5.4 B200-h: 1+4+28 / 1+8+24 / 1+16+16 vs 1+2+30 on
  the 20 out-and-back scenes and the 20 loops). The 2-chunk window holds: 1+4+28 ≡ 1+2+30 on both sets (+0.005 / +0.007,
  equivalent); 1+8+24 is farther (+0.045 [+0.024, +0.066] on the return, 13/15; +0.007 on the loops); 1+16+16 far farther
  (+0.177, 15/15; +0.028, 20/20). Recommended at 17-33 on both shapes: sink + 2 recent chunks + smallest-gap spread. The
  coverage-based predictions missed W2 / W3 by 5-9x; post hoc, the return-leg level follows the spread-slot count at 17-33
  ([rq3](results/rq3.md#phase-b-stage-17-the-window--k-split-at-33-out-and-back-scenes-and-loops-matrix-game-b200-2026-11-27), `figures/rq3_retention_oab15/`)
- RQ3 phase B stage 18 (no GPU), a fidelity model over every phase B cell (27 one/two-term models of the level on kept-set statistics,
  fit on stages ≤ 16, checked on stage 17; held out but not blind). Pre-set rule: the selected model passes S1-S3 on neither set. The selected log2 coverage + log2 budget predicts the
  stage 17 levels on the loops (RMSE 0.010) but not on the return (0.064; W3 -0.031 vs -0.177); `k + log2 B` fits the
  return (0.027, S2 3/3), post hoc, and misses the loops' L2 / L3. Window length alone predicts nothing, exact c-20 / c-40 little. The per-scene gain at 9: none of nine
  predictors passes G1 (`gain17` r 0.66, Bonferroni p 0.05-0.06). Predictions for 17 unrun cells committed as the blind test
  ([rq3](results/rq3.md#phase-b-stage-18-a-fidelity-model-over-every-phase-b-cell-and-the-per-scene-gain-at-9-matrix-game-no-gpu-2026-11-28), `figures/rq3_fidelity_model/`)
- RQ3 phase B stage 19, Matrix-Game, the blind test of the stage 18 fidelity models at 25 (110 runs, 5.3 B200-h with scoring: 1+2+22 / 1+8+16 on
  the 20 loops and the 20 out-and-back scenes, plus seed 1 on the 15 new ones; predictions and rule frozen before the runs). Out-and-back
  contrast -0.079 [-0.116, -0.042] (two seeds): `k + log2 B` passes the pre-set rule, log2 coverage + log2 budget is outside the scene CI. Loops -0.022 [-0.035, -0.011]: neither
  model. Weak point: the k reading rests on seed 1 (seed 0 alone: both), the seed shifts the contrast by 0.05, and the 17/33 interpolation is not excluded. 1+2+22 at 25
  is closer than 1+8+16 on both sets
  ([rq3](results/rq3.md#phase-b-stage-19-the-blind-test-of-the-fidelity-models-at-25-out-and-back-scenes-and-loops-matrix-game-b200-2026-11-28), `figures/rq3_blind25/`)
- RQ3 phase B stage 20, LingBot at 17 (143 runs, 9.5 B200-h; first LingBot retention run): 1+2+14 (spread) vs `sink_window` 17, LPIPS to `full` over chunks 18-37, 40 scenes each with its own
  seed (the CI covers the seed draw). **The rule carries**: -0.078 [-0.103, -0.053], 36/40 (loops -0.086, 19/20; out-and-back -0.070, 17/20; shared seed 0 -0.092), the same size as Matrix-Game in that
  window; no shared-seed effect shown (+0.006 [-0.035, +0.046]). `full` OOMs at 38, so nothing past chunk 37 has an exact reference
  ([rq3](results/rq3.md#phase-b-stage-20-does-the-spread-rule-carry-to-lingbot-1214-vs-sink_window-17-b200-2026-11-28), `figures/rq3_lingbot17/`)
- RQ3 phase B stage 21, LingBot at 17, the window / k split on stage 20's 40 sessions (82 runs, 4.8 B200-h): **not told apart** by the pre-set rule: 1+8+8 - 1+2+14 +0.013 [-0.008, +0.033], 1+4+12 - 1+2+14
  -0.009 [-0.031, +0.012] (40 sessions detect ~0.03); all three splits beat `sink_window` 17 by 0.065-0.087, so by the CIs a window of 2-8 matters less than half as much as 1+2+14's gain from spreading. 1+2+14 stays, by default. Reported only: 1+8+8 - 1+4+12
  +0.022, p 0.011 unadjusted ([rq3](results/rq3.md#phase-b-stage-21-the-window--k-split-on-lingbot-at-17-1412-and-188-vs-1214-b200-2026-11-29), `figures/rq3_lingbot17_split/`)

- RQ3 phase B stage 22, LingBot `full` past chunk 37 (K/V in host memory, streamed per layer; opt-in model config `host_kv: {gpu_chunks: G}`): **exact** (38 of 38 keyframes byte-identical to the all-GPU `full`, streaming from chunk 4; 61 of 61 between G = 12 and 28) and no OOM at 61
  chunks: 704 s, 26.4 s at chunk 60, 146 GiB peak, 114 GiB host (G = 28). 61-chunk sweep planned (stage 23): 22.9 B200-h, with 1+12+4 proposed in place of 1+4+12 (7% apart from 1+2+14 in coverage); 40 sessions detect ~0.04-0.05 at 38-60
  ([rq3](results/rq3.md#phase-b-stage-22-a-lingbot-full-reference-past-chunk-37-kv-streamed-from-host-memory-b200-2026-11-30), `figures/rq3_lingbot61/`)
- RQ3 phase B stage 23, LingBot at 17 over chunks 38-60, 40 own-seed sessions against the 61-chunk `full` (200 runs, 24.9 B200-h + 17.2 lost to a leak of mine, fixed): **the gain persists past chunk 37** (1+2+14 - `sink_window` 17 -0.057 [-0.077, -0.037]) and
  **coverage matters, already at 8** (1+12+4 - 1+2+14 +0.042 [+0.020, +0.063]; 1+8+8 +0.021 [+0.005, +0.036], at the edge). All gates pass, 6141 keyframes byte-identical to stages 20-22. 1+2+14 is the closest split tested
  ([rq3](results/rq3.md#phase-b-stage-23-lingbot-at-17-past-chunk-37-1214--188--1124-vs-sink_window-17-b200-2026-11-30), `figures/rq3_lingbot61_sweep/`)
- RQ3 phase B stage 24, LingBot at 9, 40 own-seed sessions against stage 23's 61-chunk `full` (162 runs, 11.8 B200-h): **the spread rule beats `sink_window` 9, early and late** (1+2+6 - `sink_window` -0.078 [-0.093, -0.063] over chunks 10-29,
  -0.023 [-0.034, -0.011] over 38-60, near the cross-seed ceiling) and **the recent window matters, already at 4** (1+4+4 - 1+2+6 +0.031 early, +0.013 late; 1+6+2 +0.056 / +0.017). All 19 gates pass. 1+2+6 is the closest split tested
  ([rq3](results/rq3.md#phase-b-stage-24-lingbot-at-9-126--144--162-vs-sink_window-18-b200-2026-12-01), `figures/rq3_lingbot9/`)
- RQ3 phase B stage 25, LingBot at 33, 40 own-seed sessions against stage 23's 61-chunk `full` (162 runs, 20.6 B200-h): **not told apart** by the pre-set rule: 1+2+30 - `sink_window` 33 -0.023 [-0.045, +0.000] (p 0.050), and the window
  question **not answered**: the positive control 1+28+4 (coverage 1.58x) is `equivalent` to 1+2+30 (+0.000), and 1+16+16 (equal coverage) -0.023, not shown. All gates pass. Reported only: 1+16+16 is the one arm clearly closer than `sink_window`
  (-0.045, 33/40); 1+2+30 is the noisy arm (SD 0.071) and, post hoc, evicts recent chunks when gaps tie. The "1+2+k" recommendation doesn't carry to 33 as stated
  ([rq3](results/rq3.md#phase-b-stage-25-lingbot-at-33-1230--11616--1284-vs-sink_window-132-b200-2026-12-02), `figures/rq3_lingbot33/`)

- RQ3 phase B stage 26, LingBot at 33 on 40 held-out sessions (new seeds, new 61-chunk `full`s; 201 runs, 29.3 B200-h; stopped at the interim, batch 2 not run): **1+2+30 beats `sink_window` 33** (-0.039 [-0.064, -0.013]);
  the longest window at no coverage cost, 1+16+16, **doesn't beat 1+2+30** (+0.009, not shown; beats `sink_window` -0.029); ties to the oldest ≡ random ties (+0.002, equivalent). Stage 25's candidate dropped, its "doesn't carry to 33"
  withdrawn: 1+2+k holds at 9-33. Exact cross-seed distance 0.599 (loops, 38-60), below the stand-ins
  ([rq3](results/rq3.md#phase-b-stage-26-the-longest-recent-window-at-no-coverage-cost-lingbot-at-33-on-held-out-sessions-b200-2026-12-02), `figures/rq3_lingbot33_held/`)

- RQ3 (a) quality, step A0 (no B200): `wm-wbench` env (`envs/wbench.yml`), WBench tier-1 weights (2.4 GB, pinned) and its AMT / RAFT
  submodules; `wmh/eval/wbench_metrics.py` scores 7 tier-1 metrics **per chunk** (dense terms at WBench's own time step, each in the chunk
  of its latest frame) plus WBench's whole-video scores, which the per-chunk terms rebuild exactly; `evaluate.py --scorers wbench`
  (`--wbench-chunks`, `--wbench-stride`), `load.load_wbench`, `tests/test_wbench_metrics.py`. smoke on A100: ~0.19 s/frame, so A2 is ~39 A100-h unrestricted, ~10-15 with windows / stride.
  `tests/test_lingbot_cudnn.py` for (b): on A100 an OOM in a warm process switches the VAE to a cached fallback plan for good (stage 23's
  signature), a cold one doesn't; not yet run on B200 ([rq3](results/rq3.md#a0-done-wbench-tier-1-scorer-and-the-cudnn-test-2026-12-03), [setup](setup.md#wbench-tier-1-metrics-2026-12-03))
- RQ3 (a) quality, step A1 (~6.5 A100-h, no B200): scorer deterministic (bitwise within / across processes on A100; A40 within 1e-4 of the window means), windows and stride derivable from saved per-anchor terms (`wbench_terms.npz`),
  identical prefixes give identical terms (x264 look-ahead ≤ 3.3 chunks), stride 2 changes nothing (≤ 1/10 margin). **Sensitivity gate** (`sink_window` 1+4 vs 1+32, 20 loops): with 8x more cache both models drift further from the opening view
  (`bg_clip_first` -0.048 LingBot / -0.087 Matrix-Game) and lose per-frame quality (MUSIQ -0.035 / -0.065) late in the session; LingBot passes 5 of 11 metrics, nothing frame-to-frame; Matrix-Game with a large cache goes still (flow 1.4 vs 18 px),
  so its adjacent-frame metrics are motion proxies. A2 rule fixed: primary `bg_clip_first` + `imaging_quality`, margins = one budget doubling, rule - `sink_window` at 9 / 17 / 33, Holm over 6 per model; A2 ~16 A100-h, not run
  ([rq3](results/rq3.md#step-a1-scorer-checks-and-the-sensitivity-gate-2026-12-04), [A2 rule](results/rq3.md#a2-rule-2026-12-04-fixed-after-a1-before-any-a2-video-is-scored), `figures/rq3_quality_gate/`)

In progress:
- H100 (CS cluster): upstream demo + parity test queued as of 2026-10-21, not yet run there.

TODO (stubs raise `NotImplementedError`):
- RQ3 phase B, next ([candidates](results/rq3.md#phase-b-stage-26-the-longest-recent-window-at-no-coverage-cost-lingbot-at-33-on-held-out-sessions-b200-2026-12-02)):
  ~~a second seed at 9~~ (stage 16; a 3rd / 4th seed would size only 1+2+6 vs 1+4+4); ~~the window at 33~~ (stage 17); ~~a fidelity
  model over every phase B cell~~ (stage 18); ~~the blind test of its predictions, 1+2+22 vs 1+8+16 at 25~~ (stage 19; more seeds there would size the seed effect); a path that never revisits (needs new `full` references); per-scene draws at budget 9 readmit (the stage 8 R3 baseline at 9 is still shared schedules); ~~LingBot at budget 17~~ (stage 20); ~~a LingBot `full` reference past chunk 37~~ (stages 22-23); ~~the window / k split on LingBot~~ (stages 21, 23); ~~LingBot at 9~~ (stage 24); ~~LingBot at 33~~ (stage 25: not told apart); ~~the longest window at no coverage cost, 1+16+16 at 33, on new sessions~~ (stage 26: not better than 1+2+30); longer sessions at 33 (only the 20 out-and-back scenes are longer than 61; ~36 B200-h at 121 chunks, ~113 at 241, the return leg); quality metrics for the recommended rule (WBench tier 1, no generation, 0 B200-h; A0-A1 done, A2 rule fixed, scoring ~16 A100-h next); the cuDNN near-OOM test (~0.5 B200-h). Costed, order (a) quality + (b) cuDNN, then decide (c): [plan](results/rq3.md#after-stage-26-what-the-three-next-candidates-need-and-cost-2026-12-03-plan-not-run). Pre-/post-run tools: `scripts/rq3/`
- Third-person (orbit) camera paths for WBench cases
- WBench tiers 2-3 (`spatial_consistency` / reconstruction need MegaSAM / DA3 / DreamSim; VLM metrics need an external API
  key); tier 1 is done, see Status
- Pose estimation for translation loops (e.g. MegaSAM), so their revisit pairs can be aligned too

Placeholders to fill:
- Upstream repo URLs + pinned commits — `third_party/README.md` (LingBot, Matrix-Game, HY-World, WBench done)
- Checkpoint paths, output fps — `configs/models/*.yaml` (all three done)
- WBench case IDs — `configs/workloads/*.yaml` (`rq1_case_a_x300`: case 72; RQ2 done)
- Upstream Python/requirements paths — `envs/*.yml` (all three done)

## Next steps

1. ~~Upstream demo + `tests/test_parity.py`~~ — passing on B200; H100 still pending.
2. ~~Runner OOM handling; canonical-action smoke run through `scripts/run.py`~~ (B200).
3. ~~`wbench_loader.py`; build `rq1_case_a_x300`; first RQ1 runs~~ (B200, clean); ~~RQ1 figure~~ (`figures/rq1/`).
4. RQ2: ~~`loop` / `out_and_back` builders and revisit workloads~~; ~~revisit LPIPS~~;
   ~~LingBot sweep~~ (done); ~~`wm-eval` env, revisit scoring, `analysis/rq2_pareto.py`~~ (done:
   LPIPS is flat across budgets, dominated by camera drift); ~~camera scorer, estimator validation,
   aligned-pair LPIPS in `rq2_pareto`~~ (no cache benefit on aligned pairs either); ~~left/right
   bias: model or scene~~ (model; mirror experiment, `figures/cam_bias/`). Next: check the bias on
   ~~upstream's own example~~ (doesn't reproduce; LingBot barely follows later turns there); ~~bias vs cache budget~~ (grows with the window, `cam_bias_window`); pose estimator (e.g. MegaSAM) for translation loops; WBench scorers.
5. ~~Matrix-Game adapter~~ (bit-exact); ~~Matrix-Game RQ1 runs~~ (done); ~~Matrix-Game RQ2 runs~~ (done; LPIPS gain is a
   static-video effect); ~~same-gap LPIPS control in the `revisit` scorer~~ (done: confirms it; small cache-independent
   short-gap advantage in both models); ~~phase-matched control~~ (done: removes the Matrix-Game oab artefact; large windows
   show no revisit advantage); ~~HY-World adapter~~ (bit-exact); ~~HY-World RQ1~~ (done: bounded memory, retrieval
   time linear in session length); ~~HY-World RQ2~~ (done: long-gap revisit advantage, mostly not from the retrieved
   view; camera following differs by model). ~~HY-World context ablation~~ (done: retrieval and
   recent chunks, not chunk 0). RQ3 phase A ~~runs~~ (all 60), ~~analysis~~ (done: mass diffuse beyond the last 1-2 chunks, tracks view overlap,
   weak case for `attn_topk`). ~~Plan RQ3 phase B~~ (`view_overlap` vs `sink_window`, fidelity to full history); ~~stage 0 gates~~ (fidelity has range in Matrix-Game, little in LingBot; view picks keep no more mass). ~~Matrix-Game pilot~~ (older chunks beat recent ones at equal budget; view choice matters only at 17). ~~Re-admission at 9~~ (≈ 2x the GPU cache, but random retrieval as good as view-based). ~~Coverage policy, seed-1 ceiling~~ (selection rule barely matters
   with re-admission; seed spread 0.30 sits below every budget <= 17). ~~Draw-to-draw variability~~ (as large as
   the rule differences: no rule beats another). ~~Budget 17, per-scene draws~~ (reach, not view match: `view_overlap` wins
   irreversibly, random wins with re-admission). ~~Irreversible spread rule~~ (`coverage gap` at 17: at the seed spread without
   poses or host memory; ~~at 9~~ too: matches re-admission; ~~per-scene schedules~~: the rule, not its schedule; ~~budget 5~~: stops paying, 2 + 2 slots ≈ `sink_window` 5). Next: camera following for Matrix-Game; WBench quality metrics to check what
   dropping chunk 0 costs beyond revisits.
