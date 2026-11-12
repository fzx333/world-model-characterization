# RQ3 results and run log

Where attention mass goes (by chunk age, by view overlap), and whether attention- or view-based
retention beats a sliding window at equal budget. Short conclusions live in `docs/design.md`
Status; this file holds methods, numbers, job IDs and caveats. Newest entries last.

## Attention-mass capture (2026-11-09)

**Method** (`wmh/core/attn_mass.py`, called from `AttentionHooks` after each `_wmh_attention` call,
`instrumented` mode with `options.capture_attn_mass`):
- For every attention call: 8 evenly spaced heads (`attn_mass_heads`) and 64 random queries
  (`attn_mass_queries`, fresh per call, from the sampler's own seeded generator), explicit
  p = softmax(q k^T / sqrt(d)) in fp32 over **all** keys, summed over the key spans the adapter
  reports (`ModelAdapter.attention_key_layout()`), averaged over sampled rows. Per call the masses
  sum to 1. Head blocks are sized to keep fp32 scratch under 512 MiB.
- Key layouts: LingBot / Matrix-Game = retained chunks in buffer order + the chunk being generated
  (label = its own idx, age 0); HY-World = text K/V (label -1) + context latent frames + (denoise
  only) the current chunk. Matrix-Game: self-attention only, not the action module's caches.
- Trace: `extra.attn_mass = {phase: {chunk: mass}}` (mean over layers; each layer = mean over its
  calls in the phase, e.g. the 4 denoising steps) and `extra.attn_mass_layer = {phase: {chunk:
  [per layer]}}`. JSON keys are strings.
- Capture runs **outside autocast and TF32**: the kernel call sits inside the model's bf16
  autocast, which otherwise silently ran the "fp32" QK^T in bf16 (0.6% median, 2.2% max error in
  p @ V vs an fp64 reference on LingBot; found by the check below, test
  `test_mass_is_fp32_under_bf16_autocast`).
- `attn_mass_verify: true` also computes p @ V for the sampled rows and records
  `extra.attn_mass_verify_err` = max over calls of ||p V - kernel out|| / ||kernel out||.

**Validation, LingBot B200** (`tests/test_attn_mass_gpu.py`, job 22712617, 1 passed): 7 chunks of
canonical actions under `sink_window` sink 1 window 2 (eviction exercised), capture on vs off.
- Frames bit-identical with and without capture.
- `verify_err` 1.86-1.92e-3 on every chunk (kernel vs fp64 reference alone: 1.7e-3, i.e. the
  flash kernel's own bf16 rounding); labels = kept chunks + current chunk after each eviction;
  every layer's mass sums to 1.
- Overhead: chunk time 2.32 -> 2.55 s (+10%) at 3 cached chunks. Capture cost scales with the
  key count like attention does, so expect more at large windows (attention is ~75% of chunk
  time at window 32); measure on the first phase-A run. `t_attn_ms` excludes it, chunk time
  doesn't: take FPS and attention share from runs without capture.

First look (same test; denoise phase, mean over layers; context = chunk 0 + 2 recent):

| chunk | self | chunk 0 | previous | the one before |
|---|---|---|---|---|
| 1 | 0.625 | 0.374 | - | - |
| 3 | 0.607 | 0.140 | 0.158 (2) | 0.095 (1) |
| 6 | 0.547 | 0.110 | 0.245 (5) | 0.098 (4) |

The chunk itself takes 55-60%, chunk 0 ~11% even as it ages, and mass on the other cached chunks
falls with age. One session, 7 chunks: indicative only.

## Proposed experiment (2026-11-09, not run)

Phase A submitted 2026-11-10: see [Phase A runs](#phase-a-runs-b200-2026-11-10).

**Phase A: where does attention mass go?** `configs/experiments/rq3_attention.yaml`: instrumented
replays, with capture on, of the 20 `rq2_loops` sessions (61 chunks, revisits at gaps 2-60). Capture
doesn't change frames, so masses join the clean runs' existing revisit pairs and LPIPS.
- LingBot `sink_window` sink 1 window 32 (~33 chunks of history), Matrix-Game `full`, HY-World
  `native`; 60 runs, est. ~8 B200 GPU-hours (LingBot ~10 min/run, HY-World ~11, Matrix-Game ~2).
  Check that keyframes are byte-identical to `rq2_sweep` (as for the HY-World ablation).
- `analysis/rq3_attention.py`:
  1. mass vs age (layer x age heatmap; chunk 0 separately), denoise phase;
  2. concentration: how many past chunks hold 90% of the non-self mass (the budget a top-k policy
     would need to match full history);
  3. mass vs view overlap at fixed age (FOV overlap of chunk poses; commanded poses for
     HY-World, which follows commands; for LingBot only the rotation loops, using the camera
     scorer's estimated poses, since its generated camera drifts from the command);
  4. revisits: mass on the first-view chunk at a revisit vs a same-age, phase-matched non-revisit
     chunk, and whether per-pair revisit LPIPS is lower when that mass is higher;
  5. HY-World: mass per role (text, chunk 0, recent, retrieved) next to the context ablation's
     causal effects (chunk 0 adds nothing at gaps >= 16, retrieval half the loop advantage).
     A source that gets mass but has no effect, or the reverse, says how far attention mass can be
     trusted as a retention signal.

**Phase B: retention at equal budget** (only if phase A shows old-chunk mass that depends on content,
e.g. revisits draw mass back to the first view). 9 chunks: `sink_window` 1+8 vs `attn_topk` 1+4+k4
vs `view_overlap` 1+4+k4, with window 4 and window 32 / `full` as bounds from RQ2; LingBot and
Matrix-Game, 3 seeds. Open points:
- Outcome metric. RQ2 found no long-gap revisit benefit from more cache in LingBot or Matrix-Game
  (full included), so revisit LPIPS can't separate policies there. Proposed instead: fidelity to
  the full-history session (same seed and noise), i.e. per-chunk LPIPS to the window-32 / `full`
  video, plus revisit LPIPS as secondary.
- `attn_topk` needs the mass fed back (runner calls e.g. `policy.observe(chunk, mass)` after each
  chunk) and capture in clean runs; its cost is the policy's cost and should be timed as such
  (e.g. capture only in the cache_update forward, 1 call per layer). An evicted chunk never
  returns (H2O-style).
- `view_overlap` scores cached chunks against the upcoming *commanded* pose, which is the
  generated view for HY-World but not for LingBot.

## Key-layout check: Matrix-Game and HY-World (B200, 2026-11-10)

`tests/test_attn_mass_gpu.py` with `WMH_MASS_MODEL=matrixgame` (env `wm-matrixgame`, job 22776666) and
`WMH_MASS_MODEL=hyworld` (env `wm-hyworld`, job 22776667): 7 chunks, capture + verify on vs off, both
**1 passed**. The key layouts needed no fix.
- Frames bit-identical with and without capture, in both models.
- `verify_err` 1.75-1.80e-3 (Matrix-Game) and 1.72-1.82e-3 (HY-World) on every chunk, the same as
  LingBot's 1.9e-3 (the bf16 kernel's own rounding); every layer's mass sums to 1. So the span totals match
  the key length (`_check_spans`), and the spans are in the right place, since p @ V reproduces the kernel output.
- Labels = context + current chunk in every chunk. Matrix-Game under `sink_window` 1+2: `[0, 2, 3]` at chunk 4
  after eviction. HY-World ignores the policy; its own retrieval dropped chunk 1 at chunk 6 (`[0, 2, 3, 4, 5]`),
  and the labels followed it. HY-World's text K/V shows up as label -1.
- Calls per chunk: Matrix-Game 90 denoise (30 layers x 3 steps) + 30 cache_update; HY-World 216 denoise
  (54 double blocks x 4 steps) + 54 cache_update (from chunk 1 on).
- Overhead (chunk time, capture on vs off): Matrix-Game 321 -> 431 ms (+34%, chunks 2-6, 3 cached chunks);
  HY-World +9% at chunk 0, rising to +11-13% at 4-5 context chunks (8.0 -> 8.9 s at chunk 6). Matrix-Game's
  relative cost is larger because its chunk is short (~0.3 s), so the per-call sampler work weighs more.

First look (denoise, mean over layers; one session, indicative only):

| model | chunk | text | self | chunk 0 | previous | older |
|---|---|---|---|---|---|---|
| Matrix-Game | 3 (ctx 0,1,2) | - | 0.636 | 0.132 | 0.132 | 0.100 |
| Matrix-Game | 6 (ctx 0,4,5) | - | 0.508 | 0.102 | 0.253 | 0.137 |
| HY-World | 3 (ctx 0,1,2) | 0.057 | 0.435 | 0.184 | 0.179 | 0.145 |
| HY-World | 6 (ctx 0,2-5) | 0.055 | 0.328 | 0.107 | 0.248 | 0.071-0.116 |

Same pattern as LingBot: the previous chunk gets the most context mass, chunk 0 stays at ~10% as it ages,
and older chunks get less. HY-World puts less on the chunk itself (33-44% vs 51-64%) and ~5-9% on the text.

## Phase A runs (B200, 2026-11-10)

`configs/experiments/rq3_attention.yaml`, 20 `rq2_loops` sessions per model, `instrumented` with capture
(8 heads, 64 queries per call, no verify). One array per model, policy filter via
`run_array.sbatch` `FILTERS`:

| model | policy | env | array job |
|---|---|---|---|
| LingBot | `sink_window-sink1-window32` | `wm-lingbot-b200` | 22778032 |
| Matrix-Game | `full` | `wm-matrixgame` | 22778033 |
| HY-World | `native` | `wm-hyworld` | 22778041 |

**First-run checks** (vs the matching `rq2_sweep` clean run, same workload / policy / seed):
- LingBot (`rq2_loop_5`, task 22778032_0, 10 min): complete, 61 chunks; **61/61 keyframes
  byte-identical**, `ctx_chunks_attended` and `kv_bytes` identical in every chunk. Capture overhead (chunk time vs
  the clean run) **+4-6% at every context size** (+5.4% at 3-9 cached chunks, +5.7% at the full 33),
  402 -> 423 s of chunk time per session. It doesn't grow with the window as expected (capture scales with the keys
  like attention does). It is below the test's +10% (see the verify note below). RQ1 puts instrumented-without-capture
  at 0-3.5% over clean, so most of this is capture.
  Masses sum to 1 in every chunk; at chunk 60 (33 cached): self 0.39, previous 0.10, the one before 0.04.
- Matrix-Game (`rq2_loop_5`, task 22778033_0, 7.4 min): complete, 61 chunks; `ctx_chunks_attended` and
  `kv_bytes` identical in every chunk, but **0/61 keyframes byte-identical**: decode noise between processes, not capture
  (the GPU test gives bit-identical frames with and without capture in one process). Over all 20 workloads: pixels
  differ by 1/255 on 1.2-1.3% of pixels, by more than 1 on ~1e-6 of them (max 4/255), and the differing fraction
  doesn't grow over the session (1.34% at chunks 0-9, 1.19% at 30-60), so the latents are the same and only the
  VAE decode differs. `rq2_sweep`'s own runs differ among themselves in the same way: chunks 0-1, whose latents are
  the same under every policy, differ between `full` and the other 6 policies by up to 2/255 on 0.9% of pixels
  (115 of 240 pairs identical). Cause: the decoder is compiled with `max-autotune` (`compile_vae_decoder`, default
  on), which benchmarks conv kernels (incl. TF32 Triton ones) in each process, so the decode depends on which
  kernel wins. For phase A this is harmless: masses come from the DiT path, and rq2's LPIPS on its own keyframes
  is within a few /255 of these. It also means every Matrix-Game LPIPS in RQ2 carries this decode noise (~1% of
  pixels off by 1/255). Compare Matrix-Game runs across processes with a tolerance, not byte-identity; turning
  the compile off would make decode deterministic but change `vae_decode` time.
  Capture overhead **+25-35%** (+35% at 3-9 cached chunks, +27% at 40-60; median 716 -> 895 ms per chunk):
  Matrix-Game's chunks are short (~0.3-1 s), so the sampler's per-call work weighs more. Chunks 0-1 took
  181 s + 109 s, all `vae_decode`: a cold autotune in this job (the rq2 run's were 5.4 s + 3.4 s, cache warm);
  warmup chunks are dropped in analysis. Masses sum to 1; at chunk 60 (60 cached): self 0.22, previous 0.03, and
  chunk 16 (0.04) gets more than the previous one; mass is spread much more thinly over history than in LingBot.
- HY-World (`rq2_loop_5`, task 22778041_0, 9.5 min): complete, 61 chunks; **61/61 keyframes byte-identical**,
  `ctx_chunks` (retrieved context), `ctx_chunks_attended` and `kv_bytes` identical in every chunk. Capture overhead
  **+3-5%** (+4.8% at 3-5 context chunks, +3.2% once the context is at its 5 chunks; 8.15 -> 8.40 s median), 476 -> 493 s
  of chunk time per session. Masses sum to 1; at chunk 60 (context `[0, 1, 57, 58, 59]`): self 0.37, previous 0.20,
  chunk 0 0.13, chunk 1 0.11, 58 0.09, 57 0.06, text ~0.05.

Overhead in the runs is about half the GPU test's (LingBot +5-7% vs +10%, HY-World +3-5% vs +11-13%), most likely
because the test also runs `attn_mass_verify`, which copies V to fp32 and computes p @ V for every sampled row, about
as much work again as the softmax; phase A doesn't. Matrix-Game's
+25-29% vs the test's +34% is the same effect, smaller relative to its cost.

**All 60 runs** (same check, every workload): all complete with 61 chunks. LingBot and HY-World: 61/61 keyframes
byte-identical, context and KV identical in all 40 runs. Matrix-Game: context and KV identical in all 20, keyframes
within 1-4/255 (decode noise, above). Masses sum to 1 within 2e-4 in every chunk. Capture overhead (chunk time vs
the clean twin, chunks >= 3): LingBot +5.1-6.9%, Matrix-Game +25.3-28.7%, HY-World +3.0-4.8%. Runs were made from
`0a3e74d` plus this entry's uncommitted doc/sbatch edits (`git_dirty` in `meta.json`), with no code changes.
Next: `analysis/rq3_attention.py` (items 1-5 above).
