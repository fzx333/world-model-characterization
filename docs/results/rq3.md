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
