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

**Phase B: retention at equal budget** (superseded by
[Phase B plan](#phase-b-plan-view_overlap-vs-sink_window-at-equal-budget-2026-11-11-not-run)) (only if phase A shows old-chunk mass that depends on content,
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
Analysis: see [Phase A analysis](#phase-a-analysis-where-attention-mass-goes-2026-11-11).

## Phase A analysis: where attention mass goes (2026-11-11)

`analysis/rq3_attention.py` on the 60 phase A runs (`python scripts/make_figures.py --only rq3`, ~1.7 min on the login
node), output in `figures/rq3/`. **Denoise phase** only, mean over layers unless per-layer. Revisit pairs, LPIPS and
LingBot's estimated camera come from the matching clean `rq2_sweep` run (same workload / policy / seed), via the
`ref_runs` option; the HY-World ablation effects from `figures/rq2_hy_ablation/ablation_effects.csv`.

**Units.** For chunk c being generated, the keys are c itself (*self*), the past chunks in its context (chunk 0
included) and, for HY-World, the text. *rel* = a past chunk's mass over the uniform share of the past-chunk mass
(1 = uniform), so contexts of different size compare (chunks have equal token counts in every model). Age = c - j.
*Steady state*: LingBot / Matrix-Game c >= 33 (LingBot's window full; Matrix-Game then holds 33-60 chunks), HY-World
c >= 6 (chunk 0 + 3 recent + 1 retrieved). Means are per scene first, then across the 20 scenes.

### (1) Mass by age (`mass_age.png`, `mass_layer_age.png`, `mass_summary.csv`, `mass_age.csv`)

Steady state, share of all attention mass:

| model | past chunks | self | text | chunk 0 | previous chunk | rest of the past |
|---|---|---|---|---|---|---|
| LingBot (1 + 32) | 33 | 0.374 | - | 0.018 | 0.092 | 0.516 |
| Matrix-Game (`full`) | 33-60 (median 46) | 0.242 | - | 0.015 | 0.039 | 0.705 |
| HY-World (`native`) | 5 | 0.355 | 0.052 | 0.104 | 0.198 | 0.292 |

rel (x uniform) by age:

| model | chunk 0 | 1 | 2 | 3-4 | 5-8 | 9-16 | 17-32 | 33-60 |
|---|---|---|---|---|---|---|---|---|
| LingBot | 0.94 | 4.86 | 1.67 | 0.95 | 0.86 | 0.91 | 0.81 | - |
| Matrix-Game | 0.87 | 2.30 | 1.22 | 1.03 | 1.15 | 1.14 | 0.94 | 0.84 |
| HY-World | 0.85 | 1.69 | 0.85 | 0.68 | 0.88 | 0.93 | 1.01 | 0.93 |

(HY-World ages >= 4 are its one retrieved chunk; ages 1-3 the recent chunks.)

- **Only the previous one or two chunks stand out; from age ~3 on, every past chunk gets about its uniform share**
  (0.8-1.15x), with no steady decline over 30-60 chunks. The earlier "older chunks fall with age" (GPU test, 7 chunks)
  was the first two ages.
- **Chunk 0 is not an attention sink at chunk level**: 0.85-0.94x uniform in all three models, in nearly every layer
  (per layer: below uniform in 70% of LingBot's layers, 93% of Matrix-Game's, 96% of HY-World's; range 0.3-2.1x).
  Its ~11% in the 7-chunk test
  was just 1/n of a small context. (Token-level sinks inside a chunk aren't resolved by per-chunk sums.)
- Per layer (`mass_layer_age.png`, colour clipped at 4x): the previous chunk ranges 1.1-8.2x uniform over LingBot's
  layers (lowest in layer 1), 1.05-5.8x for Matrix-Game, 1.07-2.4x for HY-World. At ages >= 3 every layer stays within
  0.4-1.8x of uniform.
- Self mass levels off at 0.37 (LingBot) and 0.35 (HY-World), whose contexts are bounded; under Matrix-Game `full` it
  keeps falling as history grows (0.68 at chunk 1 -> 0.22 at chunk 60): the history takes mass roughly in proportion
  to its size.

### (2) Concentration (`concentration.png`, `concentration.csv`)

Past chunks needed to cover a share of the past-chunk mass, median over steady-state chunks. *Oracle* = top-k by
mass, chosen per chunk with the full history in view (the best an attention-guided policy could pick); *sink +
recent* = chunk 0 + the k-1 newest (`sink_window`).

| model | past chunks | k50 oracle / sink+recent | k90 oracle / sink+recent | per-layer k90 (median / min) | 4 kept: covered, oracle / sink+recent | 8 kept |
|---|---|---|---|---|---|---|
| LingBot | 33 | 11 / 14 | 27 / 29 | 27 / 24 | 0.28 / 0.26 | 0.42 / 0.37 |
| Matrix-Game | 46.5 | 17 / 21 | 38 / 43 | 37 / 33.5 | 0.17 / 0.11 | 0.28 / 0.21 |
| HY-World | 5 | 2 / 2 | 5 / 5 | 5 / 4 | 0.88 / 0.82 | - |

- **The past-chunk mass is diffuse**: 90% of it needs 80-85% of the chunks in context, even for the oracle, and in every
  layer (per-layer k90 / n is 0.75-0.9 for LingBot and Matrix-Game, 0.8-1.0 for HY-World; no layer is concentrated). The curves sit only a little above the
  uniform line k/n.
- **Oracle top-k beats sink + recent by only 2-8 points of coverage** at budgets of 4-16 chunks (LingBot 0.42 vs 0.37 at
  8, 0.65 vs 0.59 at 16; Matrix-Game 0.28 vs 0.21 at 8, 0.48 vs 0.40 at 16). That is the most an attention-mass policy could gain on this measure, before the eviction itself changes the
  mass.

### (3) Mass vs view overlap at fixed age (`mass_overlap.png`, `mass_overlap.csv`, `retrieval_check.csv`)

Overlap = HY-World's own FOV-overlap measure (upstream `calculate_fov_overlap_similarity`, ported to numpy: share of
Monte-Carlo points in a ball of radius 8 around the current camera, seen by the current view, that the past camera also
sees within distance 8), on each chunk's end pose, 90 x 60 deg FOV for every model (LingBot 90 x 60, HY-World 89.4 x
58.2). Poses: LingBot = the camera scorer's estimate (9 rotation loops only); HY-World = its own commanded path
(4 latent poses per chunk, 0.08 / 3 deg per latent; it follows commands, rq2.md), all 20 loops; Matrix-Game = the
canonical command (**unverified**: its camera isn't measured). Chunk 0 and self excluded.

**Port check.** Re-running upstream's retrieval choice (60 x 35 deg, candidate latents h*4 and h*4+2 against the 4
current latents) on these poses picks the chunk HY-World actually retrieved in **1100 / 1100** steady-state chunks
(1099 / 1100 with 10k points; the miss was 0.011 apart). So the HY-World poses and the overlap measure are right.

Measure: log2 rel with two fixed effects removed, (scene, age) and (scene, chunk generated), so neither age nor the
phase of the loop drives it; then correlate with overlap (same treatment).

| model | poses | keys | two-way r | slope (log2 rel per unit overlap) | within-(scene, age) Spearman |
|---|---|---|---|---|---|
| LingBot | estimated | 12528 | **0.57** | 0.69 | 0.44 |
| LingBot | commanded | 12528 | 0.07 | 0.10 | 0.00 |
| HY-World | commanded (own path) | 4600 | **0.64** | 2.17 | 0.04 |
| Matrix-Game | commanded (unverified) | 35400 | -0.07 | -0.06 | -0.06 |

- **LingBot and HY-World put more mass on past chunks that see what the current chunk sees**, at the same age. LingBot's
  relation exists only with the camera it actually generated (r 0.57 vs 0.07 with the command), so it tracks content,
  not the command. Binned (same-age deviation): LingBot -0.10 log2 at overlap < 0.4 to +0.13 at > 0.95, i.e. about
  +-8%, small next to the 4.9x of the previous chunk.
- HY-World: robust to dropping the few low-overlap keys (r 0.51 with overlap >= 0.2, 0.40 with >= 0.4; 0.45 within the
  3 recent chunks alone), but its overlap varies little at fixed age once the effects are removed (residual sd 0.05), so
  the large slope spans a narrow range. Its within-(scene, age) Spearman is only 0.04: the relation shows once the
  effect of the chunk being generated is also removed, so treat HY-World's result as less certain than LingBot's
  (where both measures agree).
- Matrix-Game: nothing, but with commanded poses that may just mean its camera doesn't follow the canonical command.

### (4) Revisits (`revisit_mass.png`, `revisit_mass.csv`, `revisit_pairs.csv`)

Per revisit pair (first view f != chunk 0, revisit r): rel on f while generating r, over the mean rel of the pair's
same-gap phase-matched control pairs (`revisit_control` in the clean run's eval.json) whose first chunk was in context.
Needs f in context: Matrix-Game all pairs, LingBot 73% (gap <= 32), HY-World 19%, and for HY-World the controls too, so
only 94 pairs, all at gaps 2-4.

| model | pairs compared | log2 ratio (all) | gaps 2-4 | 5-8 | 9-16 | 17-32 | 33-60 | Spearman with revisit - control LPIPS |
|---|---|---|---|---|---|---|---|---|
| LingBot | 1188 | +0.035 | **+0.116** | +0.081 | +0.021 | -0.008 | - | **-0.53** (within scene x gap: -0.40) |
| Matrix-Game | 1523 | -0.016 | +0.006 | -0.016 | -0.022 | -0.020 | -0.014 | +0.06 (-0.00) |
| HY-World | 94 | +0.093 | +0.093 | - | - | - | - | -0.28 (-0.55) |

- **Revisits draw mass back to the first view only at short gaps, and only a little**: LingBot +8% at gaps 2-4, +6% at
  5-8, ~0 from gap 9; camera-aligned LingBot pairs (offset < 10 deg, 96 pairs) +0.082 vs -0.002 for the rest. Matrix-Game
  (`full`, every first view in context): none at any gap, matching RQ2's finding of no revisit advantage for its
  large windows.
- Per pair, more mass on the first view goes with a closer revisit (LingBot Spearman -0.53; the most-mass quintile is
  0.12 LPIPS closer than its controls, the least-mass one +0.01). **Not causal**: a revisit frame that already looks like
  the first view would also attend to it more; both follow from similarity. It does mean mass is high where the history
  is (visibly) reused.

### (5) HY-World: mass by context role vs the ablation's causal effects (`hy_roles.png`, `hy_roles.csv`)

| role | mass (mean, scene IQR) | rel (x uniform) | ablation effect of keeping it, loops (gaps 2-4 / >= 16) |
|---|---|---|---|
| text | 0.052 (0.048-0.054) | - | not ablated |
| chunk 0 | 0.104 (0.064-0.134) | 0.85 | +0.015 / **-0.002** |
| recent 1 / 2 / 3 | 0.198 / 0.100 / 0.083 | 1.69 / 0.85 / 0.70 | -0.241 / -0.118 (all 3) |
| retrieved | 0.108 (0.092-0.127) | 0.92 | -0.014 / **-0.066** |
| self | 0.355 (0.327-0.380) | - | - |

- **Chunk 0 and the retrieved chunk get the same mass (0.10 vs 0.11) but do very different things**: dropping chunk 0
  changes nothing at gaps >= 16, dropping retrieval loses half the loop advantage (rq2.md, context ablation). The
  recent chunks get the most mass and have the largest effect, consistent; but mass alone would have rated chunk 0 as
  worth keeping as much as the retrieved chunk.
- The retrieved chunk gets slightly more mass when it is an earlier view of the place the chunk revisits (rel 1.05,
  415 chunks) than when not (0.90, 560 chunks), in line with (3).

### What it says about RQ3 and phase B

- Attention mass over history is mostly **diffuse and age-flat** beyond the last 1-2 chunks, with a modest
  content-dependent component (view overlap, short-gap revisits) in LingBot and HY-World and none measurable in
  Matrix-Game.
- **Phase B's precondition is only weakly met.** Mass does depend on content, but an oracle top-k by mass covers only
  2-8 points more of the past-chunk mass than `sink_window` at the same budget, and (5) shows mass ranks chunk 0 with
  a causally useful chunk. Together with RQ2 (no long-gap benefit from more cache in LingBot or Matrix-Game), an
  `attn_topk` vs `sink_window` comparison is unlikely to separate on revisit LPIPS; if run, use the fidelity-to-full
  metric proposed above. `view_overlap` (what HY-World's retrieval does) has the better case: overlap predicts mass in
  both models whose camera we can measure, and retrieval is what carries HY-World's long-gap advantage.

**Caveats.**
- Mass is measured with the context each run had (LingBot 1 + 32, Matrix-Game full, HY-World retrieval). Evicting
  chunks redistributes it, so the coverage numbers are not what a policy would see after eviction.
- Mass is softmax weight, not influence: it ignores value norms and what later layers do with the output.
- Sampled: 8 heads and 64 random queries per call; per-chunk numbers are noisy (the chunk-0 and age curves wiggle
  between neighbouring chunks), means over 20 scenes x 28-55 chunks are not.
- Loops only (61 chunks, a still chunk + 3 laps). LingBot overlap from 9 rotation loops; translation loops have no
  camera estimate. Matrix-Game overlap uses unverified commanded poses.
- HY-World revisits: only gaps 2-4 can be compared (long-gap controls are almost never in its context).
- Chunk-level sums; token-level structure inside a chunk (e.g. sink tokens) is not resolved.

## Phase B plan: `view_overlap` vs `sink_window` at equal budget (2026-11-11, not run)

**Question.** With the same number of retained chunks (= the same KV bytes; chunks have equal token counts),
does keeping the older chunks whose view overlaps the upcoming one keep the session closer to the full-history
session than keeping the most recent ones?

**Why this shape.** Phase A: mass beyond the last 1-2 chunks is diffuse, and an oracle top-k by mass gains only 2-8
points of coverage over `sink_window`, so `attn_topk` is dropped. View overlap predicts mass at fixed age (LingBot r 0.57
with its estimated camera, HY-World 0.64), and view-based retrieval is what gives HY-World its long-gap advantage.
RQ2: more cache gives no long-gap revisit benefit in LingBot or Matrix-Game, so revisit LPIPS can't separate the policies.
The outcome is instead **fidelity to the full-history session**: same workload, seed and noise, so any difference
comes from the retained context.

### Design

| | LingBot | Matrix-Game |
|---|---|---|
| reference ("full history") | `sink_window` 1+32 (`full` OOMs at chunk 38) | `full` (all 61 chunks fit) |
| `sink_window` baselines | 1+2, 1+4, 1+8, 1+16 from `rq2_sweep` (reused, seed 0) | same |
| new runs | `view_overlap` at 3 budgets + `random` control at budget 9 | same |

| budget (chunks kept) | `sink_window` | `view_overlap` (sink + window + k) | LingBot peak (rq2) |
|---|---|---|---|
| 5 | 1+4 | 1+2+2 | 64 GiB |
| 9 | 1+8 | 1+4+4 (and `random` 1+4+4) | 78 GiB |
| 17 | 1+16 | 1+8+8 | 105 GiB |

- **`view_overlap(sink, window, k)`**: keeps the same sinks and window as `sink_window`, plus the k older cached chunks
  whose end pose has the highest FOV overlap with the upcoming chunk's end pose. Overlap is phase A's port of upstream
  HY-World's `calculate_fov_overlap_similarity` (90 x 60 deg, 20k seeded points). Ties go to the more recent chunk.
  It re-selects before every chunk.
- **Pose source: the commanded path** (`workload.poses`). That is what a deployed system would have, and it is the same for
  both models. For LingBot this is a weak signal (commanded overlap vs mass: r 0.07), so the LingBot arm tests
  commanded-pose retention, not the best possible view signal. A tracked-pose variant is in stage 2.
- **`random` control** (`rank: random`, same slots, k older chunks drawn with the session seed): this tells "the right old
  chunks" apart from "any old chunks instead of recent ones". If `view_overlap` beats `sink_window` but not `random`,
  the gain is from keeping old chunks at all, not from choosing them by view.
- **Eviction is irreversible** (as in the adapters now). A chunk dropped because it doesn't match the current view can't
  come back when the loop returns to it. Stage 0b measures how much this costs, and stage 2 adds re-admission if it matters.
- Workloads: the 20 `rq2_loops` (61 chunks, 3 laps). Seed 0 for every policy, since scenes are the replicates (n = 20).
  Also one seed-1 reference run per scene, which gives the ceiling below.

### Outcome metric: fidelity

- **F(c)** = LPIPS (alex) between chunk c's last frame (`keyframes/chunk<c>.png`, lossless, saved for all 61 chunks on
  loops) and the reference run's, same model, workload and seed. Also record PSNR.
- **Floor F0**: same-seed rerun. It is 0 for LingBot (bit-exact). For Matrix-Game it is decode noise: phase A `full` vs
  `rq2_sweep` `full`, already on disk.
- **Ceiling F1**: reference seed 1 vs seed 0, per chunk, i.e. a completely independent session. Report F both raw and
  normalized, (F - F0) / (F1 - F0).
- A policy with budget B matches the reference up to chunk B, so the summary is the mean F over chunks B+1..60, per scene.
  The LingBot reference itself evicts from chunk 34 on.
- **Headline**: paired Δ = F(`view_overlap`) - F(`sink_window`) at each budget, mean over the 20 scenes with a bootstrap 95%
  CI and sign count. Also the **equivalent `sink_window` budget**: where `view_overlap`'s F falls on `sink_window`'s
  F-vs-budget curve (e.g. "`view_overlap` at 9 = `sink_window` at 13" means 4 chunks, 15 GB in LingBot, saved).
- **Decision rule (fixed before running)**: `view_overlap` beats `sink_window` at a budget if Δ < 0 with the CI excluding 0,
  and it counts as a view effect only if it also beats `random` at budget 9.
- Secondary: per-chunk F curves (divergence onset), `revisit_minus_control` from the same clean runs, and cost
  (`kv_bytes`, peak memory, chunk time incl. `select`).

### Stage 0: gates, no GPU (login node / eval env)

- **0a. Does fidelity separate budgets at all?** Score the existing `rq2_sweep` loop runs with the new `fidelity` scorer:
  `sink_window` 1+{2,4,8,16} against the reference, for both models. *Gate*: F has to fall with budget, with paired CIs
  separating at least 1+4 / 1+8 / 1+16, and stay clear of the floor. If F is flat across budgets (like revisit LPIPS was),
  retained content can't show up either. In that case stop and report it as the RQ3 answer. Also check whether every budget
  hits the same plateau by some chunk. If so, use the chunks before it.
- **0b. Do the selections differ?** Run `view_overlap.select` offline on the commanded poses of all 20 loops and report:
  - how often its k older chunks differ from what `sink_window` keeps at the same budget;
  - the mean overlap of each kept set with the upcoming view;
  - **irreversible vs re-admit**: how often the best chunk from all of history was already evicted;
  - the phase-A mass coverage of each selection. Matrix-Game `full` covers every chunk; LingBot only its 1+32 context,
    so its numbers are approximate. This places `view_overlap` between sink+recent and the oracle top-k.
  - LingBot, 9 rotation loops: agreement between the selections from commanded and estimated poses.

  *Gate*: `view_overlap` has to pick different chunks from `sink_window` in a substantial share of steady-state steps.

### Stage 1: GPU runs (`configs/experiments/rq3_retention.yaml`, clean)

| set | runs | est. B200 hours |
|---|---|---|
| LingBot `view_overlap` x 3 budgets + `random` @9 | 80 | ~7 (3-5 min each) |
| Matrix-Game, same | 80 | ~4 (incl. VAE autotune per process) |
| seed-1 references (LingBot 1+32, Matrix-Game `full`) | 40 | ~4 |
| regression: `sink_window` 1+8, 2 scenes per model | 4 | <0.5 |

Total ~15 GPU-hours. The regression runs must reproduce the `rq2_sweep` keyframes: byte-identical for LingBot, within
decode tolerance for Matrix-Game. That shows the runner and policy changes didn't change anything.

### Stage 2: only if stage 0b or 1 calls for it

- **Re-admission** (if 0b shows the irreversible policy often wants chunks it already dropped). Evicted K/V goes to pinned
  host memory instead of being freed, and `apply_policy` restores what `keep` names (new timed phase `kv_swap`, new
  `ModelAdapter.offloaded_chunks()`, runner passes cached + offloaded to `select`). GPU budget stays the same. Host memory
  is up to ~230 GB for LingBot (61 x 3.8 GB, needs `--mem` ~300G) and 38 GB for Matrix-Game. This is HY-World's design
  (retrieve from all history), and the swap cost is a systems result in its own right.
- **Tracked poses for LingBot** (if commanded-pose `view_overlap` ≈ `random` there, as r 0.07 predicts). Feed each
  chunk's last frame back to the policy (`policy.observe`) and track rotation online with `eval/camera.py`'s tracker.
  Upcoming pose = tracked current pose + commanded delta. Only on the 9 rotation loops; needs OpenCV in `wm-lingbot-b200`.

### Code changes for stages 0-1

1. Move `sphere_points` / `fov_overlap` / `overlap_matrix` from `analysis/rq3_attention.py` into `wmh/workloads/overlap.py`
   (numpy only). Analysis imports them; phase A's `mass_overlap.csv` / `retrieval_check.csv` must reproduce.
2. `CachePolicy.reset(workload, seed)` hook (default no-op), called by the runner after `adapter.reset`, so a policy can see the
   upcoming chunk's commanded pose.
3. Runner: record the kept chunk indices for evicting policies too (`extra.ctx_chunks`, today only for HY-World).
4. `ViewOverlapPolicy(sink, window, k, rank="overlap"|"random", fov=(90, 60))`. Tests: k = 0 equals `sink_window`; a
   synthetic turn loop keeps the earlier same-yaw chunk; `random` is reproducible per seed; no torch import.
5. `wmh/eval/fidelity.py` + `evaluate.py --scorers fidelity --ref-root runs/rq2_sweep`, with the reference policy per model
   (`lingbot: sink_window-sink1-window32`, `matrixgame: full`). Writes `eval.json["fidelity"]` = {ref run, per-chunk LPIPS, PSNR}.
6. `analysis/rq3_retention.py` + `configs/figures.yaml` entry: F vs chunk per policy and budget, paired Δ per budget,
   equivalent budget, fidelity vs peak memory with the `sink_window` curve.

### Caveats

- Fidelity rewards matching the reference, its errors included. It measures how much of full-history behaviour a budget
  keeps, not quality. Since full history gives no long-gap revisit benefit in either model (RQ2), "more faithful" need not
  mean "better" anywhere a user would see.
- Sessions diverge chaotically. A small context change can give a different video, so F may saturate; hence the ceiling,
  the per-chunk curves and gate 0a.
- The LingBot reference is 1+32, not `full`. Matrix-Game's camera isn't verified, so its commanded overlap may not match
  what it generates.
- Loops only (3 laps, 61 chunks), commanded poses, chunk-level selection.

**Out of scope.** `attn_topk` (see above; it would also need capture in clean runs). HY-World: it has no full-history
reference (trained with a 5-chunk context), and its native context is already view-based. An equal-budget HY-World test
(retrieved chunk vs a 4th recent chunk, scored on revisit LPIPS, the one model where that separates) would need the adapter
to choose from all past chunks. It is a separate follow-up.

## Phase B stage 0: gates (2026-11-11)

Code (all CPU-tested, `pytest` 69 passed): `wmh/workloads/overlap.py` (FOV overlap, moved out of
`analysis/rq3_attention.py`; phase A's CSVs reproduce byte for byte); `ViewOverlapPolicy` (`rank: overlap | random`);
`CachePolicy.reset(workload, seed)`, called by the runner; the runner records the kept chunks (`extra.ctx_chunks`) for
every evicting policy; `fidelity` scorer (`wmh/eval/fidelity.py`, `evaluate.py --scorers fidelity [--ref-root --ref-policy
--ref-seed --include-instrumented]`, `load.py: load_fidelity`, kept out of `load_evals`); `analysis/rq3_selection.py`
(gate 0b) and `analysis/rq3_retention.py` (fidelity, gate 0a now, stage 1 later), both in `configs/figures.yaml`.

### Gate 0a: does fidelity separate budgets? (`figures/rq3_retention/`)

All 350 `rq2_sweep` runs and the 60 phase A replays scored with `fidelity` (job 22857048, B200, `wm-eval`, 34 min).
Reference: LingBot `sink_window` 1+32, Matrix-Game `full`, same workload and seed. Loops only, 20 scenes.

- **Floor is nil.** Phase A capture replays vs their clean twins: LingBot identical in every chunk; Matrix-Game LPIPS < 1e-4,
  PSNR >= 63 dB (the VAE decode noise between processes, rq3 phase A runs).
- **Every budget leaves the reference at its first eviction**: onset (first chunk with LPIPS > 0.02) = B+1 in all 20 scenes,
  at every budget, both models (LPIPS 0.01-0.12 in that chunk). Any change to the context changes the frames right away,
  and the difference then grows over ~10-20 chunks to a plateau of ~0.55-0.7 (no ceiling run yet, so how close that
  plateau is to an unrelated session is open).
- Mean LPIPS over chunks 18-60 (scene mean, 95% CI) by past chunks kept:

  | model | 3 | 5 | 9 | 17 | 33 |
  |---|---|---|---|---|---|
  | LingBot | 0.647 | 0.626 | 0.611 | 0.495 | (ref) |
  | Matrix-Game | 0.656 | 0.606 | 0.511 | 0.373 | 0.084 |

  Neighbouring budgets separate (paired CIs exclude 0), but part of that is timing: a larger budget starts diverging
  later, inside the 18-60 window. At equal budget `view_overlap` and `sink_window` start evicting at the same chunk, so
  the phase B comparison is timing-matched; the right yardstick is how much budget changes the curve *after* divergence.
- **After divergence** (late chunks 45-60, paired over scenes, larger budget closer in n/20):

  | model | 3 vs 5 | 5 vs 9 | 9 vs 17 | 17 vs 33 |
  |---|---|---|---|---|
  | LingBot | +0.023 [0.012, 0.035], 16 | **+0.007 [-0.002, 0.014], 14** | +0.055 [0.039, 0.071], 20 | - |
  | Matrix-Game | +0.042 [0.006, 0.072], 16 | +0.053 [0.015, 0.095], 15 | +0.048 [-0.002, 0.091], 15 | +0.331, 20 |

  At a fixed lag after the first eviction the Matrix-Game curves stay apart (lag 10: 0.66 / 0.63 / 0.43 / 0.28 / 0.11 for
  3 / 5 / 9 / 17 / 33), LingBot's for 3-9 do not (0.56 / 0.55 / 0.56; 17: 0.46).

**Verdict.** Passes for Matrix-Game: the metric has range at every phase B budget (~0.05 LPIPS per doubling, late). Weak for
LingBot: budgets 5 and 9 end up equally far from the reference, so a policy change at those budgets, smaller than a doubling,
is unlikely to register; only budget 17 has room.

### Gate 0b: do the selections differ? (`figures/rq3_selection/`)

`analysis/rq3_selection.py`: the real policies run chunk by chunk on the commanded poses of the 20 loops; kept sets scored
with phase A's attention mass (with full context: LingBot chunks <= 33, Matrix-Game all). *readmit* = the same choice made from
all of history each chunk (stage 2); *random* = mean of 10 seeds. Scene means:

| model | B | mass kept: sink_window / view_overlap / readmit / random / oracle | view_overlap picks not in sink_window | readmit picks already evicted |
|---|---|---|---|---|---|
| LingBot | 5 | 0.465 / 0.465 / 0.454 / 0.462 / 0.484 | 22% | 80% |
| LingBot | 9 | 0.584 / 0.586 / 0.573 / 0.583 / 0.619 | 42% | 78% |
| LingBot | 17 | 0.772 / 0.754 / 0.749 / 0.758 / 0.802 | 64% | 60% |
| Matrix-Game | 5 | 0.270 / 0.271 / 0.263 / 0.272 / 0.321 | 22% | 80% |
| Matrix-Game | 9 | 0.381 / 0.377 / 0.357 / 0.378 / 0.441 | 42% | 78% |
| Matrix-Game | 17 | 0.557 / 0.525 / 0.515 / 0.540 / 0.614 | 64% | 60% |

- **The selections differ** (22-64% of the k view picks are chunks `sink_window` drops): the gate as written passes.
- **Irreversible eviction loses most of the best views**: 60-80% of the chunks that overlap the upcoming view most were already
  evicted. Mean overlap of the k picks with the upcoming view: `view_overlap` 0.60-0.64, readmit 0.84-0.93, `sink_window`'s
  k oldest recent chunks 0.49-0.60, random 0.50-0.55 (same poses in both models).
- **Choosing by commanded view keeps no more attention mass than recency**: `view_overlap` within 1 point of `sink_window` at 5
  and 9 and 2-3 points below at 17; readmit 1-4 points below; random about the same as `sink_window`. The oracle's +2-8 is the
  most any choice could gain (phase A).
- **LingBot's commanded poses pick other chunks than its actual camera would** (9 rotation loops, readmit picks, estimated
  poses from the camera scorer on the clean 1+32 run): Jaccard 0.16 / 0.19 / 0.31 at B = 5 / 9 / 17; scored on the estimated
  camera, the commanded picks overlap the upcoming view 0.63 / 0.53 / 0.45 vs 0.86 / 0.78 / 0.66 for the estimated picks.

**What it means for stage 1.** Matrix-Game is where fidelity has range; LingBot only at budget 17, and with commanded poses that
don't match its camera. Mass predicts no gain for irreversible `view_overlap` in either model (mass is a proxy: it says which
keys get softmax weight under full context, not what keeping them does to the output). Cheapest decisive next run: Matrix-Game,
`view_overlap` and `random` at budget 9 (and 17), 20 loops, ~2 B200 hours, no new code. Re-admission (stage 2) only if that
shows any view effect.

## Phase B stage 1: Matrix-Game pilot (B200, 2026-11-12)

**Runs.** `configs/experiments/rq3_retention.yaml`: Matrix-Game, the 20 `rq2_loops`, seed 0, clean. `view_overlap` 1+4+4 and
1+8+8 (budgets 9 and 17), each with `rank: overlap` and `rank: random` (80 runs), plus `sink_window` 1+8 on `rq2_loop_5` and
`rq2_loop_72` as a regression check against `rq2_sweep` (a policy entry can now carry `workloads: [..]`, left out of the tag).
The `sink_window` budgets and the `full` reference come from `rq2_sweep`. All 82 complete, 61 chunks each. Generation:
1.4 B200-hours in total, as 4 single-process shards (`run.py --shard I/4`, jobs 22918701-04, 17-19 min each) plus 2 early array
tasks (22917779_0/1). Run as one process per run, each run takes 6.7 min: 4.7 min of that is the cold VAE `max-autotune`
compile in chunks 0-1, and generation itself is ~25 s (59 x 0.38 s). Scored with `evaluate.py --scorers fidelity --ref-root
runs/rq2_sweep` (job 22918706, 2.6 min); `figures/rq3_retention/` rebuilt with `baseline_runs: runs/rq2_sweep`, `late_from: 45`.

**Regression passes.** Both `sink_window` 1+8 repeats match their `rq2_sweep` copies within decode noise in all 61 chunks:
LPIPS < 1e-4, PSNR >= 64.6 dB (`fidelity_regression.csv`; the decode floor is LPIPS < 1e-4, PSNR >= 63 dB). The runner,
policy and `--shard` changes since rq2 change nothing.

**Cost is the same at equal budget.** KV bytes at chunk 60 6.04 / 10.88 GiB, peak 17.4-17.6 / 22.2-22.3 GiB, median chunk time
376-380 / 499-507 ms at budget 9 / 17 for all three policies; `select` (FOV overlap over <= 60 chunks) doesn't show.

**Results** (LPIPS to the `full` session, mean over 20 scenes; Δ = policy - `sink_window` at the same budget, paired, bootstrap
95% CI, scenes where the policy is closer; equivalent budget = where the policy's mean falls on the `sink_window` curve,
log-interpolated; `fidelity_summary.csv`, `fidelity_pairs.csv`):

| budget | chunks | `sink_window` | `view_overlap` | `random` | Δ `view_overlap` | Δ `random` | `view_overlap` - `random` |
|---|---|---|---|---|---|---|---|
| 9 | **45-60** | 0.561 | 0.541 (eq. 11.8) | 0.533 (eq. 13.2) | **-0.020 [-0.035, -0.006], 14/20** | -0.029 [-0.048, -0.010], 15/20 | **+0.008 [-0.002, 0.019], 9/20** |
| 17 | **45-60** | 0.514 | 0.340 (eq. 24.1) | 0.392 (eq. 21.7) | **-0.174 [-0.210, -0.140], 20/20** | -0.122 [-0.157, -0.092], 20/20 | **-0.052 [-0.081, -0.021], 14/20** |
| 9 | 18-60 | 0.511 | 0.486 | 0.490 | -0.025 [-0.040, -0.009], 14/20 | -0.021 [-0.035, -0.007], 14/20 | -0.004 [-0.012, 0.004], 10/20 |
| 17 | 18-60 | 0.373 | 0.268 | 0.282 | -0.105 [-0.126, -0.086], 20/20 | -0.091 [-0.111, -0.073], 20/20 | -0.014 [-0.033, 0.007], 12/20 |

For scale: one `sink_window` doubling is worth 0.053 (5 vs 9) and 0.048 (9 vs 17) in chunks 45-60.

**Decision rule** (judged on chunks 45-60):
- **Budget 9: `view_overlap` beats `sink_window`** (CI excludes 0), **but not `random`**, so by the rule fixed in the plan
  (a view effect needs a win over `random` at budget 9) **there is no view effect**. What helps at 9 is keeping some older
  chunks instead of the most recent ones, whichever ones. The gain is ~40% of a doubling.
- **Budget 17** (its `random` arm was added for this pilot; the plan only had `random` at 9): `view_overlap` beats `sink_window`
  in all 20 scenes by 0.174, 3.6x the 9 → 17 doubling (roughly `sink_window` at 24), **and beats `random`** by 0.052, about one
  doubling. So there is a view effect at 17, but only at that budget, and only in lap 3: over chunks 18-60 the
  `view_overlap` - `random` CI includes 0. The per-chunk Δ (`fidelity.png`, bottom row) shows the two curves separating at
  chunk ~45.
- *Revised in [stage 5](#phase-b-stage-5-budget-17-with-per-scene-draws-matrix-game-b200-2026-11-14): this `random` arm is one
  chunk schedule shared by all scenes (a favourable one). Against per-scene draws `view_overlap` wins by 0.096 [0.066, 0.128],
  20/20, but its edge is reach (keeping old chunks alive), not the view match: with re-admission it gains nothing and random wins.*
- Even at 17, most of the gain is not from choosing by view. Any 8 older chunks instead of the 8 most recent ones gives -0.122;
  choosing them by commanded view adds -0.052 on top.

**Why the budgets differ: what the k slots end up holding** (chunks 45-60, `extra.ctx_chunks`):

| policy | median age of the k extra chunks | chunk c-20 kept (same commanded view, previous lap) | any of c-22..c-18 | c-40 kept |
|---|---|---|---|---|
| `view_overlap` 9 | 9 | 0% | 0% | 0% |
| `random` 9 | 8 | 0% | 6% | 0% |
| `view_overlap` 17 | 24 | 23% | 60% | 12% |
| `random` 17 | 16 | 38% | 94% | 0% |

- At budget 9 no policy holds anything from the previous lap by lap 3. With 4 slots and irreversible eviction, an old chunk
  survives only while it keeps out-ranking newer candidates, and every chunk that drops out of the window is a new candidate.
  So the k slots end up holding chunks just past the window (median age 8-9): in effect a longer window with gaps, which is
  why `view_overlap` ≈ `random` there. This is what gate 0b predicted (78% of the best views already evicted at 9).
- At budget 17 both policies reach back about a lap. `random` actually holds a near-previous-lap chunk more often (94% vs 60%),
  yet `view_overlap` ends closer to the reference. It keeps a wider spread of older chunks, including lap 1 (c-40, 12%;
  `random` never). So its edge isn't simply "the chunk exactly one lap back". Which retained chunks matter would need a
  per-chunk ablation, and isn't settled here.

**What it means.**
- For Matrix-Game on loops, **at equal KV bytes, keeping older chunks beats keeping the most recent ones**, by more than a
  budget doubling at 17 (0.12-0.17 LPIPS; `view_overlap` at 17 ≈ `sink_window` at ~24, i.e. ~7 chunks ≈ 4.2 GiB of KV
  saved). Phase A's mass analysis predicted no gain (`view_overlap` kept 2-3 points *less* mass than `sink_window` at 17). Mass
  under full context is a poor guide to what retention does to the output.
- Choosing by commanded view helps only when the budget is large enough for old chunks to survive (17, not 9). The direct
  test of the irreversibility explanation is re-admission (stage 2), i.e. choosing from all of history at budget 9. The
  pilot now meets the plan's condition for running it ("only if that shows any view effect": it does, at 17).
- Caveats: fidelity is closeness to the full-history session, not quality (see the plan's caveats); the 17 vs 33 stretch of
  the `sink_window` curve has no points in between, so equivalent budgets above 17 are rough; Matrix-Game's camera isn't
  verified against its commanded path; one seed, loops only; no seed-1 ceiling yet (the late plateau, ~0.55-0.65 at small
  budgets, may be close to an unrelated session's distance, which would compress differences at 9 more than at 17).

## Phase B stage 2: re-admission, Matrix-Game budget 9 (B200, 2026-11-12)

**Question.** The pilot found no view effect at budget 9. With 4 slots and irreversible eviction, the k slots end up holding
chunks just past the window, and gate 0b had 78% of the best views already evicted. If a policy can choose from all of
history (evicted chunks in host memory), does choosing by commanded view beat choosing at random, at the same GPU budget?

**Mechanism** (`readmit: true` on any external policy; Matrix-Game adapter only):
- The runner calls `adapter.enable_offload()` after `reset`, passes cached + offloaded chunks to `select`, and times
  `apply_policy` as phase `kv_swap` (in clean runs too: two CUDA events, no extra sync). Trace: `extra.readmitted` (chunks
  restored before this one), `extra.host_kv_bytes`, `extra.host_rss_bytes`.
- `_KVCache` copies a chunk's self-attn + mouse + keyboard K/V to host the first time it is evicted. Committed K/V never
  changes, so later evictions just drop it. `restore` puts offloaded chunks back into their session-order slot, so the GPU
  layout depends only on the kept set. The GPU cache never holds more than `keep`. Copies are synchronous on the compute
  stream, with no prefetch or overlap, so `kv_swap` is the unhidden cost.
- Host memory: one 619 MiB slot per session chunk, plain pageable memory page-locked with `cudaHostRegister`, 61 slots =
  36.9 GiB, registered once per process (11.4 s, outside the timed chunks) and reused by later sessions. torch's pinned
  allocator would round each slot to 1 GiB.
- Tests: `tests/test_runner.py` (candidates, restore, trace fields; fake adapter), `tests/test_kv_swap_matrixgame.py`
  (GPU: evict/restore sequences leave every slot of every stream byte-identical to the original chunk; the pool is
  page-locked and exact), passed on B200 before each shard ran.

**Runs.** `rq3_retention.yaml` gains `view_overlap` 1+4+4 with `readmit: true`, `rank: overlap` and `random` (40 runs: the
20 loops, seed 0, clean), plus `sink_window` 1+8 `readmit` on `rq2_loop_5` / `rq2_loop_72` as a regression. `sink_window`
selects the same chunks with or without re-admission (sink and window are always resident), so these runs must reproduce
`rq2_sweep` through the offload path. 4 shards (`run.py --shard I/4`, jobs 22925780-83, 15-16 min each, 10-11 runs per
shard); scored with `evaluate.py --scorers fidelity --ref-root runs/rq2_sweep`, and the regression runs also against
`rq2_sweep` `sink_window-sink1-window8` (job 22925784, 2.3 min). `figures/rq3_retention/` rebuilt (`make_figures.py
--only rq3_retention --force`); new `retention_slots.csv` (what the k slots hold) and `retention_cost.csv`.

**Regression passes.** Both `sink_window` 1+8 `readmit` runs match `rq2_sweep` in all 61 chunks: LPIPS < 1e-4, PSNR >= 64.6 dB
(the decode floor; `fidelity_regression.csv`). The offload path changes nothing on the GPU side.

**Results** (LPIPS to the `full` session, chunks 45-60, mean over 20 scenes; paired Δ with bootstrap 95% CI and scenes where `a`
is closer; `fidelity_summary.csv`, `fidelity_pairs.csv`). Stage 1 numbers repeated for comparison:

| budget 9 | LPIPS | eq. `sink_window` budget | Δ vs `sink_window` 9 |
|---|---|---|---|
| `sink_window` 1+8 | 0.561 | 9 | |
| `view_overlap` (irreversible, pilot) | 0.541 | 11.8 | -0.020 [-0.035, -0.006], 14/20 |
| `random` (irreversible, pilot) | 0.533 | 13.2 | -0.029 [-0.048, -0.010], 15/20 |
| **`view_overlap` readmit** | **0.452** | **19.2** | **-0.109 [-0.147, -0.073], 18/20** |
| **`random` readmit** | **0.427** | **20.2** | **-0.134 [-0.160, -0.108], 20/20** |

| comparison (chunks 45-60) | Δ | scenes `a` closer |
|---|---|---|
| `view_overlap` readmit - `view_overlap` | -0.089 [-0.120, -0.059] | 18/20 |
| `random` readmit - `random` | -0.105 [-0.135, -0.076] | 19/20 |
| `view_overlap` readmit - `random` readmit | **+0.025 [+0.001, +0.052]** | 6/20 |
| (chunks 18-60) `view_overlap` readmit - `random` readmit | +0.015 [-0.005, +0.039] | 10/20 |

- **Re-admission is a large gain at the same GPU budget.** Choosing the 4 extra chunks from all of history instead of from what
  is still cached moves budget 9 to about `sink_window` at 19-20, i.e. it beats a doubling of the GPU cache (9 → 17: 0.048).
  It does not reach irreversible `view_overlap` at 17 (0.340): 8 extra resident chunks still beat 4 re-admitted ones. The per-chunk Δ (`fidelity.png`, bottom row, ink) leaves the irreversible curves during lap 2
  (chunk ~22), as soon as lap-1 chunks become worth retrieving.
- *(Stage 4: the "slightly worse" part is within draw-to-draw noise of `random`; a second draw ties with `view_overlap`.)*
- **Still no view effect: by the pre-set rule, choosing by commanded view does not beat random. Here it is slightly worse**
  (+0.025, CI just above 0, random closer in 14/20 scenes in the decision window; CI includes 0 over chunks 18-60). Irreversibility
  was the reason `view_overlap` and `random` tied at 9, but removing it doesn't make view choice win.

**What the k slots hold** (chunks 45-60, `retention_slots.csv`):

| policy (budget 9) | median age of the k chunks | keeps c-20 | any of c-22..c-18 | keeps c-40 | restored per chunk |
|---|---|---|---|---|---|
| `view_overlap` (pilot) | 9 | 0% | 0% | 0% | - |
| `random` (pilot) | 8.5 | 0% | 6% | 0% | - |
| `view_overlap` readmit | 22 | 95% | 96% | 95% | 3.6 |
| `random` readmit | 29.5 | 6% | 31% | 6% | 3.7 |

`view_overlap` readmit does what it is meant to: almost always the chunks at the same commanded pose one and two laps back (e.g.
before chunk 59: 19, 21, 39, 41). `random` readmit keeps a spread over all of history. The spread wins. This is the same pattern
as at 17 in the pilot, where `view_overlap` won over `random` while holding the exact previous-lap chunk *less* often and reaching
further back. Together: what keeps Matrix-Game close to its full-history session is how much of the session the context
covers, not whether it holds the matching view. That fits phase A (mass beyond the last 1-2 chunks is diffuse and doesn't track
commanded overlap in Matrix-Game) and RQ2 (no long-gap revisit advantage at any budget).

**Cost** (`retention_cost.csv`, chunks 2-60; chunk 0-1 hold the VAE compile):

| policy (budget 9) | KV at chunk 60 | peak GPU | median chunk | median `kv_swap` (p95) | `kv_swap` / chunk | host K/V at chunk 60 | process RSS |
|---|---|---|---|---|---|---|---|
| irreversible (`sink_window` / `view_overlap` / `random`) | 6.04 GiB | 17.4 GiB | 376-380 ms | - | - | 0 | - |
| `sink_window` readmit (offload only) | 6.04 GiB | 17.4 GiB | 387 ms | 17.8 (19.1) ms | 4.6% | 33.2 GiB* | 43.8 GiB |
| `view_overlap` readmit | 6.04 GiB | 17.4 GiB | 416 ms | 45.8 (70.5) ms | 11% | 33.2 GiB | 43.8 GiB |
| `random` readmit | 6.04 GiB | 17.4 GiB | 438 ms | 59.6 (82.1) ms | 14% | 33.2 GiB | 43.8 GiB |

\* every chunk that ever left the GPU cache, 55 x 619 MiB; the 36.9 GiB pool is registered up front, so RSS is flat over the session.
- GPU memory is unchanged: re-admission costs host memory and PCIe time, not KV bytes.
- One chunk (619 MiB, all three caches) offloads in 17.8 ms (36 GB/s D2H, measured directly in the `sink_window` runs: one new
  eviction per chunk, no restores). A least-squares split of `kv_swap` over offloaded / restored chunks gives ~13-14 ms per
  restore (46-49 GB/s H2D). `view_overlap` restores 1.8 chunks per step, `random` 2.7, so swap time follows how much the
  selection churns (`random` redraws every step).
- Chunk time +10% / +16% (+38 / +62 ms, ~0.25 s per lap). The copies run synchronously on the compute stream, so this is an upper
  bound. A selection known before the chunk (both of these: poses are commanded) could prefetch on a side stream while the
  previous chunk decodes. 2 of ~2,400 chunks had a one-off `kv_swap` stall of 0.8 s (no pattern: chunk 31 and 51, 1 and 4 restores).
- Host memory scales with session length (619 MiB per chunk for Matrix-Game, 37 GiB for 61 chunks). For LingBot (3.8 GB per
  chunk) the same design needs ~230 GB of host RAM for 61 chunks, i.e. a 300 GB job; at its 16x larger chunks each restore would
  take ~80 ms at these rates.

**What it means.**
- For Matrix-Game on loops, **retrieval from all of history is worth ~2x the GPU cache** at budget 9 (fidelity of `sink_window` at
  ~20 for the KV bytes of 9), for 37 GiB of host memory and +10-16% chunk time.
- **The gain doesn't depend on choosing by view.** Random retrieval is as good or slightly better; matching the commanded view
  concentrates the slots on two past positions and loses coverage. So the RQ3 answer for Matrix-Game: **reach (how far back and
  how widely the retained context spans) matters; view-based selection adds nothing at 9 and ~one doubling at 17**.
- Caveats as in the pilot: fidelity is closeness to the full-history session, not quality; commanded poses, unverified against
  Matrix-Game's camera (a tracked-pose `view_overlap` could rank differently); one seed, loops only; no seed-1 ceiling yet, and
  the late plateau may compress differences.
- Next candidates: a coverage-based policy (e.g. evenly spaced or stratified by age) at 9 to test "spread beats match" directly;
  `random` readmit at 17; the seed-1 ceiling.

## Phase B stage 3: coverage policies and the seed-1 ceiling, Matrix-Game budget 9 (B200, 2026-11-13)

**Question.** Stage 2 found `random` readmit as good as or better than `view_overlap` readmit. Its k slots spread over all of
history (median age 29.5); `view_overlap`'s sit on the two positions one and two laps back. Is a guaranteed spread over history
what keeps Matrix-Game close to its full-history session, and does it beat a random one? Separately: how far is an unrelated
session (the ceiling the plan asked for), i.e. how much of the late LPIPS range is left above budget 9?

**Policy** (`wmh/policies/coverage.py`, `coverage(sink, window, k, spread)`): the same sink + window slots as `sink_window` /
`view_overlap` (shared helper `sink_window_slots`), plus k older chunks. The older candidates (oldest first; with `readmit`,
every past chunk outside sink and window) are split into k contiguous strata of equal size, and one chunk is kept per stratum:
- `spread: even`: the middle chunk of each stratum (deterministic, evenly spaced over history);
- `spread: stratified`: a uniformly random chunk of each stratum (seeded by the session seed, redrawn every step).

`random` (stage 2) is the unstratified draw, so `random` → `stratified` → `even` separates "a guaranteed spread" from
"randomness". With k = 0 it is `sink_window` (test). Without `readmit` the strata cover only what is still cached, so it is
only run with re-admission.

**Runs.** `rq3_retention.yaml` gains `coverage` 1+4+4 `readmit: true`, `spread: [even, stratified]` (40 runs: 20 loops, seed 0,
clean) and `full` with `seeds: [1]` on the 20 loops (the ceiling; a policy entry can now carry its own `seeds`, kept out of
the tag like `workloads`). 6 shards of 10 (`run.py --filter policy=A --filter policy=B ... --shard I/6`; a repeated filter key
now means any of its values, so the split doesn't depend on which runs are already DONE), jobs 22958569-74, each after
`tests/test_kv_swap_matrixgame.py`; scored by job 22958575 (`evaluate.py --scorers fidelity --ref-root runs/rq2_sweep`, then the
same with `--ref-seed 0` for the seed-1 runs). `analysis/rq3_retention.py`: kinds `even` / `stratified` (+ " readmit"),
paired with `sink_window`, `random` and `view_overlap` at the same budget and re-admission setting; `fidelity_ceiling.csv` and
`norm_mean` = (F - floor) / (ceiling - floor) in `fidelity_summary.csv`; `dist_to_kept_mean` in `retention_slots.csv` (mean
over past chunks of the distance to the nearest kept chunk); `fidelity.png` gains the ceiling (rows 1-2) and a fourth row,
re-admission kinds minus `random` readmit per chunk.

**Decision rule (fixed before the runs; chunks 45-60, paired over the 20 scenes, bootstrap 95% CI):**
- "Spread, not view match" holds if both coverage arms beat `view_overlap` readmit (Δ < 0, CI excludes 0) and neither is worse
  than `random` readmit (CI not above 0).
- "A guaranteed spread beats a random one" if `even` or `stratified` readmit beats `random` readmit (CI excludes 0).
- Otherwise: the slots' spread doesn't explain stage 2, and `random`'s edge over `view_overlap` comes from something else
  (e.g. churn, i.e. drawing a fresh set each step).

All 60 runs complete (61 chunks each); 6 shards of 12.6-16.5 min (~1.4 B200-hours), scoring 2.2 min. `figures/rq3_retention/`
rebuilt (`make_figures.py`; `style.finish` now caps the header space in inches, so the tall figure has no gap under the legend,
and every other figure re-rendered byte-identical).

**The "ceiling" is not a ceiling** (`fidelity_ceiling.csv`, dashed line in `fidelity.png` rows 1-2). Matrix-Game `full` seed 1
vs seed 0: LPIPS 0.04 at chunk 0 (different noise from the first chunk, PSNR <= 32.6 dB), up to ~0.38-0.40 at chunks 10-20,
then *down* to 0.29 at chunk 60. Mean 0.297 [0.228, 0.358] over chunks 45-60 (0.314 over 18-60); per scene 0.02-0.51, < 0.06 in
3 scenes (`rq2_loop_72`, `_87`, `_91`). A re-roll of the noise **with full history** stays closer to the reference than
`sink_window` 1+8 **with the same noise** in 19/20 scenes, and closer than every policy at budget <= 17 on average:

| chunks 45-60 | `sink_window` 3 / 5 / 9 / 17 / 33 | budget 17: `view_overlap` / `random` | budget 9 readmit: `random` / `view_overlap` / `even` / `stratified` |
|---|---|---|---|
| LPIPS | 0.655 / 0.614 / 0.561 / 0.514 / 0.182 | 0.340 / 0.392 | 0.427 / 0.452 / 0.466 / 0.483 |
| ÷ seed spread (`norm_mean`) | 2.20 / 2.06 / 1.89 / 1.73 / 0.61 | 1.14 / 1.32 | 1.44 / 1.52 / 1.57 / 1.62 |

- With full history, two seeds of the same session (same image, same actions) stay ~0.3 apart and converge a little over the laps,
  consistent with the history anchoring them to the scene. A truncated context does more than perturb the session: it drifts to
  frames that full history would not produce under *any* noise. Only `sink_window` 1+32 (0.18) is within the seed spread.
- So the late plateau (~0.55-0.65) is not "as far as an unrelated session", and the earlier caveat that a ceiling might compress
  differences at small budgets doesn't apply: there is room above the seed spread at every budget <= 17.
- `norm_mean` is therefore read as the distance in units of seed spread (1 = as far as a full-history re-roll), not as a fraction
  of the way to an unrelated session. As a quality yardstick: no policy at budget <= 17 gets within the seed spread; the closest
  is `view_overlap` 17 (1.14).

**Coverage results** (budget 9, re-admission; `fidelity_summary.csv`, `fidelity_pairs.csv`):

| budget 9 readmit | LPIPS 45-60 | eq. `sink_window` budget | Δ vs `sink_window` 9 | Δ vs `random` readmit (scenes closer) |
|---|---|---|---|---|
| `random` (stage 2) | 0.427 | 20.2 | -0.134 [-0.160, -0.108], 20/20 | |
| `view_overlap` (stage 2) | 0.452 | 19.2 | -0.109 [-0.147, -0.073], 18/20 | +0.025 [+0.001, +0.052], 6/20 |
| **`even`** | **0.466** | **18.7** | -0.096 [-0.139, -0.046], 17/20 | **+0.038 [+0.011, +0.076], 6/20** |
| **`stratified`** | **0.483** | **18.1** | -0.078 [-0.136, -0.000], 17/20 | **+0.056 [+0.011, +0.125], 6/20** |

| other pairs (chunks 45-60) | Δ | scenes `a` closer |
|---|---|---|
| `view_overlap` readmit - `even` readmit | -0.013 [-0.066, +0.024] | 11/20 |
| `view_overlap` readmit - `stratified` readmit | -0.030 [-0.114, +0.023] | 8/20 |
| `even` readmit - `stratified` readmit | -0.017 [-0.050, +0.004] | 11/20 |
| (chunks 18-60) `even` / `stratified` readmit - `random` readmit | +0.018 [-0.003, +0.045] / +0.030 [-0.005, +0.087] | 12/20, 11/20 |

**Decision rule:**
- "Spread, not view match": **not supported**. Neither coverage arm beats `view_overlap` readmit (both CIs include 0, and the
  point estimates favour `view_overlap`).
- "A guaranteed spread beats a random one": **no, the reverse**. Both coverage arms are *further* from the reference than `random`
  readmit in the decision window (CIs exclude 0, narrowly: lower bounds +0.011), though not over chunks 18-60.
- So by the rule, the slots' spread does not explain stage 2. Churn doesn't either: `stratified` redraws every step like `random`
  (2.6 vs 2.7 restores per chunk) and is the worst of the four.
- *Revised in [stage 4](#phase-b-stage-4-draw-to-draw-variability-of-random-readmit-matrix-game-budget-9-b200-2026-11-14):
  a second `random` readmit draw is 0.029 [0.010, 0.050] further from the reference than draw 1, so differences of this size
  between rules are within draw-to-draw noise; the random arms use one chunk schedule for all 20 scenes, so these CIs omit it.*

**What the k slots hold** (`retention_slots.csv`, chunks 45-60; `dist_to_kept_mean` = mean over past chunks of the distance to
the nearest kept chunk, lower = better covered):

| budget 9 readmit | median age of k | keeps c-20 / any c-22..c-18 / c-40 | `dist_to_kept_mean` | restored per chunk | LPIPS 45-60 |
|---|---|---|---|---|---|
| `random` | 29.5 | 6% / 31% / 6% | 3.45 | 3.7 | 0.427 |
| `view_overlap` | 22 | 95% / 96% / 95% | 2.94 | 3.6 | 0.452 |
| `even` | 27 | 13% / 56% / 6% | **2.40** | 2.0 | 0.466 |
| `stratified` | 27 | 6% / 44% / 0% | 3.03 | 3.5 | 0.483 |

Coverage as measured doesn't predict fidelity: `even` covers history best and `random` worst, and their fidelity ranks the other
way round. (Restores per chunk here are over chunks 45-60, where history is longest; the cost table below averages chunks 2-60.)

**How big are these differences?** The four re-admission rules span 0.427-0.483 (0.056), about one `sink_window` doubling
(0.048-0.053), and all sit at an equivalent `sink_window` budget of 18-20. Re-admission itself is worth 0.08-0.13 over
`sink_window` 9. `random` and `stratified` draw every slot from the same uniform distribution over ages; the only difference is
that `stratified` never puts two picks in the same quarter of history. That this alone separates them by 0.056 (CI excluding 0)
suggests the ranking among re-admission rules is near the variability of *which* chunks happen to be drawn. Also, these are 6
unadjusted pairwise comparisons, and the two that exclude 0 do so narrowly. The stage 2 reading ("random's spread beats view
match") is withdrawn: **with re-admission at budget 9, reaching back into history matters; which 4 chunks are brought back
matters about as much as one budget doubling or less, and no rule tried beats random**.

**Cost** (`retention_cost.csv`, chunks 2-60):

| budget 9 readmit | median chunk | median `kv_swap` (p95) | restored per chunk | ms per restore |
|---|---|---|---|---|
| `even` | 413 ms | 43.4 (69.7) ms | 1.6 | 13.5 |
| `view_overlap` | 416 ms | 45.8 (70.5) ms | 1.8 | 13.3 |
| `stratified` | 426 ms | 57.5 (81.4) ms | 2.6 | 13.9 |
| `random` | 438 ms | 59.6 (82.1) ms | 2.7 | 14.1 |

Same GPU memory (6.04 GiB KV, 17.4 GiB peak) and host pool (33.2 GiB K/V at chunk 60) for all. `even` churns least: its strata
boundaries move by under one chunk per step, so most picks stay put. It needs no poses and is known before the chunk, so it could
be prefetched. For reference, `full` (seed 1): 707 ms median chunk, 36.9 GiB KV, 48.2 GiB peak.

**What it means.**
- Fidelity at budget 9 with re-admission is decided by reaching back at all, not by the selection rule; random is nominally best,
  and neither view matching nor even coverage improves on it. As a design choice, pick the rule on cost: `even` is deterministic,
  pose-free, prefetchable and the cheapest (-16 ms per chunk of swaps vs `random`) at fidelity within the CI of `view_overlap`
  readmit.
- Every budget <= 17 drifts further from the full-history session than a re-roll of the noise would; only 1+32 stays within the
  seed spread. "How faithful" is better reported in seed-spread units (`norm_mean`) than against an unrelated-session ceiling.
- Next candidates: a second `random` readmit draw with a policy RNG independent of the generation seed (a `policy_seed`
  parameter; 20 runs), to measure draw-to-draw variability directly and tell whether 0.03-0.06 between rules is above it;
  `random` readmit at 17; LingBot only at 17.

## Phase B stage 4: draw-to-draw variability of `random` readmit, Matrix-Game budget 9 (B200, 2026-11-14)

**Question.** Stage 3 found the four re-admission rules (`random`, `view_overlap`, `even`, `stratified`) 0.03-0.06 apart in
LPIPS, with some CIs narrowly excluding 0. Is that spread above the variability of *which* chunks a random rule happens to
draw? Measured directly with a second `random` readmit draw for the same sessions (same scenes, generation seed 0).

**Code.** `view_overlap` gains `policy_seed` (only with `rank: random`): the policy RNG is seeded by it instead of the session
seed. Unset, nothing changes (the parameter is left out of `params` and the tag); `policy_seed: 0` at seed 0 reproduces the
unset draw (test). `analysis/rq3_retention.py`: kind `random2` (rank random, `policy_seed: 1`; draw n = policy seed n - 1, so
the stage 2 runs are draw 1), paired with every other kind, and with both draws present every other kind is also paired with
their per-scene mean (`random 1-2 mean readmit 9` in `fidelity_pairs.csv`).

**One schedule per draw, shared by all scenes.** With re-admission the candidates before chunk t are every past chunk outside
sink and window, the same list in every scene, and every scene has seed 0. So `random` readmit keeps *the same chunks in all
20 scenes at every chunk* (traces: 0 of 61 chunks differ across scenes); so does `stratified` (and `even` by construction).
Only `view_overlap` varies by scene (poses differ; 47 of 61 chunks). Each random arm is therefore one fixed chunk schedule
applied to 20 scenes, and the scene bootstrap in stages 2-3 never sampled the draw. Draw 2 is again one shared schedule (it
shares 0.4 of the 4 k slots with draw 1 per chunk, chunks 45-60), so draw 1 vs draw 2 is on exactly the same footing as two
rules compared in stage 3.

**Runs.** `rq3_retention.yaml` gains `view_overlap` 1+4+4 `rank: random`, `readmit: true`, `policy_seed: 1` (20 runs: the 20 loops,
seed 0, clean; tag `view_overlap-k4-policy_seed1-rankrandom-readmitTrue-sink1-window4`; every earlier tag unchanged, 184 runs
still DONE). 2 shards of 10 (`--filter policy=<tag> --shard I/2`), jobs 22983001-02 (15.1 / 14.2 min, each after
`tests/test_kv_swap_matrixgame.py`, 2 passed); scored by job 22983003 (`evaluate.py --scorers fidelity --ref-root
runs/rq2_sweep`, 1.1 min). `figures/rq3_retention/` rebuilt; with the earlier data alone, the new analysis reproduces the stage 3
CSVs byte for byte.

**Results** (LPIPS to the `full` session, chunks 45-60, mean over 20 scenes; `fidelity_summary.csv`, `fidelity_pairs.csv`):

| budget 9 readmit | LPIPS 45-60 | eq. `sink_window` budget | Δ vs `sink_window` 9 (scenes closer) |
|---|---|---|---|
| `random`, draw 1 (stage 2) | 0.427 | 20.2 | -0.134 [-0.160, -0.108], 20/20 |
| `view_overlap` | 0.452 | 19.2 | -0.109 [-0.147, -0.073], 18/20 |
| **`random`, draw 2** | **0.456** | **19.1** | **-0.105 [-0.138, -0.072], 19/20** |
| `even` | 0.466 | 18.7 | -0.096 [-0.139, -0.046], 17/20 |
| `stratified` | 0.483 | 18.1 | -0.078 [-0.136, -0.000], 17/20 |

| paired Δ, chunks 45-60 (a - b) | vs `random` draw 1 | vs `random` draw 2 | vs mean of the two draws |
|---|---|---|---|
| **`random` draw 1** | | **-0.029 [-0.050, -0.010], 18/20** | |
| `view_overlap` | +0.025 [+0.001, +0.052], 6/20 | -0.004 [-0.045, +0.027], 10/20 | +0.011 [-0.020, +0.038], 6/20 |
| `even` | +0.038 [+0.011, +0.076], 6/20 | +0.009 [-0.007, +0.029], 10/20 | +0.024 [+0.003, +0.051], 9/20 |
| `stratified` | +0.056 [+0.011, +0.125], 6/20 | +0.026 [-0.005, +0.074], 8/20 | +0.041 [+0.004, +0.100], 7/20 |

Over chunks 18-60: draw 1 - draw 2 = -0.025 [-0.048, -0.007], 12/20; no other rule differs from draw 2 or from the mean of the
draws (all CIs include 0).

- **Two draws of the same rule differ by 0.029, with a CI that excludes 0 and 18/20 scenes agreeing.** That is as large and as
  "significant" as the stage 2-3 rule differences (0.025 / 0.038 / 0.056 vs draw 1). The difference is systematic, not frame
  noise: it grows lap by lap (draw 1 - draw 2 = -0.010 / -0.021 / -0.028 over laps 1 / 2 / 3) and is negative in 40 of the 43
  chunks from 18. A schedule that happens to suit Matrix-Game's sessions suits most scenes.
- **So the 0.03-0.06 spread between readmit rules is not above draw-to-draw noise.** Draw 2 lands mid-pack (between
  `view_overlap` and `even`), and against draw 2 no rule differs (all CIs include 0). Against the mean of the two draws, `even`
  (+0.024) and `stratified` (+0.041) still exclude 0 narrowly, but that baseline is itself two schedules (draw noise ~half that of
  one draw, which the scene CI still omits), and `even` / `stratified` are one schedule each. One draw pair gives one sample of the
  draw-to-draw gap (~0.03, i.e. a per-draw SD on the order of 0.02), so these are within ~1-1.5 draw gaps.
- **Revised conclusions.** Stage 2's "`view_overlap` readmit slightly worse than `random` readmit" and stage 3's "both coverage arms
  worse than `random` readmit" came from draw 1 being a good schedule; they are withdrawn. What stands: **re-admission at budget 9
  is worth ~2x the GPU cache** (all five arms at eq. `sink_window` budget 18-20, every one closer than `sink_window` 9 with CI
  excluding 0), and **no selection rule tried (view match, even spread, stratified, random) is shown to be better or worse than
  another**. The scene-bootstrap CI is the wrong error bar for rule comparisons when a rule's chunk choice is the same in every
  scene.

**What the k slots hold** (`retention_slots.csv`, chunks 45-60): draw 2 median age 26.5, keeps c-20 0%, any of c-22..c-18 25%,
c-40 12.5%, `dist_to_kept_mean` 3.99 (the least even of all five arms; draw 1 3.45, `even` 2.40). Coverage again doesn't predict
fidelity: draw 2 covers worst and sits between `view_overlap` and `even`.

**Cost** (`retention_cost.csv`, chunks 2-60): draw 2 matches draw 1: median chunk 429 ms (draw 1: 438), `kv_swap` 58.2 (p95
82.1) ms, 2.7 restores per chunk, 13.9 ms per restore; KV 6.04 GiB, host K/V 33.2 GiB at chunk 60. Peak GPU 18.4 GiB in 3 runs
(the first three of shard 0; 17.4 in the other 17 and in every draw-1 run), from chunk 9 on, at the same KV bytes: a
process-level allocator effect, not the policy.

**What it means / next.**
- For RQ3 on Matrix-Game: reach into history (re-admission) is the effect; which 4 chunks come back is below what 20 scenes x one
  schedule can resolve. As a design choice the cost argument from stage 3 stands: `even` is deterministic, pose-free, prefetchable
  and cheapest, at fidelity indistinguishable from the others.
- To compare rules with valid error bars, the draw has to vary across scenes: seed the policy RNG per scene (e.g. from the
  workload name and `policy_seed`) so the scene bootstrap covers draw variance, or run several more draws per random rule (20 runs,
  ~0.5 B200-h each) and place the deterministic rules in the distribution of draw means. `even` is one fixed schedule for all
  scenes either way (a per-scene random offset of the strata would make it comparable). Only worth it if the rule question
  matters for the paper; otherwise `random` readmit at 17 and LingBot at 17 remain the candidates.
- *Done in [stage 5](#phase-b-stage-5-budget-17-with-per-scene-draws-matrix-game-b200-2026-11-14): `random` readmit at 17,
  with per-scene draws (`per_scene: true`).*

## Phase B stage 5: budget 17 with per-scene draws, Matrix-Game (B200, 2026-11-14)

**Question.** Stage 4 found that a random rule keeps the same chunks in every scene, so the scene bootstrap never samples the
draw. That also applies to stage 1's `random` 17 arm, which is behind the only view effect found so far (`view_overlap` -
`random` = -0.052 at 17). Three questions at budget 17 (1+8+8), with a random arm whose draw varies by scene so its CI is
valid: (1) does `view_overlap` still beat random? (2) Does re-admission still pay at 17 (stage 4's "next")? (3) With
re-admission, does view matching beat random?

**Code.** `per_scene: true` (`view_overlap rank: random`, `coverage spread: stratified`): the policy RNG is seeded by
`[seed, crc32(workload name)]` (`wmh/policies/base.py: policy_rng`), so each scene draws its own schedule and the scene bootstrap
covers draw-to-draw variance. Unset, nothing changes (left out of `params` and the tag; every earlier tag unchanged, test).
`analysis/rq3_retention.py`: kind `random_scene` (+ " readmit"), paired like the other kinds; the fourth figure row also
shows re-admission kinds minus `random_scene readmit` at 17. With the earlier data alone the CSVs are unchanged.

**Runs.** `rq3_retention.yaml` gains `view_overlap` 1+8+8 `rank: random, per_scene: true` (irreversible and `readmit: true`) and
`view_overlap` 1+8+8 `rank: overlap, readmit: true` (60 runs: 20 loops, seed 0, clean). 6 shards of 10 (`--filter policy=<3 tags>
--shard I/6`), jobs 22985316-21 (11.7-15.0 min, each after `tests/test_kv_swap_matrixgame.py`, 2 passed); scored by job 22985322
(`evaluate.py --scorers fidelity --ref-root runs/rq2_sweep`, 2.0 min). All 60 complete, 61 chunks each. Traces confirm the
per-scene arms differ across scenes at all 43 chunks with a choice (18-60; the shared `random` 17 arm: 0 of 61).

**Results** (LPIPS to the `full` session, chunks 45-60, mean over 20 scenes; `fidelity_summary.csv`, `fidelity_pairs.csv`):

| budget 17 | LPIPS 45-60 [95% CI] | eq. `sink_window` budget | ÷ seed spread | Δ vs `sink_window` 17 (scenes closer) |
|---|---|---|---|---|
| `sink_window` 1+16 | 0.514 | 17 | 1.73 | |
| `random`, one shared schedule (stage 1) | 0.392 | 21.7 | 1.32 | -0.122 [-0.157, -0.092], 20/20 |
| **`random`, per scene** | **0.436 [0.384, 0.483]** | **19.9** | 1.47 | -0.078 [-0.091, -0.065], 20/20 |
| `view_overlap` (stage 1) | 0.340 | 24.1 | 1.14 | -0.174 [-0.210, -0.140], 20/20 |
| **`view_overlap` readmit** | **0.341 [0.286, 0.389]** | **24.0** | 1.15 | -0.173 [-0.210, -0.135], 20/20 |
| **`random` readmit, per scene** | **0.314 [0.271, 0.355]** | **25.3** | 1.06 | **-0.199 [-0.240, -0.161], 20/20** |

| paired Δ (a - b) | chunks 45-60 | scenes `a` closer | chunks 18-60 |
|---|---|---|---|
| `view_overlap` - `random` per scene | **-0.096 [-0.128, -0.066]** | **20/20** | -0.049 [-0.070, -0.028], 20/20 |
| `view_overlap` - `random` shared (stage 1) | -0.052 [-0.081, -0.021] | 14/20 | -0.014 [-0.033, +0.007], 12/20 |
| `random` shared - `random` per scene | -0.045 [-0.073, -0.023] | 18/20 | -0.035 [-0.059, -0.015], 15/20 |
| `random` readmit - `random` (both per scene) | **-0.122 [-0.158, -0.088]** | 19/20 | -0.067 [-0.085, -0.049], 19/20 |
| `view_overlap` readmit - `view_overlap` | **+0.001 [-0.025, +0.024]** | 8/20 | +0.005 [-0.008, +0.018], 9/20 |
| `view_overlap` readmit - `random` readmit per scene | **+0.027 [+0.007, +0.048]** | 5/20 | +0.023 [+0.007, +0.039], 5/20 |
| `random` readmit per scene - `view_overlap` (irreversible)* | -0.026 [-0.045, -0.011] | 14/20 | -0.018 [-0.031, -0.007], 13/20 |

\* computed for this note (not in `fidelity_pairs.csv`, which pairs across re-admission settings only within a kind).

By lap (mean over the lap's chunks, a - b): `view_overlap` - `random` per scene +0.003 / -0.021 / -0.086; `random` readmit -
`random` (per scene) +0.001 / -0.035 / -0.109; `view_overlap` readmit - `random` readmit per scene +0.002 / +0.018 / +0.028;
`view_overlap` readmit - `view_overlap` 0.000 / +0.004 / +0.006. All the effects build up over laps 2-3.

- **(1) Irreversible: `view_overlap` beats random at 17, by more than stage 1 said.** Against per-scene draws the gap is -0.096,
  20/20 scenes, CI well clear of 0 (stage 1's -0.052 was against one shared schedule). The shared schedule was again a good
  draw: 0.045 better than the per-scene average, like stage 4's draw 1 at budget 9 (0.029 better than draw 2). Both seed-0 shared
  draws were favourable, so the stage 1-3 `random` arms flattered random.
- **(2) Re-admission still pays at 17, for random**: -0.122 in the decision window, 19/20 scenes. It moves budget 17 from about
  `sink_window` 20 to about 25 (rough: the `sink_window` curve has no points between 17 and 33). At budget 9 it was 13 → 20.
  `random` readmit 17 is the closest to the reference of any budget-17 arm: 1.06 seed spreads, -0.026 vs irreversible
  `view_overlap`.
- **(3) With re-admission, view matching does not beat random; random is better** (+0.027 [+0.007, +0.048], random closer in
  15/20). This time the CI is valid: the random arm varies by scene, and `view_overlap` varies by pose. This settles the stage 2
  direction that stage 4 left open, at least at 17.
- **Re-admission doesn't help `view_overlap` at all** (+0.001 [-0.025, +0.024]), although it changes what the slots hold: with
  re-admission `view_overlap` holds the exact views one and two laps back (c-20 and c-40) 95% of the time, against 23% / 12%
  irreversibly (table below). Holding the matching views is not what makes irreversible `view_overlap` good.

**What the k slots hold** (`retention_slots.csv`, chunks 45-60; `dist_to_kept_mean` = mean over past chunks of the distance to
the nearest kept chunk):

| budget 17 | median age of k | keeps c-20 / any c-22..c-18 / c-40 | `dist_to_kept_mean` | restored per chunk | LPIPS 45-60 |
|---|---|---|---|---|---|
| `random` readmit, per scene | 30 | 18% / 68% / 17% | **1.71** | 6.3 | **0.314** |
| `view_overlap` | 24 | 23% / 60% / 12% | 1.72 | - | 0.340 |
| `view_overlap` readmit | 28 | 95% / 96% / 95% | 2.11 | 3.4 | 0.341 |
| `random`, shared (stage 1) | 16 | 38% / 94% / 0% | 2.89 | - | 0.392 |
| `random`, per scene | 14 | 22% / 78% / 3% | 3.46 | - | 0.436 |

- Irreversible random at 17 keeps young chunks (median age 14) and almost never lap 1 (c-40 3%). Each step it evicts a random one
  of the k + 1 candidates, so old chunks die off geometrically. `view_overlap` ranks a chunk by its overlap with the upcoming
  view. On loops that keeps chunks from earlier laps alive, so it covers history about as well as random re-admission does
  (1.72 vs 1.71). That reach, not the match itself, is the likely source of its edge over random: with re-admission it holds
  the matches almost always and gains nothing.
- At 17, coverage orders the five arms the same way as fidelity. At 9 it didn't (stage 3: `even` covered best and wasn't
  better), so this is suggestive, not a rule.

**Cost** (`retention_cost.csv`, chunks 2-60):

| budget 17 | KV at chunk 60 | peak GPU | median chunk | median `kv_swap` (p95) | restored per chunk | ms per restore | host K/V at 60 |
|---|---|---|---|---|---|---|---|
| irreversible (`view_overlap` / `random` x2) | 10.88 GiB | 22.2 GiB | 499-501 ms | - | - | - | 0 |
| `view_overlap` readmit | 10.88 GiB | 22.2 GiB | 513 ms (+3%) | 22.7 (93.4) ms | 1.4 | 16.1 | 30.8 GiB |
| `random` readmit, per scene | 10.88 GiB | 22.6 GiB | 576 ms (+15%) | 87.5 (126.3) ms | 3.7 | 14.4 | 30.7 GiB |

`view_overlap` readmit barely churns, so its swaps are mostly the one first-time offload per chunk (~18 ms); `random` redraws 8 slots
every step. Host memory is the same pool as at 9 (every chunk that ever left the GPU cache, ~51 x 619 MiB at chunk 60; RSS 43.8 GiB).
For reference, `full`: 707 ms, 36.9 GiB KV.

**What it means / next.**
- RQ3 answer for Matrix-Game, now with valid error bars at 17: **what matters is how far back the retained context reaches.**
  - Without re-admission, a rule that keeps old chunks alive beats one that lets them die. `view_overlap` does this on loops as
    a side effect of ranking by view, and beats random by ~0.1 LPIPS (about two 9 → 17 doublings) at the same KV bytes.
  - With re-admission, random reach is best, and matching the view adds nothing or loses a little.
  - Re-admission is worth ~2x the GPU cache at 9 and ~1.5x at 17 (eq. `sink_window` 20 / ~25), for 31-33 GiB of host memory
    and +3-15% chunk time.
- Earlier rule comparisons used one shared draw, which flattered `random` at 9 readmit and at 17. Read them through stages 4-5.
- Next candidates:
  - per-scene draws at budget 9 with re-admission (`random`, `stratified`: 40 runs), so stage 2-3's rule comparison gets valid
    error bars too;
  - a non-view rule that keeps old chunks alive irreversibly (e.g. `coverage even` without readmit at 17) to test "reach, not
    match" without re-admission;
  - LingBot at 17.
- *Done in [stage 6](#phase-b-stage-6-reach-without-view-match-or-re-admission-matrix-game-budget-17-b200-2026-11-15): the
  non-view rule, as `coverage spread: gap` (irreversible `even` degenerates); it beats `view_overlap` at 17.*

## Phase B stage 6: reach without view match or re-admission, Matrix-Game budget 17 (B200, 2026-11-15)

**Question.** Stage 5's reading: irreversible `view_overlap` beats random at 17 because ranking by view keeps earlier laps
alive on loops (its k slots cover history as well as random re-admission does), not because of the match itself. Test it with
a rule that keeps old chunks alive irreversibly with no poses, no randomness and no host memory. Expectation stated before the
runs (not a formal decision rule): "reach, not match" holds without re-admission if this rule is about as close to the
reference as irreversible `view_overlap` (0.340) or closer, and clearly closer than per-scene random (0.436).

**Why not `coverage even` (the stage 5 suggestion).** Without re-admission the strata are over the k + 1 surviving
candidates, so `even` keeps k of k + 1 positions every step: at 1+8+8 it freezes chunks 1-7 forever and rotates one slot
through the newest older chunk (kept set at chunk 60: 0-7 and 51-59; median age of k 48, `dist_to_kept_mean` ~6). That tests
"keep the oldest chunks", not "keep a spread" (test `test_coverage_gap_irreversible_keeps_a_spread` records both).

**Code.** `coverage spread: gap` (`wmh/policies/coverage.py: thin`): from the older candidates, drop one at a time the one
whose removal leaves the smallest gap (in chunks) between its neighbours (sinks, window, other candidates, bounded by -1 and
the upcoming chunk); ties drop the oldest. Irreversibly it evicts one chunk per step and keeps the k slots roughly evenly
spread over all of history; with `readmit` it would thin all of history the same way (not run). Deterministic and pose-free.
`analysis/rq3_retention.py`: kind `gap` (hexagon marker), paired with the other irreversible kinds at 17 and with
`sink_window` 17; the existing CSV rows are unchanged (rows only added).

**Runs.** `rq3_retention.yaml` gains `coverage` 1+8+8 `spread: gap` (20 runs: 20 loops, seed 0, clean; tag
`coverage-k8-sink1-spreadgap-window8`; every earlier tag unchanged, 264 runs still DONE). 2 shards of 10 (`--filter
policy=<tag> --shard I/2`), jobs 23014691-92 (14.5 / 14.0 min, each after `tests/test_kv_swap_matrixgame.py`, 2 passed);
scored by job 23014694 (`evaluate.py --scorers fidelity --ref-root runs/rq2_sweep`, 1.2 min). All 20 complete, 61 chunks
each. The traced kept set at chunk 60 is the one the unit test predicts (0, 8, 12, 16, 22, 28, 33, 38, 45, 52-59) in every scene.

**Results** (LPIPS to the `full` session, chunks 45-60, mean over 20 scenes; `fidelity_summary.csv`, `fidelity_pairs.csv`):

| budget 17 | LPIPS 45-60 [95% CI] | eq. `sink_window` budget | ÷ seed spread | Δ vs `sink_window` 17 (scenes closer) |
|---|---|---|---|---|
| `sink_window` 1+16 | 0.514 | 17 | 1.73 | |
| `random`, per scene (stage 5) | 0.436 | 19.9 | 1.47 | -0.078 [-0.091, -0.065], 20/20 |
| `view_overlap` (stage 1) | 0.340 | 24.1 | 1.14 | -0.174 [-0.210, -0.140], 20/20 |
| `random` readmit, per scene (stage 5) | 0.314 | 25.3 | 1.06 | -0.199 [-0.240, -0.161], 20/20 |
| **`gap`** | **0.303 [0.253, 0.349]** | **25.9** | **1.02** | **-0.210 [-0.253, -0.172], 20/20** |

| paired Δ (a - b) | chunks 45-60 | scenes `a` closer | chunks 18-60 |
|---|---|---|---|
| `gap` - `random` per scene | **-0.133 [-0.171, -0.099]** | **20/20** | -0.065 [-0.087, -0.044], 20/20 |
| `gap` - `random` shared (stage 1) | -0.088 [-0.113, -0.065] | 20/20 | -0.030 [-0.044, -0.018], 17/20 |
| `gap` - `view_overlap` | **-0.037 [-0.059, -0.018]** | **18/20** | -0.016 [-0.031, -0.003], 14/20 |
| `gap` - `random` readmit per scene* | -0.011 [-0.030, +0.007] | 11/20 | +0.002 [-0.012, +0.017], 9/20 |
| `gap` - `view_overlap` readmit* | -0.038 [-0.052, -0.022] | 19/20 | -0.021 [-0.030, -0.010], 15/20 |

\* computed for this note (not in `fidelity_pairs.csv`, which pairs across re-admission settings only within a kind).

By lap (mean over the lap's chunks, `gap` minus): `view_overlap` -0.001 / -0.004 / -0.030; `random` per scene +0.002 / -0.025 /
-0.116; `random` readmit per scene +0.001 / +0.011 / -0.007; `sink_window` 17 0.000 / -0.068 / -0.193. As in stage 5, the
effects build up over laps 2-3.

- **"Reach, not match" holds without re-admission.** A rule that never looks at poses and never brings a chunk back is
  closer to the reference than irreversible `view_overlap` (-0.037, 18/20) and far closer than per-scene random (-0.133, 20/20).
  It is the closest budget-17 arm so far: at the seed spread (1.02), eq. `sink_window` ~26 (rough: no `sink_window` points
  between 17 and 33).
- **Re-admission isn't needed to get its gain at 17.** `gap` is indistinguishable from per-scene `random` readmit (-0.011
  [-0.030, +0.007]), which pays 30.7 GiB of host memory and +15% chunk time for it (cost below).
- **Caveat: one schedule.** `gap` is deterministic and the candidates are the same in every scene, so like `even` it applies one
  chunk schedule to all 20 scenes (0 of 61 chunks differ across scenes). The scene CI is the right error bar for *this rule*,
  but it can't say whether the rule is good or this one schedule happens to suit Matrix-Game's 20-chunk laps. Stage 4-5 found
  two schedules of the same random rule differ by 0.03-0.045. So the edge over `view_overlap` (0.037) is about one schedule
  gap. The edge over per-scene random (0.133) is far beyond it, and so is the conclusion that view ranking isn't needed.
  One lap-structure effect is visible: `gap`'s spacing near age 20 is 4-6 chunks, so the kept set always holds one of
  c-22..c-18 (100%, table below).

**What the k slots hold** (`retention_slots.csv`, chunks 45-60; `dist_to_kept_mean` = mean over past chunks of the distance to
the nearest kept chunk):

| budget 17 | median age of k | keeps c-20 / any c-22..c-18 / c-40 | `dist_to_kept_mean` | restored per chunk | LPIPS 45-60 |
|---|---|---|---|---|---|
| **`gap`** | 31 | 25% / **100%** / 19% | **1.10** | - | **0.303** |
| `random` readmit, per scene | 30 | 18% / 68% / 17% | 1.71 | 6.3 | 0.314 |
| `view_overlap` | 24 | 23% / 60% / 12% | 1.72 | - | 0.340 |
| `view_overlap` readmit | 28 | 95% / 96% / 95% | 2.11 | 3.4 | 0.341 |
| `random`, shared (stage 1) | 16 | 38% / 94% / 0% | 2.89 | - | 0.392 |
| `random`, per scene | 14 | 22% / 78% / 3% | 3.46 | - | 0.436 |

At 17, coverage now orders all six arms exactly as fidelity does, and the best-covering rule is the best. At 9 with
re-admission it didn't (stage 3: `even` covered best and was not better). The rules there were within schedule-to-schedule
noise of each other (stage 4), so that counter-example is weak. Holding the exact matching views (`view_overlap` readmit: c-20
and c-40 95% of the time) is again worth nothing on its own.

**Cost** (`retention_cost.csv`, chunks 2-60): `gap` is an irreversible policy. It has the same KV bytes as every budget-17 arm
(10.88 GiB at chunk 60), peak GPU 22.2 GiB, no host memory, median chunk 505 ms (irreversible `view_overlap` / random 499-501 ms;
`random` readmit 576 ms). The thinning is a few microseconds of Python per chunk. Like `even`, it is known before the chunk.

**What it means / next.**
- RQ3 answer for Matrix-Game at 17: **the retained context should be spread over all of history.** Evicting the chunk
  whose removal leaves the smallest gap does that irreversibly, with no poses and no host memory, and matches the best
  re-admission arm (at the seed spread, eq. `sink_window` ~26 from 17 slots). Ranking by view helps only as a side effect of
  spreading on loops. Random eviction lets old chunks die off and is the worst.
- Next candidates:
  - `gap` at budget 9, irreversible (20 runs): does it reach re-admission's eq. `sink_window` ~20 at 9 too (irreversible
    `view_overlap` 9 was no better than `sink_window` 9)?
  - a check on the one-schedule caveat: `gap` with a per-scene random tie-break or offset (a schedule per scene, so the scene
    CI covers it), or loops with a different lap length;
  - per-scene draws at budget 9 readmit; LingBot at 17.
- *Done in [stage 7](#phase-b-stage-7-the-spread-rule-at-budget-9-irreversible-matrix-game-b200-2026-11-15): `gap` at
  budget 9 matches re-admission there too (eq. `sink_window` ~20, no host memory).*

## Phase B stage 7: the spread rule at budget 9, irreversible, Matrix-Game (B200, 2026-11-15)

**Question.** Stage 6: irreversible `coverage gap` at 17 is at the seed spread and ties `random` readmit, without poses or
host memory. At budget 9 the irreversible arms (`view_overlap`, `random`) keep chunks just past the window (median age 8-9) and
gain only 0.02-0.03 over `sink_window` 9; only re-admission reached back (eq. `sink_window` 18-20). Does the irreversible spread
rule reach re-admission's level at 9 too, with 4 slots instead of 8?

**Prediction (from the policy alone, before the runs).** Simulating `coverage` 1+4+4 `spread: gap` irreversibly (test
`test_coverage_gap_irreversible_keeps_a_spread`), the kept set at chunk 60 is 0, 8, 19, 36, 52 and 56-59, the same in every scene.
Over chunks 45-60, `dist_to_kept_mean` is 2.46 and the median age of k is 28. That is about the coverage of `even` readmit (2.40),
better than `view_overlap` readmit (2.94) and both `random` readmit draws (3.45 / 3.99), and far better than irreversible
`view_overlap` / `random` 9 (7.85 / 7.28). If coverage predicts fidelity (it ordered all six arms at 17, not the readmit arms at 9),
`gap` 9 lands in the readmit pack (0.43-0.48).

**Decision rule (fixed before the runs; chunks 45-60, paired over the 20 scenes, bootstrap 95% CI):**
- **R1, "an irreversible spread pays at 9"**: `gap` 9 beats both irreversible arms at 9, `view_overlap` and `random` (Δ < 0, CI
  excludes 0).
- **R2, "it matches re-admission at 9"**: `gap` 9 - `random 1-2 mean readmit` 9 has a CI upper bound below +0.03. The baseline is
  the per-scene mean of the two `random` readmit draws (stage 4), the least schedule-dependent re-admission estimate at 9 (no
  per-scene readmit arm exists at 9). The margin is one schedule-to-schedule gap at 9 (draw 1 - draw 2 = 0.029, stage 4): `gap` is
  one schedule too, so a smaller difference can't be told from schedule luck. A CI upper bound below -0.03 would count as
  "beats re-admission"; between that and +0.03, as "matches".
- Outcomes: R1 and R2: spread over history is the effect at 9 as well, and an irreversible rule gets re-admission's gain without
  host memory. R1 alone: spreading pays irreversibly at 9, but 4 surviving slots don't get what retrieval does (re-admission
  still needed at 9). Not R1: at 9 an irreversible spread doesn't pay; stage 6 is a budget-17 result.
- Reported, not part of the rule: `gap` 9 vs `sink_window` 9 and 17, vs each readmit arm at 9, and vs `gap` 17.

**Runs.** `rq3_retention.yaml` gains `coverage` 1+4+4 `spread: gap` (20 runs: 20 loops, seed 0, clean; tag
`coverage-k4-sink1-spreadgap-window4`; every earlier tag unchanged, 284 runs still DONE). 2 shards of 10 (`--filter
policy=<tag> --shard I/2`), jobs 23016215-16 (13.5 / 11.5 min, each after `tests/test_kv_swap_matrixgame.py`, 2 passed);
scored by job 23016217 (`evaluate.py --scorers fidelity --ref-root runs/rq2_sweep`, 1.2 min). All 20 complete, 61 chunks each.
The traced kept set at chunk 60 is the predicted one (0, 8, 19, 36, 52, 56-59) in every scene (0 of 61 chunks differ across
scenes). `analysis/rq3_retention.py`: `fidelity_pairs.csv` now also pairs irreversible `gap` with every re-admission kind at
its budget and with `random 1-2 mean readmit` (rows only added; at 17 these are the stage 6 "computed for this note" rows).
`figures/rq3_retention/` rebuilt; with the earlier data alone, every other CSV is byte-identical.

**Results** (LPIPS to the `full` session, chunks 45-60, mean over 20 scenes; `fidelity_summary.csv`, `fidelity_pairs.csv`):

| budget 9 | LPIPS 45-60 [95% CI] | eq. `sink_window` budget | ÷ seed spread | Δ vs `sink_window` 9 (scenes closer) |
|---|---|---|---|---|
| `sink_window` 1+8 | 0.561 | 9 | 1.89 | |
| `view_overlap` (irreversible, stage 1) | 0.541 | 11.8 | 1.82 | -0.020 [-0.035, -0.006], 14/20 |
| `random` (irreversible, stage 1) | 0.533 | 13.2 | 1.79 | -0.029 [-0.048, -0.010], 15/20 |
| **`gap` (irreversible)** | **0.434 [0.361, 0.496]** | **19.9** | **1.46** | **-0.127 [-0.157, -0.096], 20/20** |
| `random` readmit, draw 1 / draw 2 (stages 2, 4) | 0.427 / 0.456 | 20.2 / 19.1 | 1.44 / 1.53 | -0.134 / -0.105, 20/20 / 19/20 |
| `view_overlap` readmit (stage 2) | 0.452 | 19.2 | 1.52 | -0.109 [-0.147, -0.073], 18/20 |
| `even` / `stratified` readmit (stage 3) | 0.466 / 0.483 | 18.7 / 18.1 | 1.57 / 1.62 | -0.096 / -0.078, 17/20 each |

| paired Δ, `gap` 9 minus | chunks 45-60 | scenes `gap` closer | chunks 18-60 |
|---|---|---|---|
| `view_overlap` (irreversible) | **-0.107 [-0.137, -0.077]** | **18/20** | -0.068 [-0.096, -0.041], 18/20 |
| `random` (irreversible) | **-0.099 [-0.130, -0.065]** | **18/20** | -0.072 [-0.101, -0.044], 16/20 |
| **`random 1-2 mean readmit`** | **-0.008 [-0.038, +0.016]** | **10/20** | -0.008 [-0.036, +0.014], 11/20 |
| `random` readmit, draw 1 / draw 2 | +0.007 [-0.016, +0.029] / -0.023 [-0.064, +0.005] | 8/20 / 12/20 | +0.005 / -0.020 |
| `view_overlap` readmit | -0.019 [-0.049, +0.011] | 11/20 | -0.011 [-0.041, +0.018], 12/20 |
| `even` / `stratified` readmit | -0.032 [-0.086, +0.005] / -0.049 [-0.134, +0.005] | 12/20 / 12/20 | -0.013 / -0.026 |
| `sink_window` 17* | -0.080 [-0.140, -0.026] | 14/20 | +0.045 [+0.000, +0.086], 6/20 |
| `gap` 17* | +0.130 [+0.095, +0.163] | 3/20 | +0.166 [+0.123, +0.205], 1/20 |

\* computed for this note (not in `fidelity_pairs.csv`, which pairs across budgets only between neighbouring `sink_window` budgets).

By lap (mean over the lap's chunks 1-20 / 21-40 / 41-60, `gap` 9 minus): `view_overlap` 9 +0.017 / -0.044 / -0.103; `random` 9
+0.001 / -0.057 / -0.096; `sink_window` 9 +0.017 / -0.078 / -0.124; `random 1-2 mean readmit` +0.006 / -0.010 / -0.009. In lap 1
`gap` is slightly *further* than `sink_window` 9: it trades the 4 most recent chunks beyond the window for a spread over the first
lap, before there is an earlier lap to reach back to. From lap 2 on it tracks the re-admission arms.

**Decision rule:**
- **R1 holds.** `gap` 9 beats both irreversible arms at 9 (-0.107 vs `view_overlap`, -0.099 vs `random`, CIs well clear of 0,
  18/20 scenes each). Irreversible eviction at 4 slots is not what limited stage 1's arms: their *rule* let old chunks die.
- **R2 holds ("matches", not "beats").** Against the mean of the two `random` readmit draws: -0.008 [-0.038, +0.016], upper
  bound below +0.03 (and below 0), but not below -0.03. `gap` sits between the two draws (+0.007 vs draw 1, -0.023 vs draw 2)
  and no comparison with any re-admission arm excludes 0.
- **Outcome: R1 and R2.** Spread over history is the effect at 9 as well as at 17: an irreversible, pose-free rule gets
  re-admission's gain at 9 (eq. `sink_window` ~20 from 9 slots, i.e. ~2x the GPU cache) without host memory or swaps.
- As predicted from coverage: `gap` 9's `dist_to_kept_mean` is 2.46 (traced; table below), next to `even` readmit (2.40), and it
  lands in the readmit pack (0.434 vs 0.427-0.483). Caveat as in stage 6: `gap` is one schedule for all 20 scenes, so the R2
  comparison is between single schedules (the margin was set to one schedule gap for that reason); R1's margins (~0.1) are far
  beyond schedule noise.
- `gap` 9 also beats `sink_window` 17 in the decision window (-0.080, 14/20): half the KV bytes, closer to the reference late.
  Over chunks 18-60 it doesn't (+0.045): `sink_window` 17 only diverges from chunk 18, so its early chunks are near-exact.
- Halving the budget still costs: `gap` 9 is 0.130 further than `gap` 17 (3/20 scenes closer), more than one `sink_window`
  doubling at 9 → 17 (0.048), since `gap` 17 sits at the seed spread.

**What the k slots hold** (`retention_slots.csv`, chunks 45-60; `dist_to_kept_mean` = mean over past chunks of the distance to
the nearest kept chunk):

| budget 9 | median age of k | keeps c-20 / any c-22..c-18 / c-40 | `dist_to_kept_mean` | restored per chunk | LPIPS 45-60 |
|---|---|---|---|---|---|
| `random` readmit, draw 1 | 29.5 | 6% / 31% / 6% | 3.45 | 3.7 | 0.427 |
| **`gap`** | **28** | 12.5% / 56% / 12.5% | **2.46** | - | **0.434** |
| `view_overlap` readmit | 22 | 95% / 96% / 95% | 2.94 | 3.6 | 0.452 |
| `random` readmit, draw 2 | 26.5 | 0% / 25% / 12.5% | 3.99 | 3.7 | 0.456 |
| `even` readmit | 27 | 13% / 56% / 6% | 2.40 | 2.0 | 0.466 |
| `stratified` readmit | 27 | 6% / 44% / 0% | 3.03 | 3.5 | 0.483 |
| `random` (irreversible) | 8.5 | 0% / 6% / 0% | 7.28 | - | 0.533 |
| `view_overlap` (irreversible) | 9 | 0% / 0% / 0% | 7.85 | - | 0.541 |

Reaching back separates the arms (irreversible `view_overlap` / `random`: dist > 7, LPIPS > 0.53; everything else: 2.4-4.0,
0.43-0.48). Within the reaching arms coverage doesn't order fidelity at 9 (as in stage 3), but those differences are within
schedule-to-schedule noise (stage 4).

**Cost** (`retention_cost.csv`, chunks 2-60): `gap` 9 is an irreversible policy: KV 6.04 GiB at chunk 60 (as every budget-9 arm),
peak GPU 17.4 GiB, no host memory, median chunk 376 ms, the same as `sink_window` / irreversible arms at 9 (376-380 ms). The
re-admission arms it matches take 413-438 ms (+10-16%, `kv_swap` 43-60 ms median) and hold 33.2 GiB of K/V in host memory.

**What it means / next.**
- RQ3 answer for Matrix-Game, now at both budgets: **spread the retained context over all of history.** One deterministic,
  pose-free eviction rule (evict the chunk whose removal leaves the smallest gap) gets the full gain of re-admission at 9 (~2x
  the GPU cache) and at 17 (at the seed spread), at the cost of an irreversible policy. Neither view matching nor retrieval from
  host memory adds anything on top in these runs.
- Caveats: one schedule for all scenes (rule vs schedule not separated); loops with 20-chunk laps only; Matrix-Game only;
  fidelity to the full-history session, not quality.
- Next candidates:
  - a per-scene variant of `gap` (e.g. a random per-scene offset of the tie-break or of which candidate goes first), at 9 and 17,
    so the scene CI covers the schedule; or non-loop paths / a different lap length;
  - `gap` at budget 5 (1+2+2): where does the spread stop paying?
  - per-scene draws at budget 9 readmit; LingBot at 17.
- *Done in [stage 8](#phase-b-stage-8-rule-or-schedule-gap-with-per-scene-tie-breaks-matrix-game-budgets-9-and-17-b200-2026-11-16):
  `gap` with per-scene tie-breaks at 9 and 17. Every stage 6-7 conclusion holds with valid scene CIs (R1 + R2 + R3).*

## Phase B stage 8: rule or schedule? `gap` with per-scene tie-breaks, Matrix-Game budgets 9 and 17 (B200, 2026-11-16)

**Question.** Stages 6-7: irreversible `coverage gap` matches re-admission at 9 and 17 and beats irreversible
`view_overlap` at 17 (-0.037, about one schedule gap). But `gap` is deterministic and its candidates are the same in every
scene, so it applies *one* chunk schedule to all 20 scenes, and the scene CI can't tell the rule from that schedule (stages
4-5: two schedules of one random rule differ by 0.03-0.045, and both shared seed-0 draws were favourable). Do the stage 6-7
conclusions hold when every scene thins along its own schedule under the same rule?

**Code.** `coverage spread: gap, per_scene: true`: ties between equal smallest gaps are broken by the per-scene policy RNG
(`policy_rng(seed, workload, per_scene=True)`, as in stage 5) instead of dropping the oldest. The rule itself is
unchanged: the chunk that goes always leaves the smallest gap. Without ties the choice is the deterministic one (test).
Unset, nothing changes: the parameter is left out of `params` and the tag, and the earlier tags are unchanged (304 runs
still DONE). `analysis/rq3_retention.py`: kind `gap_scene` (star marker), paired like `gap`. With the earlier data alone,
every CSV is byte-identical.

**Prediction (simulated from the policy alone, irreversibly, for the 20 workload names, before the runs).** Ties are
frequent (10 of 60 steps at 9, 15 at 17 have one), so the schedules really differ: kept sets differ across scenes at 51 / 43
of 60 chunks (9 / 17), all 20 kept sets at chunk 60 are distinct, and none equals `gap`'s in chunks 45-60. Coverage is the
same as `gap`'s: `dist_to_kept_mean` over chunks 45-60 is 2.47 (scene range 2.32-2.59) vs 2.46 at 9, and 1.11 (1.09-1.14)
vs 1.10 at 17. What changes is lap alignment: the median age of k is 28.9 vs 28 (9) and 30.4 vs 31 (17); "keeps any of
c-22..c-18" falls from 56% to 46% at 9 and from 100% to 89% at 17 (c-20 itself: 12.5% → 9%, 25% → 19%). If coverage is
what matters, `gap_scene` ≈ `gap` at both budgets. If `gap`'s schedule was lucky about the 20-chunk laps, `gap_scene`
is worse, most likely at 17, where `gap` always held a chunk from one lap back.

**Decision rule (fixed before the runs; chunks 45-60, paired over the 20 scenes, bootstrap 95% CI):**
- **R1, "spreading beats letting old chunks die, as a rule"**: `gap_scene` 9 beats irreversible `view_overlap` 9 and
  `random` 9, and `gap_scene` 17 beats per-scene `random` 17 (Δ < 0, CI excludes 0).
- **R2, "spreading beats view ranking at 17, as a rule"**: `gap_scene` 17 - `view_overlap` 17 has CI upper bound < 0.
  If not, but the upper bound is < +0.03: "no worse than view ranking" (stage 6's edge was the schedule). Upper bound
  ≥ +0.03: view ranking may be better.
- **R3, "matches re-admission, as a rule"**: at 17, `gap_scene` - per-scene `random` readmit has CI upper bound < +0.03
  (both arms vary by scene, so the CI covers both schedules); at 9, `gap_scene` - `random 1-2 mean readmit` has CI upper
  bound < +0.03 (as stage 7's R2; that baseline is still two shared schedules). Upper bound < -0.03 = "beats".
  The margin is one schedule gap, as in stage 7.
- Outcomes: R1 + R2 + R3 at both budgets: stages 6-7 stand as statements about the rule. R1 + R3 without R2: spreading
  matches re-admission as a rule, but its edge over irreversible `view_overlap` at 17 was `gap`'s schedule (view ranking
  spreads about as well on loops). R3 fails at a budget: `gap`'s match with re-admission there was schedule luck. R1 fails:
  the spread effect itself was the schedule (not expected: stage 6-7 margins ~0.1).
- Reported, not part of the rule: `gap_scene` - `gap` at each budget (how the oldest-first schedule compares with the
  average per-scene schedule), the slot table (does lap alignment move with fidelity?), cost.

**Runs.** `rq3_retention.yaml` gains `coverage` 1+4+4 and 1+8+8 `spread: gap, per_scene: true` (40 runs: 20 loops, seed 0,
clean; tags `coverage-k4-per_sceneTrue-sink1-spreadgap-window4`, `coverage-k8-per_sceneTrue-sink1-spreadgap-window8`).
Every earlier tag is unchanged (304 runs still DONE). 4 shards of 10 (`--filter policy=<2 tags> --shard I/4`), jobs
23041970-73 (11.0-12.4 min, each after `tests/test_kv_swap_matrixgame.py`, 2 passed); scored by job 23041974 (`evaluate.py
--scorers fidelity --ref-root runs/rq2_sweep`, 1.6 min). All 40 complete, 61 chunks each. In every scene the traced kept
set at every chunk is exactly the simulated one, and it differs across scenes at 51 / 43 of 61 chunks (9 / 17).
`figures/rq3_retention/` rebuilt.

**Results** (LPIPS to the `full` session, chunks 45-60, mean over 20 scenes; `fidelity_summary.csv`, `fidelity_pairs.csv`):

| | LPIPS 45-60 [95% CI] | eq. `sink_window` budget | ÷ seed spread | Δ vs `sink_window` same budget (scenes closer) |
|---|---|---|---|---|
| `gap` 9 (stage 7, one schedule) | 0.434 [0.361, 0.496] | 19.9 | 1.46 | -0.127 [-0.157, -0.096], 20/20 |
| **`gap_scene` 9** | **0.451 [0.386, 0.506]** | **19.3** | **1.52** | **-0.110 [-0.147, -0.071], 19/20** |
| `gap` 17 (stage 6, one schedule) | 0.303 [0.253, 0.349] | 25.9 | 1.02 | -0.210 [-0.253, -0.172], 20/20 |
| **`gap_scene` 17** | **0.292 [0.247, 0.335]** | **26.5** | **0.98** | **-0.221 [-0.267, -0.179], 20/20** |

| paired Δ, `gap_scene` minus | chunks 45-60 | scenes `gap_scene` closer | chunks 18-60 | rule |
|---|---|---|---|---|
| `view_overlap` 9 (irreversible) | **-0.090 [-0.127, -0.048]** | 18/20 | -0.051 [-0.087, -0.006] | R1 |
| `random` 9 (irreversible) | **-0.081 [-0.123, -0.035]** | 18/20 | -0.054 [-0.093, -0.005] | R1 |
| `random` 17, per scene | **-0.144 [-0.184, -0.107]** | 20/20 | -0.081 [-0.107, -0.058] | R1 |
| `view_overlap` 17 (irreversible) | **-0.048 [-0.069, -0.030]** | 19/20 | -0.032 [-0.047, -0.020] | R2 |
| `random` readmit 17, per scene | **-0.022 [-0.040, -0.007]** | 15/20 | -0.014 [-0.029, -0.002] | R3 |
| `random 1-2 mean readmit` 9 | **+0.010 [-0.006, +0.028]** | 9/20 | +0.010 [-0.004, +0.029] | R3 |
| `random` readmit 9, draw 1 / draw 2 | +0.024 [+0.001, +0.052] / -0.005 [-0.016, +0.007] | 10/20 / 12/20 | +0.022 / -0.003 | |
| `view_overlap` readmit 9 / 17 | -0.001 [-0.034, +0.044] / -0.049 [-0.067, -0.029] | 14/20 / 18/20 | +0.007 / -0.037 | |
| `even` / `stratified` readmit 9 | -0.014 [-0.030, +0.001] / -0.031 [-0.075, -0.002] | 13/20 / 14/20 | +0.004 / -0.008 | |
| **`gap` 9** (same rule, one schedule) | **+0.017 [-0.017, +0.064]** | 11/20 | +0.018 [-0.012, +0.061] | |
| **`gap` 17** (same rule, one schedule) | **-0.011 [-0.020, -0.003]** | 15/20 | -0.016 [-0.025, -0.009] | |
| `sink_window` 17 (from `gap_scene` 9)* | -0.062 [-0.104, -0.015] | 14/20 | | |
| `gap_scene` 17 (from `gap_scene` 9)* | +0.159 [+0.120, +0.196] | 0/20 | | |

\* computed for this note (not in `fidelity_pairs.csv`). `fidelity_pairs.csv` lists irreversible pairs in `_KINDS` order,
so e.g. the R2 row appears as `view_overlap 17 - gap_scene 17` = +0.048; signs are flipped here.

By lap (mean over chunks 1-20 / 21-40 / 41-60, `gap_scene` minus): at 9, `view_overlap` +0.012 / -0.024 / -0.084, `random`
-0.005 / -0.036 / -0.077, `random 1-2 mean readmit` 0.000 / +0.011 / +0.010, `gap` -0.005 / +0.021 / +0.019; at 17,
`view_overlap` -0.003 / -0.021 / -0.045, `random` per scene -0.001 / -0.042 / -0.131, `random` readmit per scene -0.002 /
-0.007 / -0.022, `gap` -0.003 / -0.017 / -0.014.

**Decision rule:**
- **R1 holds** at both budgets: with a schedule per scene the spread rule beats irreversible `view_overlap` 9 (-0.090) and
  `random` 9 (-0.081), and per-scene `random` 17 (-0.144). All CIs are well clear of 0, with 18-20/20 scenes.
- **R2 holds**: `gap_scene` 17 - `view_overlap` 17 = -0.048 [-0.069, -0.030], 19/20, so the upper bound is below 0. This edge
  is larger than stage 6's one-schedule -0.037. It is now a comparison of two rules that both vary by scene (by schedule and
  by pose), so its CI covers schedule luck.
- **R3 holds at both budgets.** At 17, `gap_scene` - per-scene `random` readmit = -0.022 [-0.040, -0.007]. The upper bound is
  below +0.03 and, unlike stage 6, below 0, but not below -0.03, so this is "matches" under the rule, with `gap_scene`
  slightly closer (15/20). At 9, against the two-draw readmit mean: +0.010 [-0.006, +0.028]. The upper bound is below +0.03,
  but only by 0.002, so at 9 "matches" passes narrowly. It is the comparison stage 4's shared readmit schedules still blur:
  `gap_scene` is +0.024 [+0.001, +0.052] from draw 1 and -0.005 from draw 2.
- **Outcome: R1 + R2 + R3 at both budgets.** Stages 6-7 stand as statements about the rule, not about its one schedule.
  Spreading the retained chunks over history, irreversibly and without poses, beats letting old chunks die (at both
  budgets). It beats view ranking at 17 and matches re-admission at 9 and 17.

**`gap_scene` vs `gap` (schedule luck of the oldest-first schedule).** At 17 the per-scene schedules are *slightly better*
than the fixed one (-0.011 [-0.020, -0.003], 15/20). That is despite holding one of c-22..c-18 less often (89% vs 100%), so
the prediction that `gap`'s schedule was lucky about the 20-chunk laps is wrong. At 9 they are 0.017 worse on average, with a
CI covering 0 ([-0.017, +0.064]; the gap builds in laps 2-3, +0.021 / +0.019). So `gap`'s single schedule was neither
favourable nor unfavourable beyond ~0.02. Stages 4-5's shared random draws were 0.03-0.045 favourable, but those were draws
from a much wider set of schedules. Thinning by smallest gap leaves little room for luck: coverage is the same in every scene.

**What the k slots hold** (`retention_slots.csv`, chunks 45-60):

| | median age of k | keeps c-20 / any c-22..c-18 / c-40 | `dist_to_kept_mean` | LPIPS 45-60 |
|---|---|---|---|---|
| `gap` 9 | 28 | 12.5% / 56% / 12.5% | 2.46 | 0.434 |
| `gap_scene` 9 | 29 | 9% / 46% / 10% | 2.47 | 0.451 |
| `gap` 17 | 31 | 25% / 100% / 19% | 1.10 | 0.303 |
| `gap_scene` 17 | 30 | 19% / 89% / 20% | 1.11 | 0.292 |

All as simulated. Exploratory, post hoc (not part of the rule; across scenes, so scene content is confounded): at 9, a scene
whose own schedule covers history worse tends to sit further from the reference than `gap` does (rank correlation of
per-scene `dist_to_kept_mean`, range 2.32-2.59, with `gap_scene` - `gap`: +0.65, n = 20). The share holding c-22..c-18 (31-62%)
shows a weaker opposite sign (-0.35). At 17 neither shows anything (coverage range 1.09-1.14; ρ -0.25 / +0.22). This fits
"coverage, not lap alignment" at 9; at 17 the schedules don't vary enough in coverage to test it.

**Cost** (`retention_cost.csv`, chunks 2-60): the same as `gap` at each budget. KV at chunk 60 is 6.04 / 10.88 GiB, peak GPU
17.4 / 22.2 GiB, median chunk 377 / 500 ms (`gap`: 376 / 505; per-scene `random` readmit 17: 576 ms and 30.7 GiB host),
with no host memory. The random tie-break is one RNG call per tied step.

**What it means / next.**
- RQ3 answer for Matrix-Game, with the one-schedule caveat now removed: **spread the retained context over all of history.**
  With equal-gap ties broken per scene, the smallest-gap eviction rule covers history exactly as well as before (traced
  `dist_to_kept_mean` 2.47 / 1.11). It gets re-admission's gain at 9 and 17 (eq. `sink_window` ~19 and ~26, i.e. ~2x and ~1.5x
  the GPU cache) and beats irreversible view ranking at 17 by 0.048 (19/20). That is all with valid scene CIs, irreversibly,
  without poses and without host memory.
- Remaining caveats: loops with 20-chunk laps only (the spread rule never looks at the path, but every path here revisits);
  Matrix-Game only; fidelity to the full-history session, not quality. At 9 the re-admission baseline is still two shared
  schedules, and R3 passed there by 0.002.
- Next candidates:
  - `gap` at budget 5 (1+2+2): where does the spread stop paying?
  - non-loop paths, or loops with a different lap length (does spreading help when nothing is revisited, or does it cost
    vs `sink_window`?);
  - per-scene draws at budget 9 readmit (the R3 baseline at 9 is still shared schedules); LingBot at 17.
- *Done in [stage 9](#phase-b-stage-9-where-does-the-spread-stop-paying-gap-per-scene-at-budget-5-matrix-game-b200-2026-11-16):
  `gap` per scene at budget 5. R1 and R2 fail: 2 + 2 slots don't beat `sink_window` 5 late (-0.021 [-0.053, +0.010]).*

## Phase B stage 9: where does the spread stop paying? `gap` per scene at budget 5, Matrix-Game (B200, 2026-11-16)

**Question.** Stages 6-8: the smallest-gap rule (per-scene tie-breaks, stage 8) is worth ~2x the GPU cache at 9 (eq.
`sink_window` ~19) and ~1.5x at 17 (~26). Its gain over `sink_window` at the same budget grew with the budget (-0.110 at 9,
-0.221 at 17). At budget 5, `coverage` 1+2+2 gives up 2 of `sink_window` 1+4's recent chunks for 2 spread slots. Do 2 slots
spread over 60 chunks still pay, and are they still worth a budget doubling?

**Arm.** `coverage` 1+2+2 `spread: gap, per_scene: true` (`gap_scene` 5), the rule version from stage 8, so the scene CI
covers the schedule. No deterministic `gap` 5: at 9 and 17 the two differed by at most ~0.02 (stage 8). Baselines from
`rq2_sweep`: `sink_window` 1+2 (3), 1+4 (5), 1+8 (9).

**Prediction (simulated from the policy alone, irreversibly, for the 20 workload names, before the runs).** Fixed-schedule
`gap` 5 keeps 0, 25, 49, 58, 59 at chunk 60 (test `test_coverage_gap_irreversible_keeps_a_spread`). Ties are rarer than at 9 /
17 (6 of 60 steps on that schedule vs 10 / 15), but an early tie shifts every later choice. So the per-scene kept sets differ
across scenes at 55 of 60 chunks, with 13 distinct sets at chunk 60. Over chunks 45-60, `gap_scene` 5's `dist_to_kept_mean` is
4.49 (scene range 4.11-4.82; fixed schedule 4.81). That compares with 11.20 for `sink_window` 5, 9.43 for `sink_window` 9 and
6.35 for `sink_window` 17. Median age of k is 28.5. It keeps c-20 / any of c-22..c-18 / c-40 in 6% / 27% / 5% of chunks. So
coverage alone says it should beat `sink_window` 5 and 9, but coverage didn't order fidelity among the reaching arms at 9
(stage 3, stage 7), and here the recent window is only 2 chunks (`sink_window` 3 → 5, i.e. 2 more recent chunks, is worth
0.042). If the gain over `sink_window` halves again from 9 to 5, as it did from 17 to 9 (-0.221 → -0.110), it is about -0.055.
`gap_scene` 5 would then land near `sink_window` 9 (0.614 - 0.055 = 0.559 vs 0.561): R1 holds, R2 is on the edge.

**Decision rule (fixed before the runs; chunks 45-60, paired over the 20 scenes, bootstrap 95% CI; both rows in
`fidelity_pairs.csv`):**
- **R1, "the spread still pays at 5"**: `gap_scene` 5 - `sink_window` 5 < 0, CI excludes 0.
- **R2, "worth a budget doubling at 5, as at 9"**: `gap_scene` 5 - `sink_window` 9 has CI upper bound < +0.03 ("matches a
  doubling"; < 0: "more than a doubling"). The margin is one schedule gap, as in stages 7-8. At 9 the same comparison,
  `gap_scene` 9 - `sink_window` 17, is -0.062 [-0.104, -0.015] (more than a doubling); at 17, `gap_scene` 17 - `sink_window`
  33 is +0.110 [+0.079, +0.141] (less than one).
- Outcomes: R1 + R2: 2 spread slots are still worth a doubling, so the spread hasn't stopped paying at 5. R1 alone: it pays at 5
  but less than at 9. The gain shrinks with the budget, and the GPU cache it saves at 5 is less than half. Not R1: at 5, 2
  spread slots don't make up for 2 lost recent chunks, so the rule needs more than 2 slots (it stops paying between 5 and 9).
- Reported, not part of the rule: the equivalent `sink_window` budget; `gap_scene` 5 - `sink_window` 3 (the same 1+2 sink and
  window plus 2 spread slots, next to `sink_window` 5 - 3 = the same 2 slots spent on recent chunks); the gain at 5 vs at 9
  (paired per scene: (`gap_scene` 5 - `sink_window` 5) - (`gap_scene` 9 - `sink_window` 9)); `gap_scene` 9 - 5 (the cost of
  halving); by lap; the slot table; cost.

**Analysis change.** `fidelity_pairs.csv` now also pairs `gap` / `gap_scene` with `sink_window` at the next larger budget
(one doubling up). Rows are only added; on the earlier data they reproduce the stage 7-8 hand-computed rows (`gap` 9 -
`sink_window` 17 = -0.080, `gap_scene` 9 - `sink_window` 17 = -0.062), and every other CSV is byte-identical.

**Runs.** `rq3_retention.yaml` gains `coverage` 1+2+2 `spread: gap, per_scene: true` (20 runs: 20 loops, seed 0, clean; tag
`coverage-k2-per_sceneTrue-sink1-spreadgap-window2`; every earlier tag unchanged, 344 runs still DONE).
2 shards of 10 (`--filter policy=<tag> --shard I/2`), jobs 23046460-61 (11.9 / 10.9 min, each after
`tests/test_kv_swap_matrixgame.py`, 2 passed); scored by job 23046462 (`evaluate.py --scorers fidelity --ref-root
runs/rq2_sweep`, 1.2 min). All 20 complete, 61 chunks each. In every scene the traced kept set at every chunk is exactly the
simulated one; it differs across scenes at 55 of 61 chunks, with 13 distinct sets at chunk 60. `figures/rq3_retention/`
rebuilt (rows only added).

**Results** (LPIPS to the `full` session, mean over 20 scenes; `fidelity_summary.csv`, `fidelity_pairs.csv`):

| | LPIPS 45-60 [95% CI] | eq. `sink_window` budget | ÷ seed spread | Δ vs `sink_window` same budget, 45-60 (scenes closer) | same, 18-60 |
|---|---|---|---|---|---|
| `sink_window` 1+2 (3) | 0.655 | 3 | 2.20 | | |
| `sink_window` 1+4 (5) | 0.614 | 5 | 2.06 | | |
| **`gap_scene` 5** | **0.593 [0.545, 0.632]** | **6.3** | **1.99** | **-0.021 [-0.053, +0.010], 13/20** | -0.043 [-0.076, -0.019], 18/20 |
| `sink_window` 1+8 (9) | 0.561 | 9 | 1.89 | | |
| `gap_scene` 9 (stage 8) | 0.451 | 19.3 | 1.52 | -0.110 [-0.147, -0.071], 19/20 | -0.075 [-0.118, -0.025], 18/20 |
| `gap_scene` 17 (stage 8) | 0.292 | 26.5 | 0.98 | -0.221 [-0.267, -0.179], 20/20 | |

| paired Δ, chunks 45-60 | Δ [95% CI] | scenes first closer | chunks 18-60 | rule |
|---|---|---|---|---|
| `gap_scene` 5 - `sink_window` 5 | **-0.021 [-0.053, +0.010]** | 13/20 | -0.043 [-0.076, -0.019], 18/20 | R1 |
| `gap_scene` 5 - `sink_window` 9 | **+0.031 [-0.020, +0.092]** | 8/20 | +0.052 [+0.007, +0.107], 7/20 | R2 |
| `gap_scene` 5 - `sink_window` 3* (same 1+2 sink and window, + 2 spread slots) | -0.063 [-0.094, -0.035] | 18/20 | -0.093 | |
| `sink_window` 5 - `sink_window` 3 (the same 2 slots on recent chunks) | -0.042 [-0.072, -0.006] | 16/20 | -0.050 | |
| gain at 5 - gain at 9*: (`gap_scene` 5 - `sink_window` 5) - (`gap_scene` 9 - `sink_window` 9) | +0.088 [+0.051, +0.124] | 3/20 | +0.032 [-0.014, +0.073] | |
| `gap_scene` 9 - `gap_scene` 5* (halving from 9 to 5) | -0.141 [-0.188, -0.100] | 20/20 | -0.128 | |
| `gap_scene` 5 - `sink_window` 17* | +0.079 [+0.021, +0.133] | 8/20 | +0.190 | |

\* computed for this note (not in `fidelity_pairs.csv`); script as in stage 8, checked to reproduce stage 8's budget-9 rows.

By lap (mean over chunks 1-20 / 21-40 / 41-60, `gap_scene` 5 minus): `sink_window` 5 -0.040 / -0.057 / -0.024; `sink_window`
9 +0.141 / +0.054 / +0.036; `sink_window` 3 -0.111 / -0.108 / -0.070. At 9 the gain over `sink_window` built up with each lap
(+0.012 / -0.057 / -0.105, stage 8). At 5 it is largest in lap 2 and shrinks in lap 3.

**Decision rule:**
- **R1 fails.** `gap_scene` 5 - `sink_window` 5 = -0.021 [-0.053, +0.010] (13/20 scenes closer): the CI includes 0 in the
  decision window. Over chunks 18-60 the spread is closer (-0.043 [-0.076, -0.019], 18/20), but that is not the window the
  rule was fixed on, and the by-lap means show the gain fading late, not building.
- **R2 fails.** `gap_scene` 5 - `sink_window` 9 = +0.031 [-0.020, +0.092], upper bound well above +0.03. 2 spread slots are
  not worth a budget doubling (eq. `sink_window` 6.3, vs 19.3 from 9 slots).
- **Outcome: not R1.** At 5, 2 spread slots don't make up for 2 lost recent chunks in chunks 45-60. The spread rule stops
  paying between budgets 5 and 9, more abruptly than predicted: its gain over `sink_window` at the same budget shrinks from
  -0.110 at 9 to -0.021 at 5, by 0.088 [0.051, 0.124] (17/20 scenes), not by the half the prediction extrapolated (-0.055).
- The prediction from coverage was wrong. `gap_scene` 5 covers history better than `sink_window` 17 (`dist_to_kept_mean`
  4.49 vs 6.35) and is still 0.079 further from the reference late (`sink_window` 17 closer in 12/20 scenes). So coverage
  doesn't stand in for the recent window: with 2 recent chunks, holding 2 chunks spread over 60 isn't enough. At a fixed budget
  and window it did separate the arms that reach back from those that don't (stages 6-7); what it fails at is comparing
  different windows.

**What the k slots hold** (`retention_slots.csv`, chunks 45-60; all as simulated):

| | median age of k | keeps c-20 / any c-22..c-18 / c-40 | `dist_to_kept_mean` | LPIPS 45-60 |
|---|---|---|---|---|
| `gap_scene` 5 | 28 | 6% / 27% / 5% | 4.49 | 0.593 |
| `gap_scene` 9 | 29 | 9% / 46% / 10% | 2.47 | 0.451 |
| `gap_scene` 17 | 30 | 19% / 89% / 20% | 1.11 | 0.292 |

With 2 slots spaced ~25 chunks apart on 20-chunk laps, a kept chunk is near one lap back in a quarter of the late chunks.

**Cost** (`retention_cost.csv`, chunks 2-60): KV at chunk 60 is 3.63 GiB (as `sink_window` 5), peak GPU 15.0 GiB, median chunk
344 ms, no host memory. `sink_window` 5 in `rq2_sweep` (other jobs, same B200 partition): 3.63 GiB, peak 15.9 GiB, 325 ms. The
19 ms gap (6%) is larger than at 9, where `gap` and `sink_window` took 376 / 380 ms; it is across jobs and not
investigated.

**What it means / next.**
- RQ3 answer for Matrix-Game, with its lower limit: **spread the retained context over all of history, once there are enough
  slots to spread.** With 4 spread slots plus a window of 4 (budget 9) the smallest-gap rule is worth ~2x the GPU cache; with
  2 + 2 (budget 5) it is worth ~1.3x (eq. `sink_window` 6.3), not distinguishable from plain `sink_window` 5 late in the
  session. Where the cache is that small, the recent window matters about as much as reach.
- Caveats: one lap length (20 chunks) and loops only; one split of budget 5 (1+2+2). 1+3+1 or 1+1+3 might split it better,
  and the result says only that 2 + 2 doesn't pay late. Matrix-Game only; fidelity to the full-history session, not quality.
- Next candidates:
  - the window / k split at a small budget (1+3+1, 1+1+3 at 5; does 1+6+2 beat 1+4+4 at 9?);
  - non-loop paths, or loops with a different lap length;
  - per-scene draws at budget 9 readmit; LingBot at 17.
- *Done in [stage 10](#phase-b-stage-10-the-window--k-split-at-budget-5-matrix-game-b200-2026-11-16): 1+1+3 and 1+3+1 at 5.
  Neither beats `sink_window` 5 late (1+1+3: -0.028 [-0.060, +0.001]), and the split moves fidelity by ≤ 0.02.*

## Phase B stage 10: the window / k split at budget 5, Matrix-Game (B200, 2026-11-16)

**Question.** Stage 9: at budget 5, `coverage gap` 1+2+2 (per scene) doesn't beat `sink_window` 1+4 late (-0.021 [-0.053,
+0.010]). Its 2 spread slots cover history better than `sink_window` 17 does but don't make up for 2 lost recent chunks. Was
that the budget or the split? Two other splits of the same 4 non-sink slots: **1+1+3** (one more spread slot, a 1-chunk window)
and **1+3+1** (one more recent chunk, one spread slot).

**Arms.** `coverage` 1+1+3 and 1+3+1, `spread: gap, per_scene: true` (the stage 8-9 rule version, so the scene CI covers the
schedule). Baselines: `gap_scene` 1+2+2 (stage 9), `rq2_sweep` `sink_window` 1+2 (3), 1+4 (5), 1+8 (9).

**Analysis change.** `analysis/rq3_retention.py` keyed arms by (kind, budget), so all three splits would have merged into
`gap_scene` 5. A `coverage` run whose window and k differ is now its own kind with k appended: `gap_scene_k3` = 1+1+3,
`gap_scene_k1` = 1+3+1 (`gap_scene` 5 stays 1+2+2; every earlier `coverage` arm has window = k). Both new kinds are paired with
`sink_window` 5 and 9, with each other and with `gap_scene` 5 (new split minus 1+2+2). On the earlier data every CSV is
byte-identical.

**Prediction (simulated from the policy alone, irreversibly, for the 20 workload names, before the runs; the same simulation
reproduces stage 9's `gap_scene` 5 figures exactly).** Over chunks 45-60:

| | `dist_to_kept_mean` (scene range) | median age of k | keeps c-20 / any c-22..c-18 / c-40 | kept sets differ across scenes / distinct at chunk 60 |
|---|---|---|---|---|
| `sink_window` 1+2 (3) | 12.14 | | | |
| `sink_window` 1+4 (5) | 11.20 | | | |
| `sink_window` 1+8 (9) | 9.43 | | | |
| `gap_scene` 1+3+1 | 10.36 (8.20-10.76) | 49.5 | 0% / 0% / 1% | 55 of 60 chunks / 5 |
| `gap_scene` 1+2+2 (stage 9) | 4.49 (4.11-4.82) | 28 | 6% / 27% / 5% | 55 / 13 |
| `gap_scene` 1+1+3 | 3.48 (3.30-3.61) | 27 | 7% / 33% / 7% | 55 / 16 |

Fixed-schedule `gap` keeps 0, 21, 32, 52, 59 (1+1+3) and 0, 2, 57, 58, 59 (1+3+1) at chunk 60 (tests).

- **1+3+1 doesn't spread.** With k = 1 the smallest-gap rule compares the kept chunk a with the chunk just leaving the window,
  b = c-4. Dropping a leaves a gap of c-4 (back to the sink), dropping b leaves c-3-a. So once a > 1 the newcomer always goes and
  a freezes. Per scene the slot freezes on chunk 2-9 by chunk 6-13 (chunk 2 in 10 scenes, 3 in 6). No myopic rule does better
  with one slot: keeping the slot spread would mean dropping it for c-4 every so often, which leaves worse coverage at that step.
  So 1+3+1 is `sink_window` 1+4 with c-4 swapped for one frozen chunk from the first lap. It keeps one of c-22..c-18 in no late
  chunk. This arm tests "an old chunk vs a 4th recent chunk", not the spread.
- **1+1+3 spreads more** than 1+2+2 (3.48 vs 4.49) and reaches one lap back slightly more often (33% vs 27%), at the cost of c-2.
  Stage 9 showed that coverage doesn't trade against the window, so the simulation doesn't decide this arm. Stage 9's per-slot
  values put it near 1+2+2: 2 spread slots on top of `sink_window` 1+2 were worth -0.063 (~0.03 each), and c-3 + c-4 on top of
  `sink_window` 1+2 were worth -0.042 (~0.02 each). c-2 is probably worth at least as much as c-3 or c-4, and a 3rd spread slot
  probably no more than ~0.03, so 1+1+3 ≈ 1+2+2 ± 0.01 (~0.59). Against `sink_window` 5 that is about -0.02 again: R1 on the
  edge. A 1-chunk window might also cost more than per-slot arithmetic says (nothing in `rq2_sweep` has window 1).
- 1+3+1 ≈ `sink_window` 5 (|Δ| ≲ 0.02), i.e. ~+0.02 vs 1+2+2.

**Decision rule (fixed before the runs; chunks 45-60, paired over the 20 scenes, bootstrap 95% CI; all rows in
`fidelity_pairs.csv`):**
- **R1, "with 3 slots the spread pays at 5"**: `gap_scene_k3` 5 - `sink_window` 5 < 0, CI excludes 0.
- **R2, "the split matters at 5"**: `gap_scene_k3` 5 - `gap_scene` 5 with a CI excluding 0. Negative: the 3rd spread slot is
  worth more than c-2. Positive: c-2 is worth more. CI covering 0: the two splits are not distinguishable.
- **R3, "an old chunk vs a 4th recent chunk"**: `gap_scene_k1` 5 - `sink_window` 5. CI inside ±0.03: equivalent. Upper bound < 0:
  the frozen early chunk beats c-4. Lower bound > 0: c-4 is worth more.
- **R4, "worth a doubling"** (read only if R1 holds): `gap_scene_k3` 5 - `sink_window` 9 has CI upper bound < +0.03, as stage 9's R2.
- Outcomes: **R1** (with or without R4): stage 9's failure was the split, not the budget. At 5 the spread pays once it has 3
  slots and a 1-chunk window, so at small budgets the window should be minimal (next: does 1+2+6 beat 1+4+4 at 9?). **Not R1,
  R2 negative or covering 0**: no split of budget 5 we tried pays late, and the spread stops paying between 5 and 9 whatever the
  split. **Not R1, R2 positive**: at small budgets the window is worth more than spread slots (next: does 1+6+2 beat 1+4+4 at 9?).
  R3 is reported alongside. Two new arms and four comparisons, with no multiplicity correction, as in the earlier stages.
- Reported, not part of the rule: the equivalent `sink_window` budget; chunks 18-60; `gap_scene_k1` 5 - `gap_scene` 5 and
  `gap_scene_k1` 5 - `gap_scene_k3` 5; by lap; the slot table; cost.

**Runs.** `rq3_retention.yaml` gains `coverage` 1+1+3 and 1+3+1 `spread: gap, per_scene: true` (40 runs: 20 loops, seed 0,
clean; tags `coverage-k3-per_sceneTrue-sink1-spreadgap-window1`, `coverage-k1-per_sceneTrue-sink1-spreadgap-window3`; every
earlier tag unchanged, 364 runs still DONE). 4 shards of 10 (`--filter policy=<2 tags> --shard I/4`), jobs 23054742-45
(11.4-12.3 min, each after `tests/test_kv_swap_matrixgame.py`, 2 passed); scored by job 23054746 (`evaluate.py --scorers
fidelity --ref-root runs/rq2_sweep`, 1.6 min). All 40 complete, 61 chunks each. In every scene the traced kept set at every
chunk is exactly the simulated one. It differs across scenes at 55 of 61 chunks for both splits, with 16 (1+1+3) / 5 (1+3+1)
distinct sets at chunk 60. `figures/rq3_retention/` rebuilt (rows only added).

**Results** (LPIPS to the `full` session, mean over 20 scenes; `fidelity_summary.csv`, `fidelity_pairs.csv`):

| | LPIPS 45-60 [95% CI] | eq. `sink_window` budget | Δ vs `sink_window` 5, 45-60 (scenes closer) | same, 18-60 |
|---|---|---|---|---|
| `sink_window` 1+2 (3) | 0.655 | 3 | | |
| `sink_window` 1+4 (5) | 0.614 | 5 | | |
| **`gap_scene_k1` 1+3+1** | **0.606 [0.569, 0.637]** | **5.4** | **-0.008 [-0.028, +0.014], 11/20** | -0.027 [-0.048, -0.008], 13/20 |
| `gap_scene` 1+2+2 (stage 9) | 0.593 [0.545, 0.632] | 6.3 | -0.021 [-0.053, +0.010], 13/20 | -0.043 [-0.076, -0.019], 18/20 |
| **`gap_scene_k3` 1+1+3** | **0.585 [0.541, 0.626]** | **6.9** | **-0.028 [-0.060, +0.001], 14/20** | -0.057 [-0.088, -0.031], 17/20 |
| `sink_window` 1+8 (9) | 0.561 | 9 | | |

| paired Δ, chunks 45-60 | Δ [95% CI] | scenes first closer | chunks 18-60 | rule |
|---|---|---|---|---|
| `gap_scene_k3` 5 - `sink_window` 5 | **-0.028 [-0.060, +0.001]** | 14/20 | -0.057 [-0.088, -0.031], 17/20 | R1 |
| `gap_scene_k3` 5 - `gap_scene` 5 (1+1+3 - 1+2+2) | **-0.007 [-0.023, +0.009]** | 11/20 | -0.014 [-0.029, +0.001], 13/20 | R2 |
| `gap_scene_k1` 5 - `sink_window` 5 | **-0.008 [-0.028, +0.014]** | 11/20 | -0.027 [-0.048, -0.008], 13/20 | R3 |
| `gap_scene_k3` 5 - `sink_window` 9 | +0.024 [-0.025, +0.083] | 9/20 | +0.039 [-0.007, +0.098], 7/20 | (R4, not read) |
| `gap_scene_k1` 5 - `gap_scene` 5 (1+3+1 - 1+2+2) | +0.014 [-0.020, +0.042] | 5/20 | +0.017 [-0.002, +0.036], 5/20 | |
| `gap_scene_k1` 5 - `gap_scene_k3` 5 | +0.021 [-0.013, +0.051] | 7/20 | +0.030 [+0.006, +0.050], 5/20 | |
| `gap_scene_k1` 5 - `sink_window` 9 | +0.045 [+0.005, +0.088] | 6/20 | +0.069 | |
| `gap_scene_k3` 5 - `sink_window` 3* (1+1 + 3 spread slots) | -0.070 [-0.104, -0.033] | 18/20 | -0.107 | |
| `gap_scene_k3` 5 - `sink_window` 17* | +0.072 [+0.020, +0.125] | 6/20 | +0.176 | |

\* computed for this note (not in `fidelity_pairs.csv`). The script reproduces the `fidelity_pairs.csv` rows above exactly.

By lap (mean over chunks 1-20 / 21-40 / 41-60, minus `sink_window` 5): 1+1+3 -0.055 / -0.068 / -0.036, 1+2+2 -0.040 / -0.057 /
-0.024 (stage 9), 1+3+1 -0.022 / -0.040 / -0.011. All three splits have the same shape: largest gain in lap 2, fading in lap 3.
They differ by a near-constant offset: 1+1+3 - 1+2+2 = -0.014 / -0.011 / -0.012.

**Decision rule:**
- **R1 fails**, narrowly. `gap_scene_k3` 5 - `sink_window` 5 = -0.028 [-0.060, +0.001] (14/20): the upper bound is just above 0.
  Over chunks 18-60 it is clearly closer (-0.057 [-0.088, -0.031], 17/20), as 1+2+2 was, but that is not the decision window.
- **R2 covers 0.** 1+1+3 - 1+2+2 = -0.007 [-0.023, +0.009] (11/20). The 3rd spread slot and c-2 are worth about the same; the
  two splits are not distinguishable late (the by-lap offset, ~0.012 in every lap, is consistent but small).
- **R3: equivalent.** 1+3+1 - `sink_window` 5 = -0.008 [-0.028, +0.014], inside ±0.03. One chunk from the start of lap 1,
  frozen, does as well late as the 4th recent chunk c-4.
- R4 is not read (R1 fails). For the record, 1+1+3 - `sink_window` 9 = +0.024 [-0.025, +0.083].
- **Outcome: not R1, R2 covering 0.** No split of budget 5 we tried beats `sink_window` 5 in chunks 45-60, so the spread stops
  paying between 5 and 9 whatever the split. Stage 9's failure was the budget, not the 1+2+2 split.
- Both predictions held: 1+1+3 ≈ 1+2+2 ± 0.01 (-0.007, ~0.59 predicted, 0.585 observed) and 1+3+1 ≈ `sink_window` 5 (-0.008).

**What the k slots hold** (`retention_slots.csv`, chunks 45-60; all as simulated):

| | median age of k | keeps c-20 / any c-22..c-18 / c-40 | `dist_to_kept_mean` | LPIPS 45-60 |
|---|---|---|---|---|
| `gap_scene_k1` 1+3+1 | 49.5 | 0% / 0% / 0.6% | 10.36 | 0.606 |
| `gap_scene` 1+2+2 | 28 | 6% / 27% / 5% | 4.49 | 0.593 |
| `gap_scene_k3` 1+1+3 | 27 | 7% / 33% / 7% | 3.48 | 0.585 |

At a fixed budget and rule, fidelity orders with coverage across the three splits (3.48 < 4.49 < 10.36 ↔ 0.585 < 0.593 <
0.606). But the spread is 0.021 for a 3x range of coverage, against 0.110 for the same rule at 9 vs `sink_window` 9. Coverage
moves fidelity at 5, but not by enough to matter late.

**Cost** (`retention_cost.csv`, chunks 2-60): KV at chunk 60 3.63 GiB, peak GPU 15.0 GiB for all three splits (as `sink_window`
5), no host memory. Median chunk 330 (1+1+3) / 347 (1+3+1) / 344 ms (1+2+2). These are across jobs on the same partition and
not investigated.

**What it means / next.**
- RQ3 answer for Matrix-Game, lower limit confirmed: the spread rule needs room. At budget 5, giving the 4 non-sink slots 3 / 2
  / 1 to the spread puts fidelity in chunks 45-60 within 0.03 of `sink_window` 5, and none of the splits is distinguishable from
  it there. The split hardly matters (0.021 from 1+3+1 to 1+1+3). Over chunks 18-60 every split with ≥ 2 spread slots is
  clearly closer than `sink_window` 5 (-0.04 to -0.06); the gain fades in lap 3 at every split.
- A frozen chunk from the start of lap 1 is as good as c-4 late, and better over chunks 18-60 (-0.027, 13/20). Old context is
  not worthless at 5; a 4th recent chunk just isn't worth much either.
- Caveats: Matrix-Game only, loops with 20-chunk laps, fidelity to the full-history session. R1 missed by 0.001 at the upper
  bound, so "no split pays" means "not shown at 20 scenes", not "the gain is 0".
- Next candidates:
  - **other path shapes (the main open caveat; recommended next).** Every phase B result is on 20-chunk loops that revisit.
    The cheap first test is the 5 out-and-back scenes (`rq2_oab_*`, 241 chunks), which already have Matrix-Game `full` and
    `sink_window` references in `rq2_sweep`, so only the `gap_scene` arms are new (e.g. budgets 9 and 17). It has 5 scenes
    (wide CIs), ~4x longer runs, and still a revisiting path. A path that never revisits needs new workloads and `full`
    references. **Before fixing a rule there**: `analysis/rq3_retention.py` assumes the rq2 loops (`prepare` / `_trace_kinds`
    keep only workloads starting `rq2_loop`; `LAP = 20`, `N_CHUNKS = 61`; `late_from` 45 and `common_from` 18 are loop
    chunk numbers). Make the decision window and lap structure per workload set, keeping the loop CSVs byte-identical;
  - the split at 9 (1+2+6 or 1+6+2 vs 1+4+4): at 5 the split moved fidelity by ≤ 0.02; is it larger where the spread pays?
  - per-scene draws at budget 9 readmit; LingBot at 17.
- *Done in [stage 11](#phase-b-stage-11-the-spread-rule-on-out-and-back-paths-matrix-game-budgets-9-and-17-b200-2026-11-17):
  the 5 out-and-back scenes. Neither rule holds in the return window (gap 9: +0.010; gap 17: -0.060, 3/5), but gap 17 is
  closer over 18-240 in 5/5 scenes (-0.116).*
- Tools for the workflow (stages 8-10): `scripts/rq3/simulate_kept.py` (pre-run prediction from the policy alone: coverage,
  slot ages, lap alignment, schedule spread across scenes, for any pose-free policy), `scripts/rq3/check_runs.py` (post-run:
  pairs not in `fidelity_pairs.csv` with by-lap means; traced kept sets vs the simulation). Both default to the rq2 loops
  (61 chunks, 20-chunk laps) and need `--chunks` / `--lap` / `--late-from` elsewhere.

## Phase B stage 11: the spread rule on out-and-back paths, Matrix-Game budgets 9 and 17 (B200, 2026-11-17)

**Question.** Stages 6-10 all ran on the 20 rq2 loops: 61 chunks, 3 laps of 20, every chunk revisiting one 20 and 40 back.
Is "spread the retained chunks over all of history" a property of the rule, or of that path? This is the cheap first test
on another path shape: the 5 rq2 out-and-back scenes (`rq2_oab_*`, 241 chunks: a still chunk, out 20 / back 20 (chunks
1-40), out 100 / back 100 (41-140 / 141-240); `configs/workloads/rq2_revisit.yaml`). Their Matrix-Game `full` references and
`sink_window` 3-33 runs already exist in `rq2_sweep`, so only the spread arms are new. The path still revisits: on the long
return, chunk c retraces chunk 280-c. But the session is 4x longer, so the same budget spreads 4x thinner, and there are no
laps.

**Arms** (`configs/experiments/rq3_retention_oab.yaml`, 15 runs): `coverage` 1+4+4 and 1+8+8 `spread: gap, per_scene: true`
(`gap_scene` 9 / 17, the stage 8 rule version, same tags as on the loops), and `full` seed 1 on the 5 scenes (the seed
spread of the full-history session on these paths, which the loops showed is the level a policy can reach: `gap_scene` 17
there is 0.98 of it). Baselines from `rq2_sweep`: `sink_window` 1+2 ... 1+32.

**Analysis change.** `analysis/rq3_retention.py` no longer assumes the loops; its defaults still do (every loop CSV
byte-identical, the figure too). Options: `workloads` (the name prefix of the set analysed), windows from
`common_from` / `late_from` to the set's last chunk (labels "141-240"), `lap: null` (no laps: the slot table's one-lap-back
columns are replaced by the share of chunks keeping a same-pose chunk ≥ 16 chunks back from the workload's revisit pairs, one
within ±2, and the distance from the nearest one to the kept set; short back-and-forth swings that the window holds anyway
don't count), and `ci: t`. With 5 scenes a percentile bootstrap CI excludes 0 whenever all 5 scenes agree in sign, so this
set uses Student t intervals (df 4, about 1.6x wider). New figure entry `rq3_retention_oab` (`figures/rq3_retention_oab/`).
`scripts/rq3/simulate_kept.py --lap 0` and `check_runs.py --workloads rq2_oab --segments 1,41,141 --ci t` do the same for the
pre- / post-run checks; both reproduce stages 9-10 on the loops.

**The baselines on these paths** (`rq2_sweep`, Matrix-Game, LPIPS to `full`; mean over 5 scenes):

| `sink_window` budget | 1-40 | 41-140 | **141-240** | loops 45-60 (for comparison) |
|---|---|---|---|---|
| 3 | 0.622 | 0.755 | 0.785 | 0.655 |
| 5 | 0.554 | 0.694 | 0.704 | 0.614 |
| 9 | 0.351 | 0.538 | 0.484 | 0.561 |
| 17 | 0.146 | 0.542 | 0.411 | 0.513 |
| 33 | 0.008 | 0.389 | 0.402 | 0.182 |

The curve has a different shape from the loops'. The large step is 5 → 9, with the window at 4 vs 8 (141-240: +0.221 [+0.096,
+0.345], 5/5 scenes, t CI), and 17 → 33 is worth nothing on the return (+0.009 [-0.047, +0.065]), though it is worth 0.15 on
the way out. On the loops it is the other way round: 5 → 9 is worth 0.053, and 17 → 33 (once the window holds more than a
lap) 0.33. Scene-to-scene spread of a paired difference is ~0.05-0.1 LPIPS here. So with 5 scenes, a t CI is ±0.06-0.12:
a loop-sized effect (-0.11 at 9) is about at the limit of what 5 scenes can show.

**Decision window: chunks 141-240**, the return of the long leg. Every budget has diverged long before (`sink_window` 33 at
chunk 36). It is the last 100 chunks, and every chunk in it retraces one 2-200 chunks back. Reported alongside: 18-240 (from
when the largest new budget, 17, starts evicting) and the means per segment (1-40 / 41-140 / 141-240).

**Prediction (simulated from the policy alone, irreversibly, for the 5 workload names, before the runs; chunks 141-240).**

| | `dist_to_kept_mean` (scene range) | median age of k | keeps a same-pose chunk ≥ 16 back / one ±2 | nearest of them to the kept set |
|---|---|---|---|---|
| `sink_window` 9 | 43.7 | | 1% / 3% | 47.4 |
| `sink_window` 17 | 40.0 | | 2% / 5% | 43.6 |
| `sink_window` 33 | 33.0 | | 12% / 15% | 36.4 |
| `gap_scene` 9 (1+4+4) | 10.2 (9.8-10.6) | 97 | 5% / 21% | 7.8 |
| `gap_scene` 17 (1+8+8) | 5.2 (5.2-5.3) | 99 | 9% / 38% | 4.2 |

Fixed-schedule `gap` keeps 0, 52, 102, 151, 202 (+ c-4..c-1) at 9 and 0, 16, 38, 72, 100, 119, 140, 167, 200 (+ c-8..c-1) at
17 at chunk 240 (test). Kept sets differ across scenes at 231 / 223 of 240 chunks, all 5 distinct at chunk 240. Relative to
`sink_window` the spread covers history as much better as on the loops (43.7 / 10.2 = 4.3x at 9; loops 3.8x). In absolute
terms it is 4x coarser: `gap_scene` 9 and 17 leave 10 and 5 chunks to the nearest kept one. That is coarser than `gap_scene`
5 on the loops (4.5), which did not pay late (stage 9).

The loops give two readings that disagree here:
- *The relative gain carries over* (gap minus `sink_window` at the same budget, loops: -0.110 at 9, -0.221 at 17): `gap_scene`
  9 ≈ 0.37, `gap_scene` 17 ≈ 0.19. The latter is far below `sink_window` 33 (0.40), and probably below the seed spread.
- *The slots cost what they cost on these paths*: `gap_scene` 9 is `sink_window` 5 plus 4 spread slots, and here c-5..c-8
  are worth 0.22, not 0.05. On the loops, 4 spread slots on top of `sink_window` 5 were worth -0.163. That gives 0.70 - 0.16 ≈
  0.54, worse than `sink_window` 9 (0.484). `gap_scene` 17 is `sink_window` 9 plus 8 slots, worth -0.269 on the loops, so
  ≈ 0.22, again unless the seed spread is in the way.

Best guess: **at 9 no gain** (`gap_scene` 9 - `sink_window` 9 between 0 and +0.06: the 4-chunk window is where these paths'
curve is steepest, and 4 slots over ~200 chunks are thin). **At 17 a gain bounded by the seed spread**: if the seed spread
on these paths is near `sink_window` 17's 0.41 (17 ≈ 33 suggests a floor there), Δ ≈ -0.02. If it is well below, the loop
pattern (Δ ≈ -0.1 or more) is possible.

**Decision rule (fixed before the runs; chunks 141-240, paired over the 5 scenes, t 95% CI, df 4; rows in
`figures/rq3_retention_oab/fidelity_pairs.csv`):**
- **R1, "the spread pays at 9 on these paths"**: `gap_scene` 9 - `sink_window` 9 < 0, t CI excludes 0.
- **R2, "the spread pays at 17 on these paths"**: `gap_scene` 17 - `sink_window` 17 < 0, t CI excludes 0.
- For each rule that fails: if the mean is ≤ -0.03 with ≥ 4/5 scenes closer, read "same direction as on the loops, not
  shown with 5 scenes" (next: more out-and-back scenes). Otherwise read "no sign of the spread effect at that budget on these
  paths".
- **Room guard for R2** (fixed now): if `sink_window` 17's mean over 141-240 is within 0.03 of the ceiling (`full` seed 1
  vs seed 0, same window) or below it, a failed R2 reads "no room above the seed spread", not "no effect".
- Outcomes: **R1 + R2**: the spread rule is not specific to the 20-chunk loops; it pays on a 4x longer path that revisits at
  every gap. **R2 only**: on long paths the spread needs more than 4 slots, i.e. it pays where slots per chunk of history
  are enough (at 9 here, 4 slots over 200 chunks is fewer per chunk than budget 5 on the loops). **Neither, without the
  room guard**: on these paths, recent chunks are worth more than spread ones at both budgets, and stages 6-10 are a
  statement about the loops. Two comparisons, no multiplicity correction, as before.
- Reported, not part of the rule: eq. `sink_window` budget (the curve runs 3-33 here; above 33 = "beyond the curve");
  18-240; by segment; `gap_scene` 9 - `sink_window` 17 and `gap_scene` 17 - `sink_window` 33 (one doubling up); bootstrap CIs
  for comparison; the slot table; cost.

**Runs.** 15 runs (5 scenes, seed 0 for the gap arms, seed 1 for `full`, clean) in 4 shards (`--shard I/4` over the whole
experiment), jobs 23087819-22 (22.3 / 22.7 / 29.1 / 19.8 min, each after `tests/test_kv_swap_matrixgame.py`, 2 passed); scored
by job 23087823 (`evaluate.py runs/rq3_retention_oab --scorers fidelity --ref-root runs/rq2_sweep`, then the same with
`--ref-seed 0` for the seed-1 runs; 2.0 min). All 15 complete, 241 chunks each. In every scene the traced kept set at every
chunk is exactly the simulated one, and it differs across scenes at 231 / 223 of 241 chunks (9 / 17), all 5 distinct at chunk
240. In scenes 103, 141 and 151, chunk 140 (the turnaround of the long leg, which pairs with no other chunk) has no keyframe,
in these runs as in `rq2_sweep`. The analysis keeps only chunks every scene has (`common_chunks`; nothing changes on the
loops), so chunk 140 is left out everywhere. That moves the 18-240 values in the 4th decimal and leaves the decision window untouched. `figures/rq3_retention_oab/` built.

**Results** (LPIPS to the `full` session, mean over 5 scenes, t 95% CI; `fidelity_summary.csv`, `fidelity_pairs.csv`):

| | LPIPS 141-240 [t CI] | eq. `sink_window` budget | ÷ seed spread | LPIPS 18-240 | eq. budget 18-240 |
|---|---|---|---|---|---|
| `sink_window` 5 | 0.704 | 5 | 2.76 | 0.695 | 5 |
| `sink_window` 9 | 0.484 [0.417, 0.550] | 9 | 1.90 | 0.511 | 9 |
| **`gap_scene` 9 (1+4+4)** | **0.494 [0.328, 0.660]** | **8.8** | **1.94** | 0.479 | 12.8 |
| `sink_window` 17 | 0.411 [0.326, 0.495] | 17 | 1.61 | 0.453 | 17 |
| `sink_window` 33 | 0.402 [0.320, 0.483] | 33 | 1.57 | 0.356 | 33 |
| **`gap_scene` 17 (1+8+8)** | **0.350 [0.314, 0.387]** | **> 33** | **1.37** | 0.337 | > 33 |
| ceiling: `full` seed 1 | 0.255 [0.101, 0.409] | | 1 | 0.329 | |

| paired Δ, t 95% CI | chunks 141-240 | scenes first closer | chunks 18-240 | by segment 1-40 / 41-140 / 141-240 | rule |
|---|---|---|---|---|---|
| `gap_scene` 9 - `sink_window` 9 | **+0.010 [-0.106, +0.127]** | 2/5 | -0.032 [-0.163, +0.098], 2/5 | -0.082 / -0.053 / +0.010 | R1 |
| `gap_scene` 17 - `sink_window` 17 | **-0.060 [-0.147, +0.027]** | 3/5 | -0.116 [-0.166, -0.066], 5/5 | -0.044 / -0.182 / -0.060 | R2 |
| `gap_scene` 9 - `sink_window` 17 (one doubling up) | +0.084 [-0.094, +0.261] | 2/5 | +0.026 | | |
| `gap_scene` 17 - `sink_window` 33 (one doubling up) | -0.051 [-0.129, +0.027] | 4/5 | -0.019 [-0.081, +0.042], 3/5 | +0.093 / -0.029 / -0.051 | |
| `gap_scene` 9 - `sink_window` 5* (same 1+4 sink and window, + 4 spread slots) | -0.210 [-0.451, +0.030] | 4/5 | -0.216, 5/5 | -0.285 / -0.208 / -0.210 | |
| `gap_scene` 17 - `sink_window` 9* (same 1+8, + 8 spread slots) | -0.133 [-0.181, -0.085] | 5/5 | -0.174, 5/5 | -0.250 / -0.178 / -0.133 | |
| `gap_scene` 17 - `gap_scene` 9* | -0.144 [-0.303, +0.015] | 4/5 | -0.142 | | |

\* computed for this note with `check_runs.py` (not in `fidelity_pairs.csv`; it reproduces the rows that are). With the
loop stages' bootstrap the two rule rows would read +0.010 [-0.062, +0.082] and -0.060 [-0.114, -0.006]: R2 would have passed
on that interval, which is why the t interval was fixed for 5 scenes.

Per scene (chunks 141-240):

| scene | `sink_window` 9 | `gap_scene` 9 | `sink_window` 17 | `gap_scene` 17 | `sink_window` 33 | `full` seed 1 |
|---|---|---|---|---|---|---|
| 83 | 0.416 | 0.431 | 0.438 | **0.304** | 0.379 | 0.246 |
| 103 | 0.510 | 0.574 | 0.330 | 0.340 | 0.388 | 0.180 |
| 141 | 0.551 | 0.686 | 0.483 | **0.378** | 0.471 | 0.277 |
| 151 | 0.446 | **0.357** | 0.454 | **0.363** | 0.460 | 0.449 |
| 168 | 0.495 | **0.423** | 0.347 | 0.366 | 0.310 | 0.122 |

**Decision rule:**
- **R1 fails.** `gap_scene` 9 - `sink_window` 9 = +0.010 [-0.106, +0.127], 2/5 scenes closer. The mean is above -0.03: **no
  sign of the spread effect at 9 on these paths.** Scenes go both ways (-0.089 to +0.135). The by-segment means show a gain on
  the way out (-0.082 / -0.053) that is gone on the return.
- **R2 fails.** `gap_scene` 17 - `sink_window` 17 = -0.060 [-0.147, +0.027]. The mean is ≤ -0.03, but only 3/5 scenes are
  closer, so the pre-set reading is "no sign of the spread effect at 17", not "same direction, not shown".
  Per chunk (`fidelity.png`, bottom row), its gain over `sink_window` 17 peaks at about -0.25 around chunks 50-90, early
  on the long leg out, and settles near -0.06 from ~150 on. The decision window sits where the gain has mostly faded.
- **Room guard not triggered.** The seed spread on these paths over 141-240 is 0.255, 0.155 below `sink_window` 17. There is
  room; scene 151 is the exception (its seed spread, 0.449, is above every arm).
- **Outcome: neither R1 nor R2, no room guard.** By the pre-set rule: on these paths, at both budgets, the spread doesn't
  beat recent chunks in the return window. As fixed before the runs, that makes stages 6-10 a statement about the loops.
- **But at 17 the rule's verdict is narrower than it sounds.** These are reported, not part of the rule. Over 18-240,
  `gap_scene` 17 is closer in every scene (-0.116 [-0.166, -0.066]), and on the long leg out by -0.182. In the return window
  it is closer than `sink_window` 33 in 4/5 scenes (-0.051), so its equivalent budget is beyond the end of the curve both
  late and over 18-240. `gap_scene` 17 lands at 0.30-0.38 in every scene. The two scenes where it isn't closer than
  `sink_window` 17 (103, 168) are the two where `sink_window` 17 is already that low (0.33-0.35, vs 0.44-0.48 in the others;
  exploratory, post hoc). So at 17 the spread does help on these paths. It
  just isn't shown in the 100-chunk return window with 5 scenes, where the scene spread is as large as the effect.
- Predictions: **at 9, right** (no gain: predicted 0 to +0.06, observed +0.010; `gap_scene` 9 at 0.494 sits near the "slots
  cost what they cost" reading, 0.54, not the "relative gain carries over" one, 0.37). **At 17, the size was about right but
  the reason was wrong** (predicted ≈ -0.02 "bounded by the seed spread", observed -0.060). The seed spread is not near 0.41:
  at 0.255 it is *lower* than on the loops (0.297), and `sink_window` 17 ≈ 33 on the return is not a floor. Neither loop
  reading came close for 17 (both said ≈ 0.2; observed 0.350).

**What the k slots hold** (`retention_slots.csv`, chunks 141-240; as simulated):

| | median age of k | keeps a same-pose chunk ≥ 16 back / one ±2 | nearest of them to the kept set | `dist_to_kept_mean` | LPIPS 141-240 |
|---|---|---|---|---|---|
| `gap_scene` 9 | 97 | 5% / 21% | 7.8 | 10.2 | 0.494 |
| `gap_scene` 17 | 99 | 9% / 38% | 4.2 | 5.2 | 0.350 |

**Cost** (`retention_cost.csv`, chunks 2-240): `gap_scene` 9 / 17 hold 6.04 / 10.88 GiB of KV at chunk 240 (as `sink_window` 9 /
17), peak GPU 17.5 / 22.3 GiB, median chunk 375 / 498 ms, as on the loops (376-377 / 500-505 ms). `full` seed 1: 145.7 GiB of KV
at chunk 240, peak 157.1 GiB, 2111 ms per chunk; it fits 241 chunks on a B200 but not much more (it OOMs at 273, RQ1).

**What it means / next.**
- RQ3 answer for Matrix-Game, qualified by path: **spreading the retained context over history is not a free win
  everywhere.** On the out-and-back paths, the 4-chunk window of 1+4+4 costs as much as its 4 spread slots gain (budget 9: no
  gain, scenes both ways), because there c-5..c-8 are worth 4x what they are on the loops. With 8 + 8 slots (budget 17) the
  spread helps over the session as a whole (-0.116, 5/5 over 18-240; beyond `sink_window` 33). On the 100-chunk return it is
  not shown (-0.060, 3/5), so "beats `sink_window` at 17" holds on the loops and over these whole sessions, but not in the
  window fixed for this stage.
- The `sink_window` curve and the spread's value depend on the path. The loops (20-chunk laps, 61 chunks) reward reach. The
  long out-and-back paths reward a window of ≥ 8 first, and reach on top of that. A deployable rule would size the window
  first and give the spread what is left: 1+8+8 is better than 1+4+4 by 0.144 here (4/5).
- Caveats: 5 scenes (t CIs ±0.04-0.18), one seed, Matrix-Game only, fidelity to the full-history session, not quality. Both
  paths revisit.
- Next candidates:
  - **more out-and-back scenes** if the budget-17 question matters (R2's -0.060 with 3/5 is the case: at 5 scenes the scene
    spread is as large as the effect). Each new scene needs a Matrix-Game `full` reference (~9 min at 241 chunks) and
    `sink_window` 9 / 17 / 33 (~7 min), plus ~4 min of gap arms; 15 more scenes ≈ 5 B200-h;
  - the window / k split at 17 on these paths (1+12+4 vs 1+8+8): does a longer window plus a few spread slots beat both?;
  - a path that never revisits (needs new workloads and `full` references); the split at 9 on the loops; per-scene
    draws at budget 9 readmit; LingBot at 17.
- *Done in [stage 12](#phase-b-stage-12-the-window--k-split-at-17-on-the-out-and-back-paths-matrix-game-b200-2026-11-18):
  the split at 17 here. 1+4+12 is the best (0.319 vs 1+8+8 0.350, 4/5; -0.069 over 18-240), 1+12+4 the worst of the three
  splits: at 17 the spread should get more slots, not the window.*

## Phase B stage 12: the window / k split at 17 on the out-and-back paths, Matrix-Game (B200, 2026-11-18)

**Question.** Stage 11 read the out-and-back scenes as "size the window first, give the spread what is left". On the
return of the long leg, c-5..c-8 are worth 0.22 (`sink_window` 9 - 5), c-9..c-16 only 0.07 (17 - 9), and c-17..c-32 nothing
(33 - 17, +0.009). So at budget 17, is 1+8+8 the right split, or would a longer window with fewer spread slots (**1+12+4**)
or a shorter one with more (**1+4+12**) do better? This is the stage 10 question (the split at 5 on the loops, where it
hardly mattered: ≤ 0.02) on paths where the window is worth much more.

**Arms** (`configs/experiments/rq3_retention_oab.yaml` gains 2 policies, 10 runs: 5 scenes, seed 0, clean): `coverage`
1+12+4 and 1+4+12 `spread: gap, per_scene: true` (tags `coverage-k4-per_sceneTrue-sink1-spreadgap-window12`,
`coverage-k12-per_sceneTrue-sink1-spreadgap-window4`; the 15 stage 11 runs keep their tags and stay DONE). Baselines:
`gap_scene` 17 = 1+8+8 and `gap_scene` 9 = 1+4+4 (stage 11), `rq2_sweep` `sink_window` 1+8 / 1+16 / 1+32, `full` seed 1.

**Analysis change.** Two new kinds as in stage 10: `gap_scene_k4` (1+12+4) and `gap_scene_k12` (1+4+12); `gap_scene` 17
stays 1+8+8. `pairs` then gives each vs `sink_window` 17 and 33, vs `gap_scene` 17 and vs each other. Every loop and
out-and-back CSV is byte-identical on the existing data. Test: the kinds, budgets and rule rows.

**Prediction (simulated from the policy alone, irreversibly, for the 5 workload names, before the runs; chunks 141-240;
`simulate_kept.py --chunks 241 --late-from 141 --lap 0`).**

| | `dist_to_kept_mean` (scene range) | median age of k | keeps a same-pose chunk ≥ 16 back / one ±2 | nearest of them to the kept set |
|---|---|---|---|---|
| `sink_window` 17 (1+16) | 40.0 | | 2% / 5% | 43.6 |
| `gap_scene_k4` 17 (1+12+4) | 9.29 (9.14-9.69) | 102 | 5% / 21% | 7.5 |
| `gap_scene` 9 (1+4+4, stage 11) | 10.2 (9.8-10.6) | 97 | 5% / 21% | 7.8 |
| `gap_scene` 17 (1+8+8, stage 11) | 5.22 (5.19-5.28) | 99 | 9% / 38% | 4.2 |
| `gap_scene_k12` 17 (1+4+12) | 3.74 (3.70-3.79) | 96 | 13% / 52% | 2.8 |

Fixed-schedule `gap` at chunk 240 (tests): 1+12+4 keeps 0, 52, 102, 151, 202, the same spread chunks as 1+4+4; 1+4+12 keeps
0, 16, 36, 52, 64, 78, 98, 122, 137, 152, 171, 190, 213. Per scene, the kept sets differ at 223 of 240 chunks for both, with
5 distinct sets at chunk 240. So **1+12+4 is 1+4+4 plus c-5..c-12**: its spread slots cover history like gap 9's, and
1+12+4 - `gap_scene` 9 (reported) prices 8 more recent chunks behind 4 spread slots. 1+4+12 covers history best (3.7) and
keeps a same-pose chunk within ±2 for half of the return, but with a 4-chunk window.

Per-slot arithmetic from stage 11 (chunks 141-240, `check_runs.py`): c-5..c-8 on `sink_window` 5 = -0.221; 4 spread slots on
`sink_window` 5 = -0.210; c-9..c-16 on `sink_window` 9 = -0.073; 8 spread slots on `sink_window` 9 = -0.133; c-5..c-8 plus 4
spread slots on 1+4+4 (gap 17 - gap 9) = -0.144. The parts are strongly sub-additive: c-5..c-8 and 4 spread slots are each
worth ~0.2 alone, but together only ~0.14 more than either.
- **1+12+4**: from 1+4+4 (0.494), c-5..c-12 alone would be worth ~0.26; at the sub-additivity just seen, about half of that
  → ~0.36. From `sink_window` 17 (0.411): drop c-13..c-16 (~+0.02), add 4 spread slots behind a 12-window (less than the
  first 4 of 8 behind a 1+8 window, ~-0.05 to -0.08) → 0.36-0.39. **Guess ~0.37: 1+12+4 - 1+8+8 ≈ +0.02 (0 to +0.04),
  1+12+4 - `sink_window` 17 ≈ -0.04.**
- **1+4+12**: 1+8+8 with c-5..c-8 swapped for 4 more spread slots. At 9 the same swap was a wash (1+4+4 ≈ 1+8, +0.010),
  but there it was the first 4 spread slots. Here they are the 9th-12th, which bring the nearest kept chunk from 5.2 to
  3.7 chunks, while c-5..c-8 is the steepest step of these paths' window curve. **Guess ~0.40: 1+4+12 - 1+8+8 ≈ +0.05
  (+0.01 to +0.08), ≈ `sink_window` 17.**
- So 1+8+8 should be at or near the best of the three, with 1+12+4 close behind and 1+4+12 behind both. With 5 scenes (t CIs
  ±0.05-0.12 on these paired differences) **we expect R1 and R2 to fail** and the split curve to be flat within what 5 scenes
  can show, except perhaps 1+4+12's loss. Room: in this window 1+8+8 is 0.095 above the seed spread (0.350 vs 0.255). Over
  18-240 it is at the seed spread (0.337 vs 0.329), so a split can only lose there.

**Decision rule (fixed before the runs; chunks 141-240 as in stage 11, paired over the 5 scenes, t 95% CI, df 4; rows in
`figures/rq3_retention_oab/fidelity_pairs.csv`):**
- **R1, "a longer window with 4 spread slots beats 1+8+8"**: `gap_scene_k4` 17 - `gap_scene` 17 < 0, CI excludes 0.
- **R2, "12 spread slots behind a 4-chunk window beat 1+8+8"**: `gap_scene_k12` 17 - `gap_scene` 17 < 0, CI excludes 0.
- **R3, "4 spread slots pay behind a 12-chunk window"**: `gap_scene_k4` 17 - `sink_window` 17 < 0, CI excludes 0.
- For R1 and R2, a CI above 0 reads "1+8+8 is better than that split". A rule that fails without that: mean ≤ -0.03 with
  ≥ 4/5 scenes closer → "same direction, not shown with 5 scenes"; mean ≥ +0.03 with ≥ 4/5 scenes farther → "1+8+8 ahead,
  not shown"; otherwise "no difference shown". R3 failing with mean ≤ -0.03 and ≥ 4/5 → "same direction, not shown".
- Outcomes: **R1** → the window-first reading goes further than stage 11 took it: at 17 on these paths, 12 recent chunks
  plus 4 spread beats 8 + 8 (a deployable rule sizes the window to where the curve flattens, then spreads the rest).
  **R2** → the reverse: once there are enough spread slots, they substitute for c-5..c-8 even here, and stage 11's "window
  ≥ 8 first" is wrong at 17. **Neither, with 1+4+12 behind 1+8+8 (CI above 0 or "ahead, not shown")** → the window needs ≥ 8
  but beyond that the split is flat: 1+8+8 is as good a rule as any we tried. **Neither, both "no difference"** → the split
  at 17 does not matter within what 5 scenes can show, as at 5 on the loops. R3 is read alongside: with R3, even 4 spread
  slots pay once the window is long (stage 11's R1 failure at 9 was the 4-chunk window).
- Three comparisons, no multiplicity correction, as before.
- Reported, not part of the rule: chunks 18-240 for every row (where only losses can show); by segment (1-40 / 41-140 /
  141-240); eq. `sink_window` budget; `gap_scene_k4` 17 - `gap_scene_k12` 17; each vs `sink_window` 33; 1+12+4 - 1+4+4 and
  1+4+12 - 1+4+4 (`check_runs.py`); the slot table; cost.

**Runs.** 10 runs in 2 shards of 5 (`--filter policy=<2 tags> --shard I/2`, ~25 min each at ~5 min a run), each after
`tests/test_kv_swap_matrixgame.py`; then `evaluate.py runs/rq3_retention_oab --scorers fidelity --ref-root runs/rq2_sweep`
(no new seed-1 runs).
Jobs 23130624-25 (19.5 / 19.1 min, each after `tests/test_kv_swap_matrixgame.py`, 2 passed); scored by job 23130626 (1.5 min).
All 10 complete, 241 chunks each. In every scene the traced kept set at every chunk is exactly the simulated one, and it
differs across scenes at 223 of 241 chunks for both splits, with 5 distinct sets at chunk 240. `figures/rq3_retention_oab/`
rebuilt (rows only added).

**Results** (LPIPS to the `full` session, mean over 5 scenes, t 95% CI; `fidelity_summary.csv`, `fidelity_pairs.csv`):

| | `dist_to_kept_mean` | LPIPS 141-240 [t CI] | ÷ seed spread | LPIPS 18-240 | eq. budget 18-240 |
|---|---|---|---|---|---|
| `sink_window` 17 (1+16) | 40.0 | 0.411 [0.326, 0.495] | 1.61 | 0.453 | 17 |
| `sink_window` 33 (1+32) | 33.0 | 0.402 [0.320, 0.483] | 1.57 | 0.356 | 33 |
| **`gap_scene_k4` 17 (1+12+4)** | 9.29 | **0.365 [0.303, 0.428]** | 1.43 | 0.400 | 24.4 |
| `gap_scene` 17 (1+8+8, stage 11) | 5.22 | 0.350 [0.314, 0.387] | 1.37 | 0.337 | > 33 |
| **`gap_scene_k12` 17 (1+4+12)** | 3.74 | **0.319 [0.207, 0.431]** | 1.25 | **0.268** | > 33 |
| ceiling: `full` seed 1 | | 0.255 [0.101, 0.409] | 1 | 0.329 | |

| paired Δ, t 95% CI | chunks 141-240 | scenes first closer | chunks 18-240 | by segment 1-40 / 41-140 / 141-240 | rule |
|---|---|---|---|---|---|
| 1+12+4 - 1+8+8 | **+0.015 [-0.048, +0.078]** | 1/5 | +0.063 [+0.013, +0.113], 0/5 | +0.024 / +0.117 / +0.015 | R1 |
| 1+4+12 - 1+8+8 | **-0.031 [-0.126, +0.063]** | 4/5 | -0.069 [-0.134, -0.004], 4/5 | -0.019 / -0.115 / -0.031 | R2 |
| 1+12+4 - `sink_window` 17 | **-0.045 [-0.106, +0.016]** | 4/5 | -0.053 [-0.089, -0.018], 5/5 | -0.021 / -0.065 / -0.045 | R3 |
| 1+4+12 - `sink_window` 17 | -0.092 [-0.217, +0.034] | 5/5 | -0.185 [-0.282, -0.088], 5/5 | -0.063 / -0.297 / -0.092 | |
| 1+12+4 - 1+4+12 | +0.046 [-0.083, +0.176] | 2/5 | +0.132 [+0.027, +0.236], 0/5 | +0.042 / +0.231 / +0.046 | |
| 1+12+4 - `sink_window` 33 | -0.036 [-0.063, -0.009] | 5/5 | +0.044 [+0.011, +0.077], 0/5 | +0.117 / +0.088 / -0.036 | |
| 1+4+12 - `sink_window` 33 | -0.083 [-0.206, +0.041] | 4/5 | -0.088 [-0.208, +0.033], 4/5 | +0.074 / -0.144 / -0.083 | |
| 1+12+4 - 1+4+4* (c-5..c-12 behind 4 spread slots) | -0.129 [-0.299, +0.041] | 4/5 | -0.079 [-0.224, +0.066], 4/5 | -0.144 / -0.009 / -0.129 | |
| 1+4+12 - 1+4+4* (8 more spread slots behind a 4-window) | -0.175 [-0.269, -0.081] | 5/5 | -0.211 [-0.345, -0.077], 5/5 | -0.187 / -0.240 / -0.175 | |

\* computed for this note with `check_runs.py` (it reproduces the rows that are in `fidelity_pairs.csv`).

Per scene (chunks 141-240):

| scene | `sink_window` 17 | 1+12+4 | 1+8+8 | 1+4+12 | `sink_window` 33 | `full` seed 1 |
|---|---|---|---|---|---|---|
| 83 | 0.438 | 0.344 | 0.304 | **0.253** | 0.379 | 0.246 |
| 103 | 0.330 | 0.358 | 0.340 | **0.302** | 0.388 | 0.180 |
| 141 | 0.483 | 0.398 | **0.378** | 0.464 | 0.471 | 0.277 |
| 151 | 0.454 | 0.429 | 0.363 | **0.237** | 0.460 | 0.449 |
| 168 | 0.347 | **0.298** | 0.366 | 0.339 | 0.310 | 0.122 |

**Decision rule:**
- **R1 fails: no difference shown.** 1+12+4 - 1+8+8 = +0.015 [-0.048, +0.078]. 1+8+8 is closer in 4/5 scenes, but the
  mean is below +0.03. Over 18-240 (reported) 1+8+8 is closer in every scene (+0.063 [+0.013, +0.113]), mostly on the long leg
  out (+0.117).
- **R2 fails: same direction, not shown with 5 scenes.** 1+4+12 - 1+8+8 = -0.031 [-0.126, +0.063], 4/5 closer. The mean is
  just past the -0.03 threshold. Over 18-240 (reported) the CI excludes 0 (-0.069 [-0.134, -0.004], 4/5). Scene 141 is the
  exception (+0.086).
- **R3 fails: same direction, not shown.** 1+12+4 - `sink_window` 17 = -0.045 [-0.106, +0.016], 4/5. Over 18-240: -0.053
  [-0.089, -0.018], 5/5.
- **Outcome: not one of the four pre-listed ones.** They assumed 1+4+12 would trail 1+8+8 or tie it. Instead it leads (not
  shown at 5 scenes in the return window, shown over 18-240), and 1+12+4 trails. Read by the per-rule readings: at 17 on these
  paths, **moving slots from the window to the spread helps, not the reverse**. The order is the same in both windows,
  monotone in k: 1+4+12 < 1+8+8 < 1+12+4 < 1+16 (0.319 / 0.350 / 0.365 / 0.411 in 141-240; 0.268 / 0.337 / 0.400 / 0.453
  over 18-240). Stage 11's "size the window first" does not hold at 17.
- Predictions: **1+12+4 right** (guess ~0.37 and +0.02 vs 1+8+8; observed 0.365, +0.015). **1+4+12 wrong in sign** (guess
  ~0.40 and +0.05; observed 0.319, -0.031; over 18-240 -0.069). The guess carried c-5..c-8's value on the window-only curve
  (0.22) over to a cache that already holds 8 spread slots. There c-5..c-8 are worth less than 4 more spread slots. Stage
  11's "window ≥ 8 first" came from budget 9 (1+4+4 ≈ 1+8) and the `sink_window` curve. Neither says what c-5..c-8 are worth
  once the spread is dense.

**What the k slots hold** (`retention_slots.csv`, chunks 141-240; as simulated):

| | median age of k | keeps a same-pose chunk ≥ 16 back / one ±2 | nearest of them to the kept set | `dist_to_kept_mean` | LPIPS 141-240 |
|---|---|---|---|---|---|
| `gap_scene` 9 (1+4+4) | 97 | 5% / 21% | 7.8 | 10.2 | 0.494 |
| `gap_scene_k4` 17 (1+12+4) | 102 | 5% / 21% | 7.5 | 9.29 | 0.365 |
| `gap_scene` 17 (1+8+8) | 99 | 9% / 38% | 4.2 | 5.22 | 0.350 |
| `gap_scene_k12` 17 (1+4+12) | 96 | 13% / 52% | 2.8 | 3.74 | 0.319 |

At 17, fidelity orders with coverage across the splits, as at 5 on the loops (stage 10), but here the range is 0.05-0.13,
not 0.02. Coverage is not the whole story, though. 1+12+4 and 1+4+4 hold the same spread chunks and cover history about as
well (9.3 vs 10.2), yet 1+12+4 is 0.129 closer (4/5): with only 4 spread slots, c-5..c-12 still matter. A short window
costs where the spread is thin (budget 9, stage 11) but not where it is dense (12 slots).

**Below the seed spread.** Over 18-240, 1+4+12 (0.268) is closer to the seed-0 `full` session than `full` seed 1 is (0.329;
normalised 0.81). In scene 151 it is 0.237 against 0.449. A seed-0 run with partial context shares the reference's noise,
so it can stay closer to it than another seed of the full session does. The "ceiling" (stages 3-11) is a scale, not a bound.
Earlier phrasing like "the level a policy can reach" overstated it.

**Cost** (`retention_cost.csv`, chunks 2-240): KV at chunk 240 10.88 GiB for all three splits (as `sink_window` 17); median
chunk 504 (1+12+4) / 495 (1+4+12) / 498 ms (1+8+8). Peak GPU 22.3 / 23.3 / 22.3 GiB; the extra 1 GiB for 1+4+12 was not
investigated (same KV bytes; allocator layout of 13 non-contiguous chunks is the likely cause).

**What it means / next.**
- RQ3 answer for Matrix-Game, revised for the out-and-back paths: **at budget 17 the spread should get most of the
  slots.** 1+4+12 is the best split tried (0.319 in the return window; 0.268 over 18-240, beyond `sink_window` 33 and below
  the seed spread), and fidelity follows coverage across the splits. The window matters only while the spread is thin: at 9
  (1+4+4 ≈ `sink_window` 9, stage 11) and at 17 with 4 slots (1+12+4 - 1+4+4 = -0.129). So stage 11's "size the window first"
  is wrong at 17, and the out-and-back result now matches the loops more closely than stage 11 suggested: spread the cache once
  there are enough slots to spread.
- With 5 scenes, the decision window only shows these differences as directions. Over 18-240 the order is shown at both ends
  (1+4+12 vs 1+8+8, 1+12+4 vs 1+8+8).
- Caveats: 5 scenes (t CIs ±0.06-0.13 in the decision window), one seed, Matrix-Game only, fidelity to the full-history
  session, both path shapes revisit. The decision rule's outcome list did not cover the result; the reading above uses the
  per-rule readings fixed before the runs.
- Next candidates:
  - **the end of the split curve at 17 (1+2+14, 1+1+15)**: does the trend continue to a minimal window, or turn back as at 9?
    10 runs, ~40 B200-min. And **1+4+12 on the 20 loops** (20 runs, ~25 min): is "spread most of the slots" path-independent?
    There the split at 5 hardly mattered (stage 10);
  - more out-and-back scenes (now R2 here and stage 11's R2 are both at the 5-scene limit); ~5 B200-h for 15 scenes;
  - a path that never revisits (needs new workloads and `full` references); per-scene draws at budget 9 readmit; LingBot at 17.
- *Done in [stage 13](#phase-b-stage-13-the-end-of-the-split-curve-at-17-out-and-back-scenes-and-loops-matrix-game-b200-2026-11-18):
  1+4+12 beats 1+8+8 on the loops too (-0.056, 17/20). The curve is flat to 1+2+14 and turns back at 1+1+15 on the
  out-and-back scenes (+0.047, 4/5; c-2 matters there), while on the loops 1+1+15 ≈ 1+4+12.*

## Phase B stage 13: the end of the split curve at 17, out-and-back scenes and loops, Matrix-Game (B200, 2026-11-18)

**Question.** Stage 12: at budget 17 on the out-and-back scenes, fidelity improves monotonically as slots move from the
window to the spread (1+4+12 0.319 < 1+8+8 0.350 < 1+12+4 0.365, chunks 141-240; 0.268 / 0.337 / 0.400 over 18-240). Two
things are open. (a) **Where does the curve end?** Does it keep falling to a minimal window (**1+2+14**, **1+1+15**), or turn
back once c-2..c-4 are gone, as the short window did at 9 (stage 11)? (b) **Is "spread most of the slots" path-independent?**
On the loops the split was only tried at 5 (stage 10, ≤ 0.02), and `gap_scene` 17 = 1+8+8 is the only budget-17 split there.

**Arms** (4 new policy rows, 50 runs: seed 0, clean):
- `rq3_retention_oab.yaml` gains `coverage` 1+2+14 and 1+1+15 `spread: gap, per_scene: true` (10 runs; tags
  `coverage-k14-per_sceneTrue-sink1-spreadgap-window2`, `coverage-k15-per_sceneTrue-sink1-spreadgap-window1`).
- `rq3_retention.yaml` gains `coverage` 1+4+12 and 1+1+15, same rule (40 runs on the 20 loops; tags
  `coverage-k12-per_sceneTrue-sink1-spreadgap-window4`, `coverage-k15-per_sceneTrue-sink1-spreadgap-window1`). Stage 12's
  next-step list had only 1+4+12 on the loops. 1+1+15 was added because 5 out-and-back scenes can't resolve the end of
  the curve (differences < ~0.05 are not shown there), while the 20 loops resolve ~0.02. That is 20 more runs, ~25 B200-min.
- Baselines: the stage 12 splits and `gap_scene` 17 = 1+8+8 (out-and-back, stages 11-12), `gap_scene` 17 = 1+8+8 (loops, stage
  8), `rq2_sweep` `sink_window` 1+16 / 1+32, `full` seed 1 (both sets).

**Analysis change.** Two new kinds as in stages 10 and 12: `gap_scene_k14` (1+2+14) and `gap_scene_k15` (1+1+15). On the loops
1+4+12 is `gap_scene_k12`, as on the out-and-back scenes. `_KINDS` order puts k15 and k14 before k12, so the pairs read
1+1+15 - 1+4+12, 1+2+14 - 1+4+12, 1+1+15 - 1+2+14, each minus `gap_scene` 17 and minus `sink_window` 17 / 33. Every loop and
out-and-back CSV is byte-identical on the existing data. `scripts/rq3/simulate_kept.py` also prints the median age of the
*youngest* k slot, i.e. how far back the context continues behind the window. Tests cover the experiments, the fixed `gap`
kept sets of the new splits (241 and 61 chunks), and the kinds and rule rows, with distinct marker nudges at 17 per set.

**Prediction (simulated from the policy alone, irreversibly, for the workload names, before the runs; `simulate_kept.py`
reproduces the stage 12 rows exactly).**

Out-and-back, chunks 141-240 (`--chunks 241 --late-from 141 --lap 0`):

| | `dist_to_kept_mean` (scene range) | median age of k (youngest) | keeps a same-pose chunk ≥ 16 back / one ±2 | nearest of them to the kept set | LPIPS 141-240 / 18-240 |
|---|---|---|---|---|---|
| `gap_scene_k4` 1+12+4 (stage 12) | 9.29 (9.14-9.69) | 102 (41.5) | 5% / 21% | 7.5 | 0.365 / 0.400 |
| `gap_scene` 1+8+8 (stage 11) | 5.22 (5.19-5.28) | 99 (23) | 9% / 38% | 4.2 | 0.350 / 0.337 |
| `gap_scene_k12` 1+4+12 (stage 12) | 3.74 (3.70-3.79) | 96 (15) | 13% / 52% | 2.8 | 0.319 / 0.268 |
| `gap_scene_k14` 1+2+14 | 3.30 (3.28-3.33) | 96 (11) | 14% / 57% | 2.4 | |
| `gap_scene_k15` 1+1+15 | 3.12 (3.11-3.13) | 96 (10) | 15% / 61% | 2.3 | |

Loops, chunks 45-60 (defaults):

| | `dist_to_kept_mean` (scene range) | median age of k (youngest) | keeps c-20 / any c-22..c-18 / c-40 | LPIPS 45-60 / 18-60 |
|---|---|---|---|---|
| `sink_window` 17 (1+16) | 6.35 | | 0% / 0% / 0% | 0.513 / 0.373 |
| `gap_scene` 1+8+8 (stage 8) | 1.11 (1.09-1.14) | 30 (12) | 19% / 89% / 20% | 0.292 / 0.236 |
| `gap_scene_k12` 1+4+12 | 0.89 (0.87-0.93) | 28 (7) | 28% / 99% / 27% | |
| `gap_scene_k15` 1+1+15 | 0.80 (0.78-0.84) | 26 (4) | 34% / 100% / 31% | |

Fixed-schedule `gap` (tests): at chunk 240, 1+2+14 keeps 0, 16, 34, 46, 64, 78, 92, 110, 134, 147, 162, 179, 196, 213, 236
(+ c-2, c-1) and 1+1+15 keeps 0, 16, 33, 45, 60, 84, 99, 116, 127, 140, 154, 168, 183, 199, 215, 238 (+ c-1). At chunk 60 on the
loops, 1+4+12 keeps 0, 4, 8, ..., 52 (13) and 1+1+15 keeps 0, 4, 8, ..., 55 (16). Per scene, the kept sets differ at 223 / 240
out-and-back chunks and 43 / 60 loop chunks, all distinct at the last chunk.

What the simulation says: the end of the curve buys little coverage. On the out-and-back scenes, the two steps after 1+4+12
cut `dist_to_kept_mean` by 0.44 and 0.18 chunks, against 1.48 for the step from 1+8+8 to 1+4+12. On the loops every split
is already within ~1 chunk of all history and keeps a chunk near one lap back ≥ 89% of the time. A short window does not
leave a hole behind it, though: the gap rule keeps a spread chunk close behind (youngest median 10-11 back on the
out-and-back scenes, 4-7 on the loops).

Estimates, out-and-back (141-240):
- *Per slot moved, as from 1+8+8 to 1+4+12* (-0.031 per 4 slots; -0.069 over 18-240): 1+2+14 ≈ 0.303, 1+1+15 ≈ 0.296
  (18-240: 0.234 / 0.216).
- *Per chunk of coverage, at that step's slope* (0.021 LPIPS per chunk of `dist_to_kept_mean`; 0.047 over 18-240): 1+2+14
  ≈ 0.310, 1+1+15 ≈ 0.306 (18-240: 0.247 / 0.239).
- *What the dropped recent chunks are worth*: in phase A, c-2 gets 1.22x uniform attention mass and c-3 / c-4 1.03x. On the
  window-only curve c-3..c-4 are worth 0.081 here (`sink_window` 3 → 5). But stage 12 showed that the window-only curve
  overstates recent chunks behind a dense spread. At 5 on the loops, c-2 was worth about one spread slot (1+1+3 - 1+2+2 =
  -0.007, stage 10).
- **Guess: the curve flattens.** 1+2+14 ≈ 0.31 (1+4+12 - 0.01). 1+1+15 ≈ 0.315, ≈ 1+4+12 ± 0.02, giving c-2 back what the
  extra slot gains. 1+1+15 - 1+2+14 ≈ 0 to +0.01. All of this is below what 5 scenes resolve (t CIs ±0.06-0.13 on these
  pairs), so **R1 and R2 are expected to fail as "flat, no difference shown"**. Over 18-240, both ≈ 0.02-0.03 below 1+4+12.

Estimates, loops (45-60): 1+8+8 is at the seed spread already (0.292 vs 0.297). The coverage steps are small (1.11 → 0.89 →
0.80). At 5 on the loops one slot moved was worth ~0.007 for 1.0 chunk of coverage, which would put both new splits within
0.005 of 1+8+8. On the window side, c-5..c-8 are worth 0.053 on the loops' window-only curve (`sink_window` 5 → 9), but behind
8 spread slots with the youngest at age 12, much less. If the out-and-back per-slot gain carries over instead, 1+4+12 -
1+8+8 ≈ -0.03. **Guess: 1+4+12 - 1+8+8 ≈ -0.01 (-0.03 to +0.01), 1+1+15 - 1+4+12 ≈ 0 (± 0.015). R3 "equivalent" is the
most likely reading; a pass is possible.**

**Decision rule (fixed before the runs):**

Out-and-back scenes, chunks 141-240 as in stages 11-12, paired over the 5 scenes, t 95% CI (df 4),
`figures/rq3_retention_oab/fidelity_pairs.csv`:
- **R1, "the spread keeps paying down to a 2-chunk window"**: `gap_scene_k14` 17 - `gap_scene_k12` 17 < 0, CI excludes 0.
- **R2, "... down to a 1-chunk window"**: `gap_scene_k15` 17 - `gap_scene_k12` 17 < 0, CI excludes 0.
- For R1 / R2, if the rule fails: CI above 0 → "turns back: 1+4+12 is better"; mean ≤ -0.03 with ≥ 4/5 scenes closer →
  "continues, not shown with 5 scenes"; mean ≥ +0.03 with ≥ 4/5 farther → "turns back, not shown"; otherwise "flat, no
  difference shown".

Loops, chunks 45-60 as in stages 1-10, paired over the 20 scenes, bootstrap 95% CI, `figures/rq3_retention/fidelity_pairs.csv`:
- **R3, "1+4+12 beats 1+8+8 on the loops too"**: `gap_scene_k12` 17 - `gap_scene` 17 < 0, CI excludes 0. If not: CI inside
  [-0.03, +0.03] → "equivalent"; CI above 0 → "1+8+8 better on the loops"; otherwise "inconclusive".
- **R4, "the minimal window on the loops"**: `gap_scene_k15` 17 - `gap_scene_k12` 17. CI below 0 → "continues to a 1-chunk
  window"; CI above 0 → "turns back"; CI inside [-0.03, +0.03] (and covering 0) → "flat"; otherwise "inconclusive".

Outcomes:
- **(b), path independence, read from R3.** If R3 passes or reads "equivalent", "give most of the 17 slots to the spread" holds
  on both path shapes: on the loops it gains or costs nothing within ±0.03. If 1+8+8 is better on the loops, the
  out-and-back split order is path-specific and the recommended split depends on the path.
- **(a), the end of the curve, read from R1, R2 and R4.** If R4 "continues" and neither R1 nor R2 reads "turns back", the
  window can shrink to c-1, and the rule becomes "sink + previous chunk + spread the rest". If R4 "turns back" or R2 reads
  "turns back" (either form), the window should keep 2-4 chunks, and 1+4+12 stays the recommended split. If R4 is "flat"
  and R1 / R2 are "flat", any window of 1-4 with ≥ 12 spread slots does as well; choose on cost.
- Four comparisons, no multiplicity correction, as before.
- Reported, not part of the rule: 18-240 / 18-60 for every row; by segment (1-40 / 41-140 / 141-240) and by lap; eq.
  `sink_window` budget; each split vs `gap_scene` 17 (1+8+8) and `sink_window` 17 / 33; 1+1+15 - 1+2+14; the slot table with
  the youngest k; cost.

**Runs.** Out-and-back: 10 runs in 2 shards of 5 (`--filter policy=<2 tags> --shard I/2`, ~20 min each). Loops: 40 runs in 4
shards of 10 (~12 min each). Each shard runs `tests/test_kv_swap_matrixgame.py` first. Then a scoring job:
`evaluate.py --scorers fidelity --ref-root runs/rq2_sweep` on `runs/rq3_retention_oab` and `runs/rq3_retention`. There are
no new seed-1 runs.
Jobs 23132516-17 (out-and-back, 19.7 / 19.2 min) and 23132518-21 (loops, 12.1-13.0 min), each after
`tests/test_kv_swap_matrixgame.py` (2 passed); scored by job 23132522 (2.4 min, 50 runs). All 50 complete (241 / 61 chunks).
In every scene the traced kept set at every chunk is exactly the simulated one. Kept sets differ across scenes at 223 of
241 (out-and-back) and 43 of 61 (loops) chunks, all distinct at the last chunk. Both figure sets rebuilt: rows only added,
and `gap_scene_k12` now has its own marker, since it sits next to 1+1+3 on the loops.

**Results, out-and-back scenes** (LPIPS to the `full` session, mean over 5 scenes, t 95% CI; `figures/rq3_retention_oab/`):

| | `dist_to_kept_mean` | LPIPS 141-240 [t CI] | ÷ seed spread | LPIPS 18-240 | ÷ seed spread |
|---|---|---|---|---|---|
| `sink_window` 17 (1+16) | 40.0 | 0.411 [0.326, 0.495] | 1.61 | 0.453 | 1.38 |
| `gap_scene_k4` 1+12+4 | 9.29 | 0.365 [0.303, 0.428] | 1.43 | 0.400 | 1.21 |
| `gap_scene` 1+8+8 | 5.22 | 0.350 [0.314, 0.387] | 1.37 | 0.337 | 1.02 |
| `gap_scene_k12` 1+4+12 | 3.74 | 0.319 [0.207, 0.431] | 1.25 | 0.268 | 0.81 |
| **`gap_scene_k14` 1+2+14** | 3.30 | **0.316 [0.225, 0.407]** | 1.24 | **0.266** | 0.81 |
| **`gap_scene_k15` 1+1+15** | 3.12 | **0.366 [0.225, 0.506]** | 1.43 | **0.299** | 0.91 |
| ceiling: `full` seed 1 | | 0.255 | 1 | 0.329 | 1 |

All splits are beyond `sink_window` 33 (0.402 / 0.356) in the return window.

| paired Δ, t 95% CI | chunks 141-240 | scenes first closer | chunks 18-240 | by segment 1-40 / 41-140 / 141-240 | rule |
|---|---|---|---|---|---|
| 1+2+14 - 1+4+12 | **-0.003 [-0.056, +0.049]** | 3/5 | -0.002 [-0.030, +0.026], 2/5 | -0.004 / -0.000 / -0.003 | R1 |
| 1+1+15 - 1+4+12 | **+0.047 [-0.036, +0.130]** | 1/5 | +0.031 [-0.004, +0.065], 0/5 | -0.006 / +0.024 / +0.047 | R2 |
| 1+1+15 - 1+2+14 | +0.050 [-0.004, +0.104] | 0/5 | +0.033 [+0.004, +0.061], 0/5 | -0.003 / +0.024 / +0.050 | |
| 1+2+14 - 1+8+8 | -0.035 [-0.121, +0.051] | 3/5 | -0.071 [-0.113, -0.029], 5/5 | -0.022 / -0.115 / -0.035 | |
| 1+1+15 - 1+8+8 | +0.015 [-0.119, +0.150] | 3/5 | -0.038 [-0.096, +0.020], 4/5 | -0.025 / -0.091 / +0.015 | |
| 1+2+14 - `sink_window` 17 | -0.095 [-0.215, +0.026] | 4/5 | -0.187 [-0.262, -0.112], 5/5 | -0.067 / -0.297 / -0.095 | |
| 1+1+15 - `sink_window` 17 | -0.045 [-0.210, +0.120] | 3/5 | -0.154 [-0.250, -0.059], 5/5 | -0.069 / -0.273 / -0.045 | |
| 1+2+14 - `sink_window` 33 | -0.086 [-0.193, +0.021] | 5/5 | -0.090 [-0.186, +0.006], 4/5 | | |
| 1+2+14 - 1+4+4* | -0.178 [-0.255, -0.101] | 5/5 | -0.213 [-0.336, -0.090], 5/5 | -0.190 / -0.240 / -0.178 | |

\* computed for this note with `check_runs.py` (it reproduces the rows that are in `fidelity_pairs.csv`).

Per scene (chunks 141-240):

| scene | `sink_window` 17 | 1+8+8 | 1+4+12 | 1+2+14 | 1+1+15 | 1+1+15 - 1+2+14 |
|---|---|---|---|---|---|---|
| 83 | 0.438 | 0.304 | **0.253** | 0.279 | 0.298 | +0.019 |
| 103 | 0.330 | 0.340 | **0.302** | 0.354 | 0.456 | +0.102 |
| 141 | 0.483 | **0.378** | 0.464 | 0.420 | 0.513 | +0.093 |
| 151 | 0.454 | 0.363 | 0.237 | **0.231** | 0.247 | +0.016 |
| 168 | 0.347 | 0.366 | 0.339 | **0.295** | 0.314 | +0.019 |

**Results, loops** (mean over 20 scenes, bootstrap 95% CI; `figures/rq3_retention/`):

| | `dist_to_kept_mean` | LPIPS 45-60 [95% CI] | eq. `sink_window` budget | ÷ seed spread | LPIPS 18-60 | eq. budget 18-60 |
|---|---|---|---|---|---|---|
| `sink_window` 17 (1+16) | 6.35 | 0.513 | 17 | 1.73 | 0.373 | 17 |
| `gap_scene` 1+8+8 (stage 8) | 1.11 | 0.292 [0.247, 0.335] | 26.5 | 0.98 | 0.236 | 23.3 |
| **`gap_scene_k12` 1+4+12** | 0.89 | **0.236 [0.186, 0.283]** | **29.6** | **0.79** | 0.204 | 25.0 |
| **`gap_scene_k15` 1+1+15** | 0.80 | **0.229 [0.186, 0.272]** | **30.0** | **0.77** | 0.196 | 25.5 |
| `sink_window` 33 (1+32) | 2.04 | 0.182 | 33 | 0.61 | 0.084 | 33 |
| ceiling: `full` seed 1 | | 0.297 | | 1 | 0.314 | |

| paired Δ, bootstrap 95% CI | chunks 45-60 | scenes first closer | chunks 18-60 | by lap 1-20 / 21-40 / 41-60 | rule |
|---|---|---|---|---|---|
| 1+4+12 - 1+8+8 | **-0.056 [-0.082, -0.030]** | 17/20 | -0.032 [-0.047, -0.016], 16/20 | +0.004 / -0.020 / -0.052 | R3 |
| 1+1+15 - 1+4+12 | **-0.006 [-0.020, +0.007]** | 12/20 | -0.008 [-0.020, +0.005], 12/20 | -0.001 / -0.007 / -0.009 | R4 |
| 1+1+15 - 1+8+8 | -0.063 [-0.095, -0.033] | 16/20 | -0.040 [-0.062, -0.018], 17/20 | +0.003 / -0.027 / -0.061 | |
| 1+4+12 - `sink_window` 17 | -0.278 [-0.329, -0.226] | 20/20 | -0.169 [-0.195, -0.141], 20/20 | +0.001 / -0.105 / -0.260 | |
| 1+4+12 - `sink_window` 33 | +0.054 [+0.024, +0.081] | 5/20 | +0.120 [+0.084, +0.156], 3/20 | +0.017 / +0.173 / +0.069 | |
| 1+4+12 - per-scene `random` readmit 17 | -0.078 [-0.099, -0.056] | 18/20 | -0.046 | | |

**Decision rule:**
- **R1 fails: flat, no difference shown.** 1+2+14 - 1+4+12 = -0.003 [-0.056, +0.049], 3/5 (18-240: -0.002, 2/5). The
  two are the same within 0.005 in every segment.
- **R2 fails: turns back, not shown with 5 scenes.** 1+1+15 - 1+4+12 = +0.047 [-0.036, +0.130]; the mean is ≥ +0.03 and 4/5
  scenes are farther. Reported, not part of the rule: 1+1+15 is farther than 1+2+14 in all 5 scenes (+0.050 in the return
  window, +0.033 [+0.004, +0.061] over 18-240). The cost is concentrated in scenes 103 and 141 (+0.10); the other three are
  +0.02.
- **R3 holds.** On the loops, 1+4+12 - 1+8+8 = -0.056 [-0.082, -0.030], 17/20. The gain grows by lap (+0.004 / -0.020 /
  -0.052).
- **R4: flat.** On the loops, 1+1+15 - 1+4+12 = -0.006 [-0.020, +0.007], inside ±0.03 and covering 0.
- **Outcome, (b) path independence: R3 passes.** "Give most of the 17 slots to the spread" holds on both path shapes. On
  the loops the gain over 1+8+8 (-0.056) is shown with 20 scenes, and it is larger than on the out-and-back scenes in their
  decision window (-0.031, stage 12).
- **Outcome, (a) the end of the curve: R2 reads "turns back".** By the pre-set outcome, the window should keep 2-4 chunks
  and 1+4+12 stays the recommended split. 1+2+14 is as good (R1 flat), so the window can shrink to c-1 and c-2, but not to c-1
  alone on the out-and-back paths. On the loops a 1-chunk window costs nothing (R4 flat).
- **Predictions.**
  - **Out-and-back 1+2+14: right** (guess ≈ 0.31, observed 0.316).
  - **Out-and-back 1+1+15: wrong.** The guess was ≈ 0.315, within ±0.02 of 1+4+12, with 1+1+15 - 1+2+14 at 0 to +0.01.
    Observed: 0.366, +0.047 and +0.050. Over 18-240 the guess was "both 0.02-0.03 below 1+4+12"; observed 1+2+14 -0.002,
    1+1+15 +0.031.
  - **Loops 1+4+12 - 1+8+8: right in sign, 5x too small** (guess -0.01, range -0.03 to +0.01; observed -0.056, outside the
    range). The out-and-back per-slot reading (-0.03) was closer but still short.
  - **Loops 1+1+15 ≈ 1+4+12: right** (guess 0 ± 0.015; observed -0.006).

**What the k slots hold** (`retention_slots.csv`; as simulated; youngest k from `simulate_kept.py`):

| | set | median age of k (youngest) | same-pose ≥ 16 back: one / ±2 (out-and-back); c-20 / c-22..c-18 (loops) | `dist_to_kept_mean` | LPIPS late |
|---|---|---|---|---|---|
| 1+4+12 | out-and-back | 96 (15) | 13% / 52% | 3.74 | 0.319 |
| 1+2+14 | out-and-back | 96 (11) | 14% / 57% | 3.30 | 0.316 |
| 1+1+15 | out-and-back | 96 (10) | 15% / 61% | 3.12 | 0.366 |
| 1+8+8 | loops | 30 (12) | 19% / 89% | 1.11 | 0.292 |
| 1+4+12 | loops | 28 (7) | 28% / 99% | 0.89 | 0.236 |
| 1+1+15 | loops | 26 (4) | 34% / 100% | 0.80 | 0.229 |

Across stage 12's splits, fidelity followed coverage. At the end of the curve it stops doing so on the out-and-back scenes:
1+1+15 covers history best of all and is the worst of the three short-window splits. What it lacks is c-2. In phase A, c-2
gets 1.22x uniform attention mass, the only age besides c-1 above ~1.0x. On the loops, dropping c-2 costs nothing, and there
the gap rule keeps a spread chunk 4 back (median) behind a 1-chunk window. On the out-and-back scenes the nearest one is 10
back. So the hypothesis (exploratory, post hoc) is: c-2 matters unless the spread happens to keep something near it. A
2-chunk window covers that case on both path shapes.

**Cost** (`retention_cost.csv`): KV at the last chunk 10.88 GiB for every split (as `sink_window` 17). Median chunk 495 /
495 / 492 ms (1+4+12 / 1+2+14 / 1+1+15, out-and-back) and 495 / 493 ms (1+4+12 / 1+1+15, loops) vs 498 / 500 ms for 1+8+8.
Peak GPU 22.2-22.3 GiB everywhere, except 1+4+12 on the out-and-back scenes (23.3, stage 12). On the loops 1+4+12 peaks at
22.2, so that extra 1 GiB is not a property of the split.

**What it means / next.**
- RQ3 answer for Matrix-Game at budget 17, now on both path shapes: **sink + a 2-4 chunk window + spread the rest
  (smallest-gap eviction).** On the loops, 1+4+12 beats 1+8+8 by 0.056 (17/20). Its equivalent `sink_window` budget is ~30,
  i.e. ~1.75x the GPU cache, and it lands at 0.79 of the seed spread. On the out-and-back scenes, 1+4+12 and 1+2+14 are the
  best splits tried (0.316-0.319 in the return window, 0.27 over 18-240, beyond `sink_window` 33). A 1-chunk window is
  harmless on the loops but costs ~0.05 on the out-and-back scenes (5/5 vs 1+2+14), so the window should keep c-1 and c-2.
  This revises stage 11's "size the window first" a second time. The window needs only 2 chunks, not 8, as long as the
  spread has the rest.
- With 5 out-and-back scenes, R1 / R2 are again only directions (three stages in a row now). The loops carry this stage's
  shown results.
- Caveats: Matrix-Game only, one seed, fidelity to the full-history session (not quality), and both path shapes revisit.
  The c-2 explanation is post hoc. The split was tried only at 17 (and at 5 on the loops, where it barely mattered).
- Next candidates:
  - **the rule at other budgets: 1+2+6 at 9 and 1+2+30 at 33**, on both sets (loops ~25 B200-min per arm; out-and-back ~20
    min per 5 runs). At 9 on the out-and-back scenes 1+4+4 was no better than `sink_window` 9 (stage 11). Does 1+2+6 fix that,
    or is 6 slots over ~200 chunks still too thin? At 33, the loops' `sink_window` 33 already holds 1.5 laps (0.182). Does
    the spread still pay there?;
  - more out-and-back scenes (stages 11-13 all hit the 5-scene limit; ~5 B200-h for 15 scenes);
  - a path that never revisits (needs new workloads and `full` references); LingBot at 17 with 1+2+14.
- *Done in [stage 14](#phase-b-stage-14-the-2-chunk-window-rule-at-budgets-9-and-33-out-and-back-scenes-and-loops-matrix-game-b200-2026-11-24):
  at 33 the rule beats `sink_window` 33 on both sets (-0.237 out-and-back, 5/5; -0.110 loops, 20/20); at 9 it beats 1+4+4 on
  the loops (-0.034, 13/20) but trails it on the out-and-back scenes (+0.053, 4/5, not shown).*

## Phase B stage 14: the 2-chunk-window rule at budgets 9 and 33, out-and-back scenes and loops, Matrix-Game (B200, 2026-11-24)

**Question.** Stage 13's answer at 17, on both path shapes, is "sink + c-1, c-2 + spread the rest" (1+2+14 ≈ 1+4+12 on the
out-and-back scenes; 1+4+12 beats 1+8+8 on the loops; 1+1+15 loses c-2 on the out-and-back scenes). That was tried at one
budget only. Does the rule hold at the other budgets?
- **At 9** the spread was weakest. On the out-and-back scenes 1+4+4 was no better than `sink_window` 9 (stage 11, +0.010).
  Does 1+2+6 fix that, or are 6 slots over ~200 chunks still too thin? On the loops, does it beat 1+4+4 (stage 8)?
- **At 33** there is no phase B run yet. On the loops `sink_window` 33 already holds a full lap (c-1..c-32; 0.182, 0.61 of
  the seed spread). Does the spread still pay once the window reaches one lap back? On the out-and-back scenes `sink_window`
  33 hardly beats 17 (0.402 vs 0.411), because the 100-chunk leg is out of its reach.

**Arms** (2 new policy rows on each set, 50 runs: seed 0, clean): `coverage` **1+2+6** and **1+2+30** `spread: gap,
per_scene: true` (tags `coverage-k6-per_sceneTrue-sink1-spreadgap-window2`, `coverage-k30-per_sceneTrue-sink1-spreadgap-window2`)
in `rq3_retention_oab.yaml` (10 runs) and `rq3_retention.yaml` (40 runs on the 20 loops). Baselines: `gap_scene` 9 = 1+4+4
(stage 11 / stage 8), `gap` 9 (loops, stage 7), `rq2_sweep` `sink_window` 1+8 / 1+16 / 1+32, the stage 13 splits at 17,
`full` seed 1 (both sets). No 1+16+16 at 33: the first question at 33 is whether any spread pays. If 1+2+30 loses to
`sink_window` 33 on the loops, a split with a longer window (one lap) is the follow-up.

**Analysis change.** Two new kinds as in stages 10, 12 and 13: `gap_scene_k6` (1+2+6; `gap_scene` 9 stays 1+4+4) and
`gap_scene_k30` (1+2+30, the only phase B kind at 33). `pairs` then gives 1+2+6 - 1+4+4, - `sink_window` 9 and 17, and `gap`
9 - 1+2+6 on the loops, and 1+2+30 - `sink_window` 33. There is no `sink_window` above 33, so 1+2+30 has no
"one doubling up" row and no equivalent budget if it beats 33. They use markers "x" / "+", with distinct x nudges at 9 and 33 on both
sets. Every loop and out-and-back CSV is byte-identical on the existing data. Note that the common window (18-60 / 18-240) of
a budget-33 row includes chunks 18-33, where it still equals `full`. Its rows are reported, and for the 33 rows also from
chunk 34 (`check_runs.py --common-from 34`). Tests cover both experiments, the fixed `gap` kept sets of the new splits (241
and 61 chunks), the kinds, budgets and rule rows, and the nudges per budget and set.

**Prediction (simulated from the policy alone, irreversibly, for the workload names, before the runs; `simulate_kept.py`
reproduces the stage 11-13 rows).**

Out-and-back, chunks 141-240 (`--chunks 241 --late-from 141 --lap 0`):

| | `dist_to_kept_mean` (scene range) | median age of k (youngest) | keeps a same-pose chunk ≥ 16 back / one ±2 | nearest of them to the kept set | LPIPS 141-240 / 18-240 |
|---|---|---|---|---|---|
| `sink_window` 9 (1+8) | 43.7 | | 1% / 3% | 47.4 | 0.484 / 0.511 |
| `gap_scene` 9 (1+4+4, stage 11) | 10.2 (9.8-10.6) | 97 (34) | 5% / 21% | 7.8 | 0.494 / 0.479 |
| **`gap_scene_k6` 9 (1+2+6)** | 7.32 (7.27-7.36) | 98 (22) | 7% / 33% | 5.5 | |
| `gap_scene_k14` 17 (1+2+14, stage 13) | 3.30 (3.28-3.33) | 96 (11) | 14% / 57% | 2.4 | 0.316 / 0.266 |
| `sink_window` 33 (1+32) | 33.0 | | 12% / 15% | 36.4 | 0.402 / 0.356 |
| **`gap_scene_k30` 33 (1+2+30)** | 1.57 (1.55-1.58) | 95 (6) | 27% / 88% | 1.3 | |

Loops, chunks 45-60 (defaults):

| | `dist_to_kept_mean` (scene range) | median age of k (youngest) | keeps c-20 / any c-22..c-18 / c-40 | LPIPS 45-60 / 18-60 |
|---|---|---|---|---|
| `sink_window` 9 (1+8) | 9.43 | | 0% / 0% / 0% | 0.561 / 0.511 |
| `gap_scene` 9 (1+4+4, stage 8) | 2.47 (2.32-2.59) | 29 (13) | 9% / 46% / 10% | 0.451 / 0.435 |
| **`gap_scene_k6` 9 (1+2+6)** | 1.87 (1.80-1.92) | 27 (8) | 15% / 71% / 14% | |
| `gap_scene_k12` 17 (1+4+12, stage 13) | 0.89 | 28 (7) | 28% / 99% / 27% | 0.236 / 0.204 |
| `sink_window` 33 (1+32) | 2.04 | | 100% / 100% / 0% | 0.182 / 0.084 |
| **`gap_scene_k30` 33 (1+2+30)** | 0.37 (0.37-0.37) | 27 (3) | 60% / 100% / 62% | |

Fixed-schedule `gap` (tests): at chunk 240, 1+2+6 keeps 0, 40, 62, 100, 121, 158, 197 (+ c-2, c-1) and 1+2+30 keeps 0, 8,
16, ..., 223, 232 (every 6-10 chunks). At chunk 60 on the loops, 1+2+6 keeps 0, 8, 18, 26, 33, 40, 49 and 1+2+30 keeps every
other chunk 0-52 plus 54-57. Per scene, the kept sets differ at 231 (1+2+6) / 207 (1+2+30) of 240 out-and-back chunks and
51 / 27 of 60 loop chunks, all distinct at the last chunk.

What the simulation says: at 9, 1+2+6 covers history better than 1+4+4 (7.3 vs 10.2 chunks out-and-back, 1.9 vs 2.5 on the
loops), and on the loops it keeps a chunk near one lap back 71% of the time instead of 46%. It still holds a same-pose chunk
within ±2 for only a third of the out-and-back return, and behind c-2 the next kept chunk is ~22 back. At 33, the spread
covers almost all history on both sets (one kept chunk every ~2 on the loops, ~3 out-and-back). On the loops, though, it
gives up `sink_window` 33's exact one-lap-back chunk (60% vs 100%) and its contiguous c-3..c-32, and in exchange it keeps
c-40 (62% vs 0%).

Estimates, out-and-back (141-240):
- **1+2+6 at 9.** Two more spread slots: in the thin-spread regime, stage 12's 1+4+12 - 1+4+4 = -0.175 for 8 slots, so
  ~-0.022 per slot and ~-0.044 for two. Losing c-3..c-4 costs 0.081 on the window-only curve (`sink_window` 3 → 5) but ~0
  behind 14 spread slots (stage 13: 1+2+14 ≈ 1+4+12). Behind 6 slots, with the next kept chunk ~22 back, the cost should
  sit between those, ~0.03-0.06. The coverage slope of stage 12 (0.021 per chunk of `dist_to_kept_mean`) gives -0.06. **Guess
  1+2+6 ≈ 0.48 (0.43-0.52): - 1+4+4 ≈ -0.015, - `sink_window` 9 ≈ 0.** R1 and R2 are expected to fail as "no difference shown".
  At 9 on these paths the spread is too thin for the window/spread trade to matter.
- **1+2+30 at 33.** Doubling the spread slots under the same rule: 1+2+14 → 1+2+30 brings the nearest kept chunk from 3.3 to
  1.6 chunks. At the stage 12 coverage slope that is -0.036, and the gains per slot are falling. **Guess 1+2+30 ≈ 0.27
  (0.23-0.31), - `sink_window` 33 ≈ -0.13 (-0.09 to -0.17).** 1+2+14 - `sink_window` 33 was -0.086 [-0.193, +0.021] (5/5),
  so R3 should pass or read "same direction, not shown". The result should be near the seed spread (0.255), which is a
  scale, not a bound (stage 12).

Estimates, loops (45-60):
- **1+2+6 at 9.** On the loops what matters is a kept chunk near one lap back (stage 13: 1+4+12 gained -0.056 for +10
  points of c-22..c-18 and 0.22 chunks of coverage, 5x what coverage arithmetic predicted). Per point of that share: -0.0013
  at 5 (stage 10), -0.0037 across budgets 9 → 17 (stage 8), -0.0056 at 17 (stage 13). +25 points gives -0.03 to -0.14. c-3..c-4
  are worth 0.041 on the loops' window-only curve (3 → 5) and much less behind a spread chunk ~8 back. **Guess 1+2+6 - 1+4+4
  ≈ -0.05 (-0.10 to -0.01): R4 passes.** 1+2+6 ≈ 0.40, still well above 1+4+12 at 17 (0.236).
- **1+2+30 at 33.** The spread's advantage is coverage (0.37 vs 2.04) and c-40. Its cost is c-20 exactly (60% vs 100%) and
  the dense recent context. At 17, an exact c-20 did not matter once c-22..c-18 was held: `view_overlap readmit` 17 (95% exact)
  0.341 vs `gap_scene` 17 (19% exact, 89% near) 0.292; 1+1+15 ≈ 1+4+12. At 17 the spread was worth ~1.75x the cache (eq.
  `sink_window` ~30), but `sink_window`'s curve on the loops has its cliff at 21 (the window reaches c-20), and at 33 that
  cliff is already behind it. Distances are smaller at 33 (0.182), so differences shrink too. **Guess 1+2+30 ≈ 0.15, -
  `sink_window` 33 ≈ -0.03 (-0.08 to +0.02): R5 "passes" or "equivalent", leaning pass.** This is the least certain guess.

**Decision rule (fixed before the runs):**

Out-and-back scenes, chunks 141-240 as in stages 11-13, paired over the 5 scenes, t 95% CI (df 4),
`figures/rq3_retention_oab/fidelity_pairs.csv`:
- **R1, "the rule makes the spread pay at 9"**: `gap_scene_k6` 9 - `sink_window` 9 < 0, CI excludes 0.
- **R2, "2 + 6 beats 4 + 4 at 9"**: `gap_scene_k6` 9 - `gap_scene` 9 < 0, CI excludes 0.
- **R3, "the spread pays at 33"**: `gap_scene_k30` 33 - `sink_window` 33 < 0, CI excludes 0.
- If one fails: CI above 0 → "reversed"; mean ≤ -0.03 with ≥ 4/5 scenes closer → "same direction, not shown with 5 scenes";
  mean ≥ +0.03 with ≥ 4/5 farther → "reversed, not shown"; otherwise "no difference shown".

Loops, chunks 45-60 as in stages 1-13, paired over the 20 scenes, bootstrap 95% CI, `figures/rq3_retention/fidelity_pairs.csv`:
- **R4, "2 + 6 beats 4 + 4 on the loops"**: `gap_scene_k6` 9 - `gap_scene` 9 < 0, CI excludes 0.
- **R5, "the spread pays at 33 on the loops"**: `gap_scene_k30` 33 - `sink_window` 33 < 0, CI excludes 0.
- If one fails: CI inside [-0.03, +0.03] → "equivalent"; CI above 0 → "reversed"; otherwise "inconclusive".

Outcomes:
- **The rule holds from 9 to 33** if R4 and R5 pass or read "equivalent", R3 passes or reads "same direction", and nothing reads
  "reversed" (either form) on either set. The RQ3 recommendation for Matrix-Game then becomes budget-free: sink + c-1, c-2 +
  smallest-gap spread over the rest, at 9-33 on both path shapes. If R1 / R2 also fail as "no difference", 9 stays a budget
  where the out-and-back paths gain nothing from the rule but lose nothing either.
- **R5 reversed** (`sink_window` 33 better on the loops): once the window reaches one lap back, a dense recent window beats
  coverage. The rule then needs a budget-dependent window (e.g. 1+20+12), which a deployed policy can't size without knowing
  the path. Follow-up: 1+16+16 and 1+20+12 at 33 on the loops.
- **R3 fails without "same direction"**: at 33 on the out-and-back scenes the spread is no longer the bottleneck. Read with
  the 18-240 rows and the seed spread.
- **R2 or R4 reversed**: when the spread is thin, c-3..c-4 are worth more than two spread slots, so the window should grow as
  the budget shrinks (4 at 9, 2 at 17), not a fixed 2.
- Five comparisons, no multiplicity correction, as before.
- Reported, not part of the rule: 18-240 / 18-60 for every row (and from chunk 34 for the 33 rows); by segment (1-40 / 41-140
  / 141-240) and by lap; eq. `sink_window` budget; 1+2+6 - `sink_window` 17 (one doubling up), `gap` 9 - 1+2+6 (loops);
  1+2+30 33 - 1+2+14 / 1+4+12 17 (what doubling the budget buys under the rule, `check_runs.py`); the slot table with the
  youngest k; cost (KV at 33: ~20.5 GiB, chunk ~0.71-0.76 s for `sink_window` 33).

**Runs.** Out-and-back: 10 runs in 2 shards of 5 (`--filter policy=<2 tags> --shard I/2`; the interleaved split puts the
1+2+6 runs in shard 0, ~20 min, and the 1+2+30 runs in shard 1, ~25-30 min at ~0.76 s a chunk). Loops: 40 runs in 4 shards of
10 (shards 0 / 2 at 9, ~12 min; 1 / 3 at 33, ~15 min). Each shard runs `tests/test_kv_swap_matrixgame.py` first. Then one
scoring job (`evaluate.py --scorers fidelity --ref-root runs/rq2_sweep` on both experiments; no new seed-1 runs).
Jobs 23425858-59 (out-and-back: 17.5 min for the 1+2+6 shard, 23.9 min for 1+2+30) and 23425860-63 (loops, 11.6-16.9 min),
each after `tests/test_kv_swap_matrixgame.py` (2 passed); scored by job 23425864 (2.4 min, 50 runs). All 50 complete (241 / 61
chunks). In every scene the traced kept set at every chunk is exactly the simulated one. Kept sets differ across scenes at
231 / 207 of 241 out-and-back chunks and 51 / 27 of 61 loop chunks (1+2+6 / 1+2+30), all distinct at the last chunk. Both
figure sets rebuilt (rows only added).

**Results, out-and-back scenes** (LPIPS to the `full` session, mean over 5 scenes, t 95% CI; `figures/rq3_retention_oab/`):

| | `dist_to_kept_mean` | LPIPS 141-240 [t CI] | ÷ seed spread | LPIPS 18-240 | ÷ seed spread |
|---|---|---|---|---|---|
| `sink_window` 9 (1+8) | 43.7 | 0.484 | 1.90 | 0.511 | 1.55 |
| `gap_scene` 9 (1+4+4) | 10.2 | 0.494 | 1.94 | 0.479 | 1.45 |
| **`gap_scene_k6` 9 (1+2+6)** | 7.32 | **0.547 [0.370, 0.724]** | 2.15 | **0.493** | 1.50 |
| `gap_scene_k14` 17 (1+2+14) | 3.30 | 0.316 | 1.24 | 0.266 | 0.81 |
| `sink_window` 33 (1+32) | 33.0 | 0.402 | 1.57 | 0.356 | 1.08 |
| **`gap_scene_k30` 33 (1+2+30)** | 1.57 | **0.165 [0.110, 0.219]** | **0.65** | **0.113** | 0.34 |
| ceiling: `full` seed 1 | | 0.255 | 1 | 0.329 | 1 |

| paired Δ, t 95% CI | chunks 141-240 | scenes first closer | chunks 18-240 | by segment 1-40 / 41-140 / 141-240 | rule |
|---|---|---|---|---|---|
| 1+2+6 - `sink_window` 9 | **+0.064 [-0.092, +0.219]** | 2/5 | -0.018 [-0.150, +0.113], 2/5 | -0.115 / -0.065 / +0.063 | R1 |
| 1+2+6 - 1+4+4 | **+0.053 [-0.039, +0.145]** | 1/5 | +0.014 [-0.038, +0.066], 2/5 | -0.033 / -0.012 / +0.053 | R2 |
| 1+2+30 - `sink_window` 33 | **-0.237 [-0.331, -0.143]** | 5/5 | -0.242 [-0.286, -0.199], 5/5 (34-240: -0.261) | -0.002 / -0.303 / -0.237 | R3 |
| 1+2+6 - `sink_window` 17 | +0.137 [-0.065, +0.338] | 1/5 | +0.040 [-0.109, +0.189], 2/5 | | |
| 1+2+30 33 - 1+2+14 17* | -0.151 [-0.206, -0.097] | 5/5 | -0.152 [-0.237, -0.068], 5/5 | -0.073 / -0.160 / -0.151 | |
| 1+2+30 33 - 1+4+12 17* | -0.154 [-0.243, -0.066] | 5/5 | -0.155 [-0.261, -0.048], 5/5 | -0.077 / -0.160 / -0.154 | |

\* computed for this note with `check_runs.py` (it reproduces the rows that are in `fidelity_pairs.csv`).

Per scene (chunks 141-240):

| scene | `sink_window` 9 | 1+4+4 | 1+2+6 | 1+2+6 - 1+4+4 | 1+2+14 (17) | `sink_window` 33 | 1+2+30 |
|---|---|---|---|---|---|---|---|
| 83 | **0.416** | 0.431 | 0.584 | +0.153 | 0.279 | 0.379 | **0.118** |
| 103 | **0.510** | 0.574 | 0.683 | +0.109 | 0.354 | 0.388 | **0.219** |
| 141 | **0.551** | 0.686 | 0.668 | -0.018 | 0.420 | 0.471 | **0.200** |
| 151 | 0.446 | **0.357** | 0.359 | +0.002 | 0.231 | 0.460 | **0.127** |
| 168 | 0.495 | **0.423** | 0.441 | +0.018 | 0.295 | 0.310 | **0.159** |

**Results, loops** (mean over 20 scenes, bootstrap 95% CI; `figures/rq3_retention/`):

| | `dist_to_kept_mean` | LPIPS 45-60 [95% CI] | eq. `sink_window` budget | ÷ seed spread | LPIPS 18-60 |
|---|---|---|---|---|---|
| `sink_window` 9 (1+8) | 9.43 | 0.561 | 9 | 1.89 | 0.511 |
| `gap_scene` 9 (1+4+4, stage 8) | 2.47 | 0.451 | 19.3 | 1.52 | 0.435 |
| **`gap_scene_k6` 9 (1+2+6)** | 1.87 | **0.418 [0.349, 0.478]** | **20.6** | 1.40 | 0.396 |
| `sink_window` 17 (1+16) | 6.35 | 0.513 | 17 | 1.73 | 0.373 |
| `gap_scene_k12` 17 (1+4+12, stage 13) | 0.89 | 0.236 | 29.6 | 0.79 | 0.204 |
| `sink_window` 33 (1+32) | 2.04 | 0.182 | 33 | 0.61 | 0.084 |
| **`gap_scene_k30` 33 (1+2+30)** | 0.37 | **0.073 [0.050, 0.098]** | > 33 | **0.24** | 0.036 |
| ceiling: `full` seed 1 | | 0.297 | | 1 | 0.314 |

| paired Δ, bootstrap 95% CI | chunks 45-60 | scenes first closer | chunks 18-60 | by lap 1-20 / 21-40 / 41-60 | rule |
|---|---|---|---|---|---|
| 1+2+6 - 1+4+4 | **-0.034 [-0.080, -0.001]** | 13/20 | -0.039 [-0.082, -0.011], 15/20 | -0.009 / -0.045 / -0.038 | R4 |
| 1+2+30 - `sink_window` 33 | **-0.110 [-0.121, -0.098]** | 20/20 | -0.048 [-0.053, -0.042], 20/20 (34-60: -0.076) | +0.000 / -0.006 / -0.097 | R5 |
| 1+2+6 - `sink_window` 9 | -0.143 [-0.174, -0.112] | 19/20 | -0.114 [-0.143, -0.084], 19/20 | +0.003 / -0.102 / -0.142 | |
| 1+2+6 - `sink_window` 17 | -0.096 [-0.157, -0.041] | 16/20 | +0.024 [-0.020, +0.064], 7/20 | | |
| `gap` 9 (shared schedule) - 1+2+6 | +0.016 [+0.003, +0.030] | 7/20 | +0.021 [+0.008, +0.037], 6/20 | | |
| 1+2+6 - `random readmit` 9 | -0.010 [-0.032, +0.014] | 11/20 | -0.017 | | |
| 1+2+30 33 - 1+4+12 17* | -0.163 [-0.191, -0.133] | 20/20 | -0.168 [-0.203, -0.130], 20/20 | -0.017 / -0.178 / -0.166 | |

**Decision rule:**
- **R1 fails: no difference shown.** 1+2+6 - `sink_window` 9 = +0.064 [-0.092, +0.219]. The mean is above +0.03, but only 3/5
  scenes are farther. Over 18-240 (reported) it is -0.018; 1+2+6 is ahead on the first leg (-0.115) and behind on the return of
  the long leg.
- **R2 fails: reversed, not shown with 5 scenes.** 1+2+6 - 1+4+4 = +0.053 [-0.039, +0.145], 4/5 farther. The cost is in two
  scenes (83 +0.153, 103 +0.109); the other three are within 0.02. Over 18-240: +0.014 [-0.038, +0.066]. By segment the sign
  turns: 2 + 6 is ahead while the history is short (-0.033 / -0.012) and behind on the long return (+0.053).
- **R3 holds.** 1+2+30 - `sink_window` 33 = -0.237 [-0.331, -0.143], 5/5. 1+2+30 is closer to the seed-0 session than `full`
  seed 1 is (0.165 vs 0.255; 0.113 vs 0.329 over 18-240).
- **R4 holds, narrowly.** On the loops, 1+2+6 - 1+4+4 = -0.034 [-0.080, -0.001], 13/20 (18-60: -0.039 [-0.082, -0.011], 15/20).
- **R5 holds.** On the loops, 1+2+30 - `sink_window` 33 = -0.110 [-0.121, -0.098], 20/20, even though `sink_window` 33 keeps
  c-20 at every chunk. 1+2+30 is at 0.24 of the seed spread.
- **Outcome: not "the rule holds from 9 to 33".** That outcome needs nothing reversed, and R2 reads "reversed, not shown". The
  pre-set reading for "R2 or R4 reversed" applies on the out-and-back scenes only. When the spread is thin, c-3..c-4 are worth
  more than two spread slots, so the window should grow as the budget shrinks there. The loops go the other way at 9 (R4). So:
  - **At 33 the rule holds on both path shapes,** by more than at 17: -0.237 and -0.110 vs `sink_window` 33.
  - **At 9 it holds on the loops** (beats 1+4+4, 13/20), **but not on the out-and-back scenes.** There, no split tried beats
    `sink_window` 9 in the return window (1+4+4 +0.010, stage 11; 1+2+6 +0.064), and the 4-chunk window is the better of the
    two (4/5, not shown).
- **Predictions.**
  - **Out-and-back 1+2+6: wrong.** Guess ≈ 0.48 (0.43-0.52), -0.015 vs 1+4+4; observed 0.547 (outside the range), +0.053.
  - **Out-and-back 1+2+30: wrong in size, right in sign.** Guess ≈ 0.27 (0.23-0.31), -0.13 vs `sink_window` 33; observed
    0.165 and -0.237. R3 was expected to pass or read "same direction", and it passed.
  - **Loops 1+2+6 - 1+4+4: right** (guess -0.05, range -0.10 to -0.01; observed -0.034).
  - **Loops 1+2+30 - `sink_window` 33: wrong in size** (guess -0.03, range -0.08 to +0.02; observed -0.110, 3.7x the guess). The
    reading was "passes or equivalent, leaning pass"; it passed. Once c-22..c-18 is held, `sink_window` 33's exact c-20 and
    dense c-3..c-32 are worth less than coverage and c-40, as at 17. The guess weighed them too highly.

**What the k slots hold** (`retention_slots.csv`; as simulated):

| | set | median age of k (youngest) | same-pose ≥ 16 back: one / ±2 (out-and-back); c-20 / c-22..c-18 / c-40 (loops) | `dist_to_kept_mean` | LPIPS late |
|---|---|---|---|---|---|
| 1+4+4 | out-and-back | 97 (34) | 5% / 21% | 10.2 | 0.494 |
| 1+2+6 | out-and-back | 98 (22) | 7% / 33% | 7.32 | 0.547 |
| 1+2+30 | out-and-back | 95 (6) | 27% / 88% | 1.57 | 0.165 |
| 1+4+4 | loops | 29 (13) | 9% / 46% / 10% | 2.47 | 0.451 |
| 1+2+6 | loops | 27 (8) | 15% / 71% / 14% | 1.87 | 0.418 |
| 1+2+30 | loops | 27 (3) | 60% / 100% / 62% | 0.37 | 0.073 |

At 9 on the out-and-back scenes, fidelity goes against coverage for the second time (stage 13: 1+1+15). 1+2+6 covers history
better than 1+4+4 and holds a same-pose chunk within ±2 more often (33% vs 21%), yet it is farther in 4/5 scenes. Stage 13
proposed that c-2 matters unless the spread keeps something near it. That does not explain this case: 1+2+6 keeps c-2, and its
next chunk (22 back) is nearer than 1+4+4's (34). A broader post hoc reading: on the long return, the recent chunks c-1..c-4
are what keeps a frame consistent with the one before it. Spread slots substitute for them only when they are dense enough to
also hold the current view (1+2+14: same-pose ±2 57%). At 6 slots over ~200 chunks they are not (33%). The segment split fits
this: 2 + 6 is ahead while the history is short and the 6 slots are dense, and behind on the long return.

**Cost** (`retention_cost.csv`): 1+2+6 KV 6.04 GiB at the last chunk, median chunk 375 ms (as 1+4+4, 376 ms). 1+2+30: KV
20.55 GiB, median chunk 707 ms (loops) / 731 ms (out-and-back), peak GPU 32.9 / 32.0 GiB. That is `sink_window` 33's footprint
(one-scene check from `rq2_sweep`: 707 / 759 ms, peak 31.9 / 33.0 GiB).

**What it means / next.**
- RQ3 answer for Matrix-Game, by budget. **At 17 and 33, "sink + c-1, c-2 + smallest-gap spread over the rest" is the best
  rule tried on both path shapes.** Doubling the budget from 17 to 33 under the rule buys -0.15 on both sets, against
  `sink_window` 17 → 33: 0.009 on the out-and-back scenes and 0.33 on the loops. At 33 it beats a window that already holds a
  lap. It is below the seed spread on both sets: 0.65 out-and-back, 0.24 on the loops. **At 9 it depends on the path.** On the
  loops 1+2+6 beats 1+4+4 (eq. `sink_window` 20.6, ~2.3x the cache). On the out-and-back scenes nothing tried beats
  `sink_window` 9, and 1+4+4 is ahead of 1+2+6. A budget-free rule is not supported at 9.
- With 5 out-and-back scenes, R1 / R2 are again only directions, the fourth stage in a row. The budget-9 out-and-back result
  is the one that most needs more scenes.
- Caveats: Matrix-Game only, one seed, fidelity to the full-history session (not quality), and both path shapes revisit. The
  recent-chunk reading at 9 is post hoc. The 2-chunk window was not tested against other splits at 33.
- Next candidates:
  - **more out-and-back scenes** (~5 B200-h for 15 scenes; now the deciding question for budget 9, and it would firm up stages
    11-14's direction-only rows);
  - the window at 9 on the out-and-back scenes, if more scenes confirm R2's direction: 1+6+2 or 1+3+5 vs 1+4+4, i.e. does the
    window need to grow as the budget shrinks?;
  - a path that never revisits (needs new workloads and `full` references); LingBot at 17 with 1+2+14; quality metrics
    (not fidelity) for the recommended rule.
- *Done in [stage 15](#phase-b-stage-15-15-more-out-and-back-scenes-and-the-window-side-of-the-split-at-9-matrix-game-b200-2026-11-24):
  the first two, on 15 held-out scenes. At 17 and 33 the stage 11-14 directions are shown (1+8+8, 1+4+12, 1+12+4, 1+2+30). At 9
  no split is told apart from another or from `sink_window` 9 (1+2+6 - 1+4+4 +0.022, 11/15 farther, not shown).*

## Phase B stage 15: 15 more out-and-back scenes, and the window side of the split at 9, Matrix-Game (B200, 2026-11-24)

**Question.** Stages 11-14 all ran on the same 5 out-and-back scenes, and most of their out-and-back rows ended as
"same direction, not shown with 5 scenes". The open one is budget 9: on these paths no split tried beats `sink_window` 9,
and 1+4+4 is ahead of 1+2+6 (+0.053, 4/5, two scenes carrying it), the reverse of the loops. If that holds, the
2-chunk-window rule is not budget-free and the window has to grow as the budget shrinks. This stage asks, on 15 new
scenes that played no part in stages 11-14:
- **At 9:** is 1+4+4 really better than 1+2+6? Does any split beat `sink_window` 9? And where does the window curve at 9
  peak? Two new splits fill it in, 1+6+2 and 1+3+5, so the curve is 1+8 / 1+6+2 / 1+4+4 / 1+3+5 / 1+2+6.
- **Replication:** do the stage 11-14 directions at 17 and 33 hold on new scenes (1+8+8 vs `sink_window` 17, 1+4+12 vs
  1+8+8, 1+12+4 vs `sink_window` 17, 1+2+14 vs 1+4+12, 1+1+15 vs 1+2+14, 1+2+30 vs `sink_window` 33)?

**Scenes** (`configs/workloads/rq3_oab.yaml`, `rq3_oab_<case>`, same builder and legs as `rq2_oab_*`: 241 chunks, out 20 /
back 20, out 100 / back 100). Picked by a rule, before any run: every first-person WBench case that rq2 doesn't use whose
navigation prefix has both a translation turn (W/A/S/D) and a yaw turn ("turns while moving", how rq2's 5 were
described). That gives 17 cases. 58 and 59 are left out: their turns combine a move with a rotation (W+up, W+right),
whose inverse doesn't retrace the pose exactly, so 49 / 178 of their 240 chunks have no same-pose partner and no
keyframe (`common_chunks` would drop those chunks for every scene). The 15 left: 70, 71, 97, 99, 101, 146, 149, 158,
160, 165, 169, 171, 175, 176, 178 (an alley, a balcony, a subway platform, a tundra, a festival, a bedroom, a mountain
road, a cobblestone street, a supermarket, a warehouse, a pencil drawing, a library, a library, a snow trail, a space
station). Every chunk has a keyframe except the turnaround chunk 140 in 6 of them (as in 3 of the old 5). Two of them
(101: A, D, left, right; 160: W, right, left, S) have net-zero 20-chunk base cycles, so their 100-chunk leg is itself a
loop of 20-chunk laps (2640 / 2628 revisit pairs, vs 200-430 for the others): they sit between the two path shapes.

**Arms** (`configs/experiments/rq3_retention_oab.yaml`, 280 new runs, seed 0 unless noted, clean):
- on the 15 new scenes, what `rq2_sweep` has for the old 5 (restricted to the new scenes with the policy entry's
  `workloads:`, same tags): `full` (the reference), `native`, `sink_window` 1+2 ... 1+32 (105 runs);
- on the 15 new scenes, every stage 11-14 arm: `coverage gap per_scene` 1+4+4, 1+2+6 (9); 1+8+8, 1+12+4, 1+4+12, 1+2+14,
  1+1+15 (17); 1+2+30 (33); `full` seed 1 (135 runs);
- on all 20 scenes, the window side at 9: 1+6+2 and 1+3+5 (tags `coverage-k2-per_sceneTrue-sink1-spreadgap-window6`,
  `coverage-k5-per_sceneTrue-sink1-spreadgap-window3`; 40 runs).
Cost estimate from stages 11-14 per new scene: 2 x `full` ~19 min, 6 cheap baselines ~16 min, 10 coverage arms ~31 min,
so ~18 B200-h in all with shard overheads (stage 11's "~5 B200-h for 15 scenes" counted only the reference, 3
`sink_window` budgets and 2 arms).

**Analysis change.** `analysis/rq3_retention.py`: `workloads` takes a list of prefixes (`[rq2_oab, rq3_oab]` = all 20
scenes), a `models` option (Matrix-Game only here; LingBot has only the old 5), kinds `gap_scene_k2` (1+6+2) and
`gap_scene_k5` (1+3+5) with their own markers and x nudges at 9, and `complete_policies`: a model's rows only include
policies run on every scene it has in the set, so no row mixes scene sets (on the existing data it drops nothing: every
loop and out-and-back CSV is byte-identical). Two new figure entries: `rq3_retention_oab15` (the 15 new scenes, the
decision set) and `rq3_retention_oab20` (all 20, reported); `rq3_retention_oab` stays the 5-scene record of stages
11-14 (it gains the 1+6+2 / 1+3+5 rows). `check_runs.py --workloads rq2_oab,rq3_oab` and `simulate_kept.py --workloads`
take the same sets. Tests: the experiment (the baselines carry `rq2_sweep`'s tags, on the new scenes only), the fixed
`gap` kept sets of 1+6+2 and 1+3+5 at 241 chunks, the kinds, rule rows and nudges, the prefix sets and
`complete_policies`.

**Prediction (simulated from the policy alone, irreversibly, before the runs, chunks 141-240; `simulate_kept.py
--workloads rq3_oab --chunks 241 --late-from 141 --lap 0`).**

| | `dist_to_kept_mean` new 15 (old 5) | median age of k (youngest) | same-pose ≥ 16 back: one / ±2, new 15 (old 5) | nearest of them to the kept set |
|---|---|---|---|---|
| `sink_window` 9 (1+8) | 43.7 (43.7) | | 2% / 7% (1% / 3%) | 40.9 |
| **1+6+2** | 16.4 (16.5) | 94 (58) | 5% / 22% (2% / 10%) | 11.8 |
| 1+4+4 | 10.1 (10.2) | 98 (34) | 10% / 32% (5% / 21%) | 7.8 |
| **1+3+5** | 8.32 (8.35) | 95 (27) | 12% / 35% (6% / 24%) | 5.9 |
| 1+2+6 | 7.28 (7.32) | 97 (23) | 12% / 39% (7% / 33%) | 5.2 |
| `sink_window` 17 (1+16) | 40.0 | | 5% / 11% | 37.2 |
| 1+12+4 | 9.25 | 101 (40) | 10% / 32% | 7.5 |
| 1+8+8 | 5.21 | 99 (23) | 16% / 48% | 3.5 |
| 1+4+12 | 3.74 | 97 (15) | 19% / 58% | 2.5 |
| 1+2+14 | 3.29 | 96 (11) | 23% / 64% | 2.1 |
| 1+1+15 | 3.11 | 95 (10) | 25% / 66% | 2.0 |
| `sink_window` 33 (1+32) | 33.0 | | 26% / 29% | 30.7 |
| 1+2+30 | 1.57 | 96 (6) | 37% / 91% | 1.0 |

The gap rule doesn't look at poses, so coverage is the same on old and new scenes; only the same-pose columns differ
(the new scenes revisit more densely, mostly 101 and 160). Fixed-schedule `gap` (tests) at chunk 240: 1+6+2 keeps 0, 97,
193 (+ c-6..c-1), 1+3+5 keeps 0, 56, 97, 129, 169, 224 (+ c-3..c-1). Per scene the kept sets differ at 231 of 240 chunks.

Estimates for the 15 new scenes (chunks 141-240). The scale: on the old 5 the paired differences at 9 had a scene SD of
0.07-0.09, so with 15 scenes a t CI is about ±0.04-0.05, and ±0.02-0.04 for the rows at 17 and 33.
- **1+2+6 - 1+4+4 ≈ +0.02 (-0.02 to +0.06).** Stage 14 read the cost of losing c-3, c-4 behind 6 thin slots as +0.053 on
  5 scenes, two of which carried it. Shrink that toward 0, and toward the loops' -0.034 for 101 and 160. Most likely
  reading: "same direction, not shown" or "no difference".
- **1+4+4 - `sink_window` 9 ≈ 0 (-0.04 to +0.04)** (stage 11: +0.010, scenes both ways), **1+6+2 - `sink_window` 9 ≈ -0.01
  (-0.04 to +0.02)**. Two spread slots for c-7, c-8: on these paths c-5..c-8 are worth 0.22 together (`sink_window` 5 → 9),
  but most of that is c-5, c-6, and two far slots ~100 chunks apart cover history 2.7x better than none. **1+3+5 - 1+4+4 ≈
  +0.01.** Guess at 9: a flat curve from 1+8 to 1+4+4, rising toward 1+2+6.
- Replication: **1+8+8 - `sink_window` 17 ≈ -0.07** (old -0.060, 3/5; -0.116 over 18-240), **1+4+12 - 1+8+8 ≈ -0.03**
  (old -0.031, 4/5), **1+12+4 - `sink_window` 17 ≈ -0.04** (old -0.045, 4/5), **1+2+14 - 1+4+12 ≈ 0** (old -0.003),
  **1+1+15 - 1+2+14 ≈ +0.04** (old +0.050, 5/5 behind), **1+2+30 - `sink_window` 33 ≈ -0.20** (old -0.237, 5/5). Expected:
  B1, B3, B5, B6 pass; B2 borderline; B4 "no difference" (showing equivalence within ±0.03 would need a scene SD of
  about 0.03 and a mean near 0).

**Decision rule (fixed before the runs).** Decision set: **the 15 new scenes**, chunks 141-240, paired over scenes, t 95%
CI (df 14), `figures/rq3_retention_oab15/fidelity_pairs.csv`. The old 5 generated the hypotheses, so they are left out of
the decision. All 20 are reported (`figures/rq3_retention_oab20/`). Each row reads:
- CI excludes 0: **shown**, in the direction of the mean;
- otherwise, CI inside [-0.03, +0.03]: **equivalent**;
- otherwise, |mean| ≥ 0.02 with ≥ 12/15 scenes on the side of the mean: **same direction, not shown**;
- otherwise: **no difference shown**.

Budget 9:
- **A1, "at 9 the window needs more than 2 chunks"** (stage 14 R2): 1+2+6 - 1+4+4 > 0.
- **A2, "the spread pays at 9 on these paths"** (stage 11 R1): 1+4+4 - `sink_window` 9 < 0.
- **A3, "two spread slots pay behind a 6-chunk window"**: 1+6+2 - `sink_window` 9 < 0.
- **A4, "4 recent chunks vs 3 at 9"**: 1+3+5 - 1+4+4, either sign.

Replication of stages 11-14 (the 5-scene reading in brackets):
- **B1** (stage 11 R2) 1+8+8 - `sink_window` 17 < 0 [no sign, -0.060, 3/5];
- **B2** (stage 12 R2) 1+4+12 - 1+8+8 < 0 [same direction, -0.031, 4/5];
- **B3** (stage 12 R3) 1+12+4 - `sink_window` 17 < 0 [same direction, -0.045, 4/5];
- **B4** (stage 13 R1) 1+2+14 - 1+4+12, either sign or equivalent [flat, -0.003];
- **B5** (stage 13 R2) 1+1+15 - 1+2+14 > 0 [reversed not shown, +0.050, 5/5];
- **B6** (stage 14 R3) 1+2+30 - `sink_window` 33 < 0 [shown, -0.237, 5/5].

Outcomes:
- **A1 shown > 0**: at 9 the window has to be longer than 2 on these paths, the opposite of the loops (stage 14 R4).
  So the recommendation for Matrix-Game depends on the budget: sink + 2 + spread at 17-33, and a longer window at 9. Then
  A2-A4 size the window at 9. If none of A2 / A3 is shown below 0, the recommendation at 9 on these paths is
  `sink_window` 9 itself.
- **A1 shown < 0**: stage 14's out-and-back R2 was the 5 scenes. If B6 also holds, the 2-chunk-window rule holds from 9
  to 33 on both path shapes, i.e. it is budget-free.
- **A1 equivalent or no difference**: at 9 the split doesn't matter on these paths (within what 15 scenes show), so the
  2-chunk rule costs nothing there and stays the one recommendation, with "no gain over `sink_window` 9 on
  out-and-back paths" attached unless A2 or A3 is shown.
- Each B row that is **shown** in the 5-scene direction upgrades that stage's row from "direction" to "shown on held-out
  scenes"; one **shown** the other way withdraws it. B4 "equivalent" makes 1+2+14 ≈ 1+4+12 at 17 a result rather than a
  failed test.
- 10 comparisons, no multiplicity correction (as in every stage; at 5% about one in 20 null rows would read "shown").
- Reported, not part of the rule: all 20 scenes; 101 and 160 vs the other 13 (post hoc, they are the loop-like
  ones); 18-240 and by segment (1-40 / 41-140 / 141-240); eq. `sink_window` budget; ÷ seed spread; the 5 old scenes'
  1+6+2 and 1+3+5 rows; the slot table; cost.

**Runs.** 280 runs in 16 shards over the whole experiment (`--shard I/16`; the 45 runs already done are skipped and spread
evenly over the shards), each after `tests/test_kv_swap_matrixgame.py`, then one scoring job (`evaluate.py --scorers
fidelity` with `--ref-root runs/rq2_sweep` and `--ref-root runs/rq3_retention_oab`, each also with `--ref-seed 0`; a run
whose reference isn't under a root is skipped there).
Jobs 23432202-17 (16 shards, 53-69 min each, 16.7 B200-h in all; 11 ran at once, 18:15-19:43), each after
`tests/test_kv_swap_matrixgame.py` (2 passed); scored by job 23432218 (20.6 min). All 325 runs complete (the 280 new ones and
the 45 from stages 11-14), 241 chunks each. Fidelity covers every chunk that has a keyframe, i.e. all but chunk 140 in the 6 + 3
scenes without one there. In every scene of all 20, for all 10 coverage arms, the traced kept set at every chunk is exactly the
simulated one. Kept sets differ across scenes at 207-231 of 241 chunks, with 18-20 distinct sets at chunk 240.
`figures/rq3_retention_oab15/` (the decision set) and `figures/rq3_retention_oab20/` are new. `figures/rq3_retention_oab/`
gains the old 5 scenes' 1+6+2 / 1+3+5 rows (its other rows are unchanged).

Post-run figure fix: the two new figures have one model column, so their title and the two-column legend clipped on the right.
A one-model figure is now 8 in wide with the title on two lines, and `analysis/style.finish` makes room for a title line break.
Every figure without new runs was rebuilt with byte-identical CSVs and PNGs.

**Results, the 15 new scenes** (LPIPS to the `full` session, mean over 15 scenes, t 95% CI; `figures/rq3_retention_oab15/`):

| | `dist_to_kept_mean` | LPIPS 141-240 [t CI] | ÷ seed spread | LPIPS 18-240 | ÷ seed spread | eq. `sink_window` budget (18-240) |
|---|---|---|---|---|---|---|
| `sink_window` 9 (1+8) | 43.7 | 0.534 [0.472, 0.595] | 1.77 | 0.558 | 1.66 | 9 |
| **1+6+2** | 16.4 | **0.517 [0.451, 0.583]** | 1.71 | 0.519 | 1.54 | 18.1 |
| 1+4+4 | 10.1 | 0.551 [0.487, 0.615] | 1.83 | 0.530 | 1.58 | 16.6 |
| **1+3+5** | 8.32 | **0.558 [0.490, 0.626]** | 1.85 | 0.529 | 1.57 | 16.9 |
| 1+2+6 | 7.28 | 0.573 [0.498, 0.648] | 1.90 | 0.535 | 1.59 | 14.8 |
| `sink_window` 17 (1+16) | 40.0 | 0.518 [0.437, 0.599] | 1.72 | 0.529 | 1.57 | 17 |
| 1+12+4 | 9.25 | 0.492 [0.415, 0.569] | 1.63 | 0.480 | 1.43 | 23.2 |
| 1+8+8 | 5.21 | 0.420 [0.349, 0.491] | 1.39 | 0.394 | 1.17 | > 33 |
| 1+4+12 | 3.74 | 0.362 [0.309, 0.415] | 1.20 | 0.319 | 0.95 | > 33 |
| 1+2+14 | 3.29 | 0.372 [0.308, 0.436] | 1.23 | 0.318 | 0.95 | > 33 |
| 1+1+15 | 3.11 | 0.392 [0.347, 0.437] | 1.30 | 0.328 | 0.98 | > 33 |
| `sink_window` 33 (1+32) | 33.0 | 0.540 [0.467, 0.612] | 1.79 | 0.426 | 1.26 | 33 |
| 1+2+30 | 1.57 | **0.187 [0.162, 0.212]** | **0.62** | 0.130 | 0.39 | > 33 |
| ceiling: `full` seed 1 | | 0.302 [0.227, 0.377] | 1 | 0.336 | 1 | |

(`native` 0.758, `sink_window` 3 / 5: 0.744 / 0.671 over 141-240.) On the long return a longer `sink_window` buys nothing
past 9 on the new scenes (9 / 17 / 33: 0.534 / 0.518 / 0.540), because 32 chunks don't reach back to the outward leg. Over
18-240 it still does (0.558 / 0.529 / 0.426). On the old 5 the return was 0.484 / 0.411 / 0.402.

| paired Δ, t 95% CI | chunks 141-240 (15 new) | scenes first closer | chunks 18-240 | by segment 1-40 / 41-140 / 141-240 | all 20 scenes, 141-240 | rule → reading |
|---|---|---|---|---|---|---|
| 1+2+6 - 1+4+4 | +0.022 [-0.023, +0.066] | 4/15 | +0.005 [-0.034, +0.044], 5/15 | -0.028 / -0.002 / +0.022 | +0.029 [-0.007, +0.066], 5/20 | A1 → no difference shown |
| 1+4+4 - `sink_window` 9 | +0.018 [-0.046, +0.081] | 5/15 | -0.028 [-0.089, +0.034], 7/15 | -0.035 / -0.067 / +0.018 | +0.016 [-0.034, +0.066], 7/20 | A2 → no difference shown |
| 1+6+2 - `sink_window` 9 | -0.017 [-0.067, +0.034] | 9/15 | -0.039 [-0.084, +0.006], 9/15 | -0.037 / -0.055 / -0.017 | -0.016 [-0.053, +0.022], 12/20 | A3 → no difference shown |
| 1+3+5 - 1+4+4 | +0.007 [-0.032, +0.045] | 6/15 | -0.001 [-0.038, +0.036], 6/15 | -0.022 / -0.002 / +0.007 | -0.002 [-0.033, +0.028], 10/20 | A4 → no difference shown |
| 1+8+8 - `sink_window` 17 | **-0.098 [-0.139, -0.057]** | 15/15 | -0.135 [-0.169, -0.102], 15/15 | -0.045 / -0.186 / -0.098 | -0.088 [-0.123, -0.054], 18/20 | B1 → **shown** |
| 1+4+12 - 1+8+8 | **-0.058 [-0.099, -0.017]** | 13/15 | -0.075 [-0.109, -0.041], 14/15 | -0.008 / -0.106 / -0.058 | -0.051 [-0.086, -0.017], 17/20 | B2 → **shown** |
| 1+12+4 - `sink_window` 17 | **-0.026 [-0.049, -0.003]** | 12/15 | -0.049 [-0.066, -0.031], 15/15 | -0.028 / -0.072 / -0.026 | -0.031 [-0.051, -0.011], 16/20 | B3 → **shown** |
| 1+2+14 - 1+4+12 | +0.010 [-0.034, +0.053] | 7/15 | -0.000 [-0.025, +0.025], 7/15 | -0.005 / -0.009 / +0.010 | +0.007 [-0.026, +0.039], 10/20 | B4 → no difference shown |
| 1+1+15 - 1+2+14 | +0.020 [-0.007, +0.048] | 4/15 | +0.010 [-0.010, +0.031], 5/15 | -0.003 / +0.004 / +0.020 | +0.028 [+0.005, +0.051], 4/20 | B5 → no difference shown |
| 1+2+30 - `sink_window` 33 | **-0.353 [-0.410, -0.296]** | 15/15 | -0.295 [-0.331, -0.259], 15/15 | -0.004 / -0.304 / -0.353 | -0.324 [-0.375, -0.273], 20/20 | B6 → **shown** |
| 1+2+6 - `sink_window` 9 | +0.039 [-0.026, +0.105] | 4/15 | -0.023 [-0.082, +0.036], 9/15 | -0.063 / -0.069 / +0.039 | +0.045 [-0.010, +0.100], 6/20 | |
| 1+6+2 - 1+4+4 | -0.035 [-0.079, +0.010] | 11/15 | -0.011 [-0.050, +0.028], 8/15 | -0.002 / +0.012 / -0.035 | -0.031 [-0.067, +0.004], 15/20 | |
| 1+6+2 - 1+2+6* | -0.056 [-0.106, -0.007] | 12/15 | -0.016 [-0.053, +0.021], 8/15 | +0.026 / +0.014 / -0.056 | -0.061 [-0.104, -0.018], 16/20 | post hoc |
| 1+2+30 33 - 1+2+14 17* | -0.185 [-0.245, -0.125] | 14/15 | -0.188 [-0.233, -0.143], 15/15 | -0.113 / -0.188 / -0.185 | -0.177 [-0.222, -0.132], 19/20 | |

\* computed for this note with `check_runs.py --workloads rq3_oab` (it reproduces the CSV rows exactly). The "all 20" column
includes the 5 scenes that generated the hypotheses, so it is reported, not decided on.

**Decision rule:**
- **A1: no difference shown.** 1+2+6 - 1+4+4 = +0.022 [-0.023, +0.066]. The mean is ≥ 0.02, but 11/15 scenes are farther and
  the reading needs 12. It is not equivalent either (the CI reaches +0.066). The segment shape of stage 14 repeats on new
  scenes: 2 + 6 is ahead early (-0.028) and behind on the long return (+0.022).
- **A2, A3, A4: no difference shown.** At 9 no split tried is told apart from `sink_window` 9 (1+4+4 +0.018, 1+6+2 -0.017) or
  from each other (1+3+5 vs 1+4+4 +0.007). None is equivalent either: each CI is wider than ±0.03.
- **B1, B2, B3, B6: shown, in the 5-scene direction.** These are upgraded from "direction" to "shown on held-out scenes":
  - 1+8+8 - `sink_window` 17 = -0.098, 15/15 (stage 11 R2: no sign);
  - 1+4+12 - 1+8+8 = -0.058, 13/15 (stage 12 R2);
  - 1+12+4 - `sink_window` 17 = -0.026, 12/15 (stage 12 R3, narrowly: the CI ends at -0.003);
  - 1+2+30 - `sink_window` 33 = -0.353, 15/15, at 0.62 of the seed spread (stage 14 R3).
- **B4: no difference shown, not equivalent.** 1+2+14 - 1+4+12 = +0.010 [-0.034, +0.053]. Over 18-240 (reported) it is
  -0.000 [-0.025, +0.025], inside ±0.03.
- **B5: no difference shown.** 1+1+15 - 1+2+14 = +0.020 [-0.007, +0.048]. As with A1, 11/15 scenes are farther, one short of
  the reading. On all 20 it is +0.028 [+0.005, +0.051], 16/20 farther, but that includes the 5 that suggested it.
- **Outcome: "A1 equivalent or no difference".** The pre-set reading: at 9 the split doesn't matter on these paths, within
  what 15 scenes show. So the 2-chunk-window rule stays the one recommendation, with "no gain over `sink_window` 9 on
  out-and-back paths" attached (neither A2 nor A3 is shown). Stage 14's "the window has to grow as the budget shrinks" is not
  supported on held-out scenes. Its 1+4+4 > 1+2+6 direction holds in the mean (+0.022) but isn't shown.
- **Not equivalence.** "Doesn't matter" here means "not told apart", not "shown equal". The CIs leave room for 1+2+6 to cost up
  to +0.066 against 1+4+4 and +0.105 against `sink_window` 9 on the return. The means at 9 rise as the window shrinks:
  1+6+2 0.517, 1+8 0.534, 1+4+4 0.551, 1+3+5 0.558, 1+2+6 0.573. A post hoc check, a per-scene slope of LPIPS on window length
  over the five, gives -0.008 per window chunk [-0.019, +0.003], 10/15 negative. That is about -0.045 from window 2 to 8, and
  not shown. The one shown contrast at 9, 1+6+2 - 1+2+6 = -0.056, 12/15, was picked after seeing the means; it is the largest
  of 10 possible pairs at 9, so it isn't evidence by itself.
- **Predictions.**
  - **At 9: right.** A1 guess +0.02 (-0.02 to +0.06), observed +0.022; A2 ≈ 0 (±0.04), observed +0.018; A3 -0.01 (-0.04 to
    +0.02), observed -0.017; A4 +0.01, observed +0.007. The expected readings were "same direction or no difference"; they
    were "no difference" (11/15 for A1). The guessed shape at 9 ("flat from 1+8 to 1+4+4, rising toward 1+2+6") is about what
    the means show.
  - **Replication: signs right, two sizes off.** B1 -0.098 (guess -0.07), B2 -0.058 (-0.03; "borderline", shown), B3 -0.026
    (-0.04), B4 +0.010 (0; "no difference", right). B5 +0.020 (guess +0.04, "pass"): wrong, it is half the old 5-scene effect.
    B6 -0.353 (guess -0.20): 1.8x larger, the second stage in a row in which the 33 gain was guessed too small.
  - **Coverage vs fidelity.** At 17 the order follows coverage down to a 4-chunk window (1+12+4 → 1+8+8 → 1+4+12) and flattens
    after. At 9 it runs against coverage: the worst-covering split (1+6+2, 16.4) has the lowest mean, and the best-covering one
    (1+2+6, 7.28) the highest. This is the third time fidelity has gone against coverage once the spread is thin (stage 13
    1+1+15, stage 14 1+2+6).

**Per scene** (chunks 141-240; n = new, o = the old 5; 101 and 160 are the loop-like ones):

| scene | `sw` 9 | 1+6+2 | 1+4+4 | 1+3+5 | 1+2+6 | `sw` 17 | 1+12+4 | 1+8+8 | 1+4+12 | 1+2+14 | 1+1+15 | `sw` 33 | 1+2+30 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| n70 | 0.686 | 0.695 | 0.696 | 0.751 | 0.759 | 0.762 | 0.735 | 0.683 | 0.619 | 0.590 | 0.567 | 0.782 | 0.235 |
| n71 | 0.569 | 0.600 | 0.619 | 0.623 | 0.701 | 0.630 | 0.630 | 0.509 | 0.445 | 0.424 | 0.460 | 0.679 | 0.270 |
| n97 | 0.680 | 0.673 | 0.571 | 0.594 | 0.700 | 0.728 | 0.708 | 0.668 | 0.414 | 0.433 | 0.376 | 0.640 | 0.258 |
| n99 | 0.574 | 0.547 | 0.538 | 0.575 | 0.716 | 0.484 | 0.498 | 0.441 | 0.322 | 0.339 | 0.387 | 0.560 | 0.160 |
| n101 | 0.446 | 0.537 | 0.599 | 0.454 | 0.451 | 0.376 | 0.414 | 0.347 | 0.341 | 0.303 | 0.310 | 0.424 | 0.105 |
| n146 | 0.482 | 0.551 | 0.557 | 0.594 | 0.573 | 0.460 | 0.450 | 0.396 | 0.358 | 0.346 | 0.406 | 0.418 | 0.177 |
| n149 | 0.519 | 0.615 | 0.627 | 0.585 | 0.634 | 0.478 | 0.489 | 0.417 | 0.371 | 0.393 | 0.405 | 0.727 | 0.208 |
| n158 | 0.379 | 0.459 | 0.502 | 0.469 | 0.530 | 0.333 | 0.275 | 0.232 | 0.208 | 0.232 | 0.334 | 0.419 | 0.151 |
| n160 | 0.451 | 0.362 | 0.576 | 0.719 | 0.655 | 0.301 | 0.297 | 0.285 | 0.310 | 0.404 | 0.430 | 0.327 | 0.151 |
| n165 | 0.594 | 0.339 | 0.301 | 0.346 | 0.306 | 0.642 | 0.599 | 0.515 | 0.371 | 0.180 | 0.278 | 0.451 | 0.216 |
| n169 | 0.536 | 0.454 | 0.551 | 0.640 | 0.502 | 0.461 | 0.403 | 0.315 | 0.250 | 0.294 | 0.333 | 0.453 | 0.135 |
| n171 | 0.416 | 0.406 | 0.370 | 0.363 | 0.397 | 0.444 | 0.413 | 0.364 | 0.324 | 0.314 | 0.318 | 0.472 | 0.187 |
| n175 | 0.381 | 0.366 | 0.405 | 0.417 | 0.421 | 0.382 | 0.372 | 0.353 | 0.296 | 0.277 | 0.310 | 0.577 | 0.196 |
| n176 | 0.553 | 0.482 | 0.660 | 0.579 | 0.581 | 0.619 | 0.484 | 0.362 | 0.432 | 0.505 | 0.497 | 0.570 | 0.177 |
| n178 | 0.739 | 0.667 | 0.697 | 0.665 | 0.670 | 0.670 | 0.614 | 0.419 | 0.372 | 0.546 | 0.470 | 0.591 | 0.174 |
| o83 | 0.416 | 0.382 | 0.431 | 0.457 | 0.584 | 0.438 | 0.344 | 0.304 | 0.253 | 0.279 | 0.298 | 0.379 | 0.118 |
| o103 | 0.510 | 0.525 | 0.574 | 0.488 | 0.683 | 0.330 | 0.358 | 0.340 | 0.302 | 0.354 | 0.456 | 0.388 | 0.219 |
| o141 | 0.551 | 0.594 | 0.686 | 0.646 | 0.668 | 0.483 | 0.398 | 0.378 | 0.464 | 0.420 | 0.513 | 0.471 | 0.200 |
| o151 | 0.446 | 0.436 | 0.357 | 0.325 | 0.359 | 0.454 | 0.429 | 0.363 | 0.237 | 0.231 | 0.247 | 0.460 | 0.127 |
| o168 | 0.495 | 0.423 | 0.423 | 0.403 | 0.441 | 0.347 | 0.298 | 0.366 | 0.339 | 0.295 | 0.314 | 0.310 | 0.159 |

At 9, splits differ within one scene by up to 0.36: in 160, 1+6+2 is at 0.362 and 1+3+5 at 0.719; in 165,
`sink_window` 9 is at 0.594 and every split at 0.30-0.35. The scene SD of the paired differences at 9 is 0.07-0.12 (guessed
0.07-0.09), against mean effects of 0.01-0.04. At 17 and 33 the effects are larger than that scatter. At 9 they are not,
and every policy there sits at 1.7-1.9x the seed spread. With one seed per scene, the scatter can't be split into seed noise
and a real scene effect.

**101 and 160 vs the other 13** (post hoc, chunks 141-240):

| | 101 | 160 | other 13, t 95% CI | other 13, first closer |
|---|---|---|---|---|
| A1 1+2+6 - 1+4+4 | -0.148 | +0.079 | +0.030 [-0.012, +0.072] | 3/13 |
| A2 1+4+4 - `sink_window` 9 | +0.153 | +0.125 | -0.001 [-0.068, +0.067] | 5/13 |
| A3 1+6+2 - `sink_window` 9 | +0.091 | -0.089 | -0.020 [-0.075, +0.036] | 8/13 |
| B1 1+8+8 - `sink_window` 17 | -0.029 | -0.016 | -0.109 [-0.153, -0.065] | 13/13 |
| B2 1+4+12 - 1+8+8 | -0.006 | +0.025 | -0.068 [-0.114, -0.023] | 12/13 |
| B5 1+1+15 - 1+2+14 | +0.007 | +0.026 | +0.021 [-0.012, +0.053] | 4/13 |
| B6 1+2+30 - `sink_window` 33 | -0.319 | -0.176 | -0.369 [-0.428, -0.310] | 13/13 |

The two loop-like scenes don't carry the 17 / 33 rows: the spread's gain there is a third of the others' or less at 17. In
both, `sink_window` 9 beats 1+4+4 by 0.12-0.15, the reverse of the loops (stage 8). Without them nothing changes in the
readings: A1 on the other 13 is +0.030, 10/13 farther, not shown.

**The old 5 scenes' new rows** (`figures/rq3_retention_oab/`, chunks 141-240, t CI over 5): 1+6+2 0.472, 1+3+5 0.464 (1+4+4
0.494, 1+2+6 0.547, `sink_window` 9 0.484). 1+6+2 - `sink_window` 9 = -0.012 [-0.067, +0.043], 3/5. 1+3+5 - 1+4+4 = -0.030
[-0.080, +0.020], 4/5. 1+2+6 - 1+3+5 = +0.083 [-0.010, +0.177], 5/5 farther. On the old 5, 1+2+6 is the outlier at 9. On the
new 15 it is the highest mean too, but only by 0.015-0.056.

**What the k slots hold** (`retention_slots.csv`, 15 new scenes, chunks 141-240; as simulated):

| | median age of k | same-pose ≥ 16 back: one / ±2 | `dist_to_kept_mean` | LPIPS 141-240 |
|---|---|---|---|---|
| 1+6+2 | 94 | 5% / 22% | 16.4 | 0.517 |
| 1+4+4 | 98 | 10% / 32% | 10.1 | 0.551 |
| 1+3+5 | 95 | 12% / 35% | 8.32 | 0.558 |
| 1+2+6 | 97 | 12% / 39% | 7.28 | 0.573 |
| 1+12+4 | 101 | 10% / 32% | 9.25 | 0.492 |
| 1+8+8 | 99 | 16% / 48% | 5.21 | 0.420 |
| 1+4+12 | 97 | 19% / 58% | 3.74 | 0.362 |
| 1+2+14 | 96 | 23% / 64% | 3.29 | 0.372 |
| 1+1+15 | 95 | 25% / 66% | 3.11 | 0.392 |
| 1+2+30 | 96 | 37% / 91% | 1.57 | 0.187 |

Stage 14's post hoc reading at 9 was that c-1..c-4 keep a frame consistent with the one before it on the long return, and
that the spread substitutes for them only when it is dense enough to hold the current view (±2 same-pose ≳ 55%). The means fit
it: at 9 every split is at 22-39%, and the means favour the window; at 17 the splits from 1+4+12 on are at 58-66% and are
the best. But 1+12+4 at 32% still beats `sink_window` 17, and at 9 nothing is shown, so this stays a reading.

**Cost** (`retention_cost.csv`, 15 new scenes): the KV at the last chunk is set by the budget alone: 9 → 6.04 GiB (median
chunk 375-381 ms), 17 → 10.88 GiB (492-507 ms), 33 → 20.55 GiB (1+2+30 730 ms, `sink_window` 33 761 ms). `full`: 145.7 GiB,
2130 ms, peak 157.1 GiB.

**What it means / next.**
- **RQ3 answer for Matrix-Game on out-and-back paths, now on held-out scenes.**
  - **17:** sink + a small window + smallest-gap spread beats `sink_window` 17, and more spread slots are better down to a
    4-chunk window. All shown on 15 new scenes: 1+12+4 -0.026, 1+8+8 -0.098, 1+4+12 -0.156 vs `sink_window` 17. Below a
    4-chunk window the curve is flat or turns back (B4, B5 not shown).
  - **33:** 1+2+30 is at 0.62 of the seed spread, -0.353 vs `sink_window` 33, 15/15. Doubling the budget under the rule
    (1+2+14 → 1+2+30) buys -0.185. Doubling `sink_window` (17 → 33) changes the return by +0.022 (no better).
  - **9:** nothing tried is told apart from `sink_window` 9, or one split from another. Every policy sits at 1.7-1.9x the seed
    spread. The 2-chunk rule isn't shown worse there, so it stays the single recommendation, with no gain at 9 on these paths.
- Stage 14's "budget-free rule not supported at 9" softens to "not resolved at 9". The 5-scene reversal (+0.053) shrinks to
  +0.022 on new scenes and isn't shown.
- Caveats: Matrix-Game only, one seed per arm, fidelity to the full-history session (not quality). The 15 scenes were picked by
  a fixed rule but share the builder and leg lengths. The window-trend and 1+6+2 - 1+2+6 rows at 9 are post hoc.
- Next candidates:
  - **a second seed at 9** on the 15 new scenes: seed-1 arms scored against `full` seed 1, which already exists there (5 splits
    × 15 = 75 runs, ~5 B200-h). It splits the per-scene scatter at 9 into seed noise and scene effect, and averages it down.
    More scenes alone would need ~60 to resolve 0.02 at a scene SD of 0.08.
  - the window at 33 (1+4+28, 1+8+24 vs 1+2+30; the 2-chunk window was never tested against other splits there);
  - a path that never revisits (needs new workloads and `full` references); LingBot at 17 with 1+2+14; quality metrics (not
    fidelity) for the recommended rule.

## Phase B stage 16: a second seed at budget 9, the 15 new out-and-back scenes, Matrix-Game (B200, 2026-11-24)

**Question.** Stage 15 left budget 9 unresolved on the out-and-back paths. No split was told apart from `sink_window` 9 or
from another split. The paired differences at 9 had a scene SD of 0.07-0.12, against mean effects of 0.01-0.04, and with one
seed per arm that scatter can't be split into seed noise and a real scene effect. This stage runs the five points of the
split curve at 9 again with session seed 1, on the same 15 scenes, and asks:
- **How much of the per-scene scatter at 9 is seed noise?** If most of it is, averaging seeds narrows the CIs. If most of it
  is scene effect, the best split at 9 depends on the scene, and more seeds won't change the mean.
- **With two seeds per scene, do A1-A4 of stage 15 resolve?** And do stage 15's two post hoc readings at 9 (a longer window
  is better; 1+6+2 beats 1+2+6) hold on a fresh noise draw?

**Arms** (`configs/experiments/rq3_retention_oab.yaml`, 75 new runs, all seed 1, clean, the 15 `rq3_oab_*` scenes):
`sink_window` 1+8 and `coverage gap per_scene` 1+6+2, 1+4+4, 1+3+5, 1+2+6 (the same tags as the seed-0 runs). Each run is
scored against `full` seed 1 of its scene, which stage 15 already ran as the ceiling. That is the default same-seed
reference, so one scoring pass does it (`evaluate.py runs/rq3_retention_oab --scorers fidelity --ref-root
runs/rq3_retention_oab`). With the same seed, an arm and its reference draw the same noise, as at seed 0. Seed 1 also reseeds
the per-scene tie-break RNG of `gap` (`policy_rng(seed, workload)`), so a second seed is a second draw of the whole session,
schedule included. Coverage is unchanged (simulated, chunks 141-240: `dist_to_kept_mean` 16.5 / 10.2 / 8.32 / 7.29 vs 16.4 /
10.1 / 8.32 / 7.28 at seed 0; same-pose ±2 23% / 31% / 35% / 40%). But in a given scene the seed-0 and seed-1 kept sets differ
at 93-96% of chunks and share 37% (1+2+6) to 78% (1+6+2) of their chunks over 141-240, the window included.
Cost estimate: stage 14's runs at 9 took ~2.5 min each plus ~6 min of load and VAE autotune per shard, so 75 runs in 8
shards ≈ 30 min a shard, ~4 B200-h.

**Analysis change.** `analysis/rq3_retention.py` takes `seeds` (default `[0]`: every earlier figure is byte-identical).
With several seeds, a policy counts only if it has every (scene, seed) session; a seed with no runs leaves nothing rather than
letting the other seed stand in. A scene's value is the mean over its seeds of the per-seed means, and CIs stay over scenes
(df 14). Two new tables:
- `fidelity_seeds.csv` (two or more seeds): per policy and per paired difference, the mean per seed, the seed mean with its
  CI, and the split of one seed's per-scene scatter into `noise_sd` (within a scene, across seeds) and `scene_sd` (across
  scenes of the seed mean, less its noise part). Also `noise_share` = noise var / (noise + scene var) and `seed_r`, the
  correlation over scenes of the two seeds.
- `fidelity_window.csv` (every set): per budget, the per-scene least-squares slope of LPIPS on window length over the
  split curve (`sink_window` 1+w and the per-scene `gap` splits). On the seed-0 15-scene set it reproduces stage 15's post hoc
  -0.008 [-0.019, +0.003], 10/15 (at 17, +0.010, 1/15 negative: there a longer window is worse, though the curve isn't linear).
New figure entries: `rq3_retention_oab15_2s` (seeds 0 + 1, the five policies at 9: the decision set) and
`rq3_retention_oab15_s1` (seed 1 alone). `check_runs.py --seeds` does the same, and checks traces per (scene, seed)
session. Tests: the experiment (75 seed-1 runs, new scenes only, the five tags), `complete_policies` / `scene_means` with
seeds, `seed_table` against a hand computation, `window_slopes`.

**Prediction (before the runs).** At 9 every policy is at 1.7-1.9x the seed spread on the return: its frames have diverged
from the reference about as far as an independent session would. Which split happens to drift less looks like chance, so most
of the scatter of the *differences* should be seed noise, while the *levels* (LPIPS per scene, e.g. 70 high, 158 low) should
be mostly scene. Guesses, chunks 141-240:
- **Noise share of the 10 paired differences at 9: median ≈ 0.7 (0.5-0.9), `seed_r` ≈ 0.2.** For the levels: noise share ≈
  0.3.
- **Seed 1 alone:** the stage 15 means shrink toward 0, to about half (A1 ≈ +0.01, A2 ≈ +0.01, A3 ≈ -0.01, A4 ≈ 0).
- **Two-seed:** A1 1+2+6 - 1+4+4 ≈ +0.015 (CI about ±0.035), A2 1+4+4 - `sink_window` 9 ≈ +0.01 (±0.045), A3 1+6+2 -
  `sink_window` 9 ≈ -0.015 (±0.04), A4 1+3+5 - 1+4+4 ≈ +0.004 (±0.03). Expected readings: A1-A3 "no difference shown"; A4
  borderline "equivalent".
- **A5 slope on seed 1 ≈ -0.004 per window chunk (CI ±0.011), A6 1+6+2 - 1+2+6 on seed 1 ≈ -0.02 (±0.05):** neither shown.

**Decision rule (fixed before the runs).** Decision set: the 15 new scenes, chunks 141-240, t 95% CI over scenes (df 14),
the same readings as stage 15 (CI excludes 0: **shown**; else CI inside [-0.03, +0.03]: **equivalent**; else |mean| ≥ 0.02
with ≥ 12/15 scenes on its side: **same direction, not shown**; else **no difference shown**).
- **A1-A4, the stage 15 rows, on the two-seed mean per scene** (`figures/rq3_retention_oab15_2s/fidelity_pairs.csv`). They were
  fixed before seed 0 ran, so seed 0 is fair data for them.
  - **A1** 1+2+6 - 1+4+4 > 0;
  - **A2** 1+4+4 - `sink_window` 9 < 0;
  - **A3** 1+6+2 - `sink_window` 9 < 0;
  - **A4** 1+3+5 - 1+4+4, either sign.
- **A5-A6, stage 15's post hoc readings, on seed 1 alone** (`figures/rq3_retention_oab15_s1/`). They were picked after
  seeing seed 0, so only the new draw can test them. The scenes are the same, so a pass generalizes over noise draws on
  these 15 scenes, not over scenes.
  - **A5** "at 9 a longer window is better": the window slope < 0 (`fidelity_window.csv`, budget 9);
  - **A6** 1+6+2 - 1+2+6 < 0.
- **S, the scatter split** (`figures/rq3_retention_oab15_2s/fidelity_seeds.csv`, 141-240): the median `noise_share` over the
  10 paired differences among the five policies at 9.
  - **S ≥ 0.5: seed noise.** The per-scene scatter at 9 is mostly a property of the draw, so a seed is worth about as much as
    a scene. From `noise_sd` and `scene_sd`, report how many scenes × seeds a CI of ±0.02 would need. If 15 scenes × 4 seeds
    or fewer would do, a third and fourth seed are the next step at 9. Otherwise, close budget 9 as "not told apart within the
    two-seed CIs" and move on.
  - **S < 0.5: scene effect.** Which split is best at 9 depends on the scene. The recommendation at 9 becomes "scene-dependent,
    no single split", with the mean effects as stated, and more seeds are not worth running.

Outcomes:
- **A1 shown > 0**, or **A5 shown < 0** (with A1 not shown < 0): at 9 on these paths the window has to be longer than 2. Stage
  14's "window grows as the budget shrinks" is back, and the recommendation becomes budget-dependent. A2 / A3 then say whether
  any split beats `sink_window` 9.
- **A1 shown < 0**: the 2-chunk rule holds at 9 too, i.e. it is budget-free on both path shapes.
- **A1 equivalent or no difference, and A5 not shown**: stage 15's reading stands (the 2-chunk rule stays, no gain over
  `sink_window` 9 on these paths), now with two seeds behind it. Stage 15's post hoc window trend is withdrawn if A5 is
  not shown on seed 1.
- **A2 or A3 shown < 0**: a split beats `sink_window` 9 on these paths, the first gain at 9 there.
- **A6 shown < 0**: 1+6+2 is the split to use at 9 on these paths. Otherwise it was the largest of 10 pairs picked after
  the fact.
- 6 decision rows plus S, no multiplicity correction (as in every stage).
- Reported, not part of the rule: seed 0 and seed 1 side by side per row; 18-240 and by segment; the per-scene table at 9
  for both seeds; 101 and 160 vs the other 13; ÷ seed spread; the slot table per seed; cost.

**Runs.** 75 runs in 8 shards over only the new runs (`--filter seed=1` and the five tags, `--shard I/8`). Jobs 23435803-10
ran 22:06-22:36, 26-29 min each, 3.66 B200-h in all. Each ran after `tests/test_kv_swap_matrixgame.py` (2 passed). Scored by
job 23435811 (`evaluate.py runs/rq3_retention_oab --scorers fidelity --ref-root runs/rq3_retention_oab`, 6.3 min, 75 runs
scored). All 75 are complete, 241 chunks each. For all four coverage arms, in every (scene, seed) session, the traced kept set
at every chunk is exactly the simulated one (`check_runs.py --trace-policy`, 35 sessions each; 0 chunks differ). The seed-0
figures (`rq3_retention_oab`, `_oab15`, `_oab20`) are byte-identical after the new runs.

Post-run fixes in `analysis/rq3_retention.py`, both in the stage 16 code only:
- In `fidelity_seeds.csv` the per-seed means of the level rows came out as Series (two columns with one name). Fixed, with a
  test.
- The two-seed slot and cost tables listed the 17 / 33 arms, which have only seed 0 and aren't in the fidelity rows. The
  trace tables now cover only the analysed policies, the reference and the regression repeats.
Every earlier CSV and PNG is still byte-identical.

**Results** (15 new scenes, chunks 141-240, LPIPS to `full` of the same seed; `figures/rq3_retention_oab15_2s/`,
`figures/rq3_retention_oab15_s1/`):

| | seed 0 (stage 15) | seed 1 | two-seed mean [t CI] | ÷ seed spread | two-seed 18-240 |
|---|---|---|---|---|---|
| `sink_window` 9 (1+8) | 0.534 | 0.563 | 0.548 [0.496, 0.601] | 1.82 | 0.576 |
| 1+6+2 | 0.517 | 0.545 | **0.531 [0.478, 0.583]** | 1.76 | 0.538 |
| 1+4+4 | 0.551 | 0.576 | 0.564 [0.510, 0.617] | 1.87 | 0.545 |
| 1+3+5 | 0.558 | 0.579 | 0.569 [0.509, 0.629] | 1.88 | 0.541 |
| 1+2+6 | 0.573 | 0.593 | 0.583 [0.520, 0.647] | 1.93 | 0.547 |
| ceiling: `full` seed 1 vs seed 0 | | | 0.302 [0.227, 0.377] | 1 | 0.336 |

Seed 1 is 0.02-0.03 farther from its reference than seed 0 for every policy, but the order is the same: 1+6+2 < 1+8 < 1+4+4 <
1+3+5 < 1+2+6 in both seeds.

| paired Δ, chunks 141-240 | seed 0 | seed 1 [t CI], first closer | two-seed [t CI], first closer | by segment 1-40 / 41-140 / 141-240 (two-seed) | two-seed 18-240 | `noise_share` / `seed_r` | rule → reading |
|---|---|---|---|---|---|---|---|
| A1 1+2+6 - 1+4+4 | +0.022 | +0.017 [-0.008, +0.042], 5/15 | +0.019 [-0.005, +0.043], 4/15 | -0.030 / -0.006 / +0.019 | +0.002 [-0.019, +0.023] | 1.00 / -0.17 | no difference shown |
| A2 1+4+4 - `sink_window` 9 | +0.018 | +0.013 [-0.048, +0.075], 7/15 | +0.016 [-0.042, +0.073], 7/15 | -0.032 / -0.071 / +0.016 | -0.031 [-0.079, +0.018] | 0.29 / 0.69 | no difference shown |
| A3 1+6+2 - `sink_window` 9 | -0.017 | -0.018 [-0.053, +0.016], 9/15 | -0.018 [-0.057, +0.022], 10/15 | -0.033 / -0.053 / -0.018 | -0.038 [-0.072, -0.003], 12/15 | 0.33 / 0.70 | no difference shown |
| A4 1+3+5 - 1+4+4 | +0.007 | +0.003 [-0.014, +0.020], 7/15 | **+0.005 [-0.017, +0.026]**, 8/15 | -0.020 / -0.007 / +0.005 | -0.004 [-0.024, +0.016] | 0.92 / 0.07 | **equivalent** |
| A5 window slope (per window chunk) | -0.008 | **-0.006 [-0.018, +0.006]**, 9/15 neg. | -0.007 [-0.018, +0.004], 9/15 | | +0.004 [-0.005, +0.014] | | (seed 1) no difference shown |
| A6 1+6+2 - 1+2+6 | -0.056 | **-0.049 [-0.104, +0.007]**, 9/15 | -0.052 [-0.097, -0.008], 11/15 | +0.029 / +0.025 / -0.052 | -0.009 [-0.043, +0.025] | 0.56 / 0.42 | (seed 1) no difference shown |
| 1+3+5 - `sink_window` 9 | +0.025 | +0.016 | +0.020 [-0.039, +0.080], 7/15 | | -0.034 | 0.28 / 0.70 | |
| 1+2+6 - `sink_window` 9 | +0.039 | +0.030 | +0.035 [-0.027, +0.096], 6/15 | | -0.029 | 0.20 / 0.79 | |
| 1+2+6 - 1+3+5 | +0.015 | +0.014 | +0.014 [-0.003, +0.032], 4/15 | | +0.005 | 1.00 / -0.42 | |
| 1+3+5 - 1+6+2 | +0.041 | +0.035 | +0.038 [-0.010, +0.086], 7/15 | | +0.003 | 0.64 / 0.33 | |
| 1+6+2 - 1+4+4 | -0.035 | -0.032 | -0.033 [-0.073, +0.006], 9/15 | | -0.007 | 0.61 / 0.36 | |

(A5, A6 decided on seed 1, `figures/rq3_retention_oab15_s1/`; their two-seed values are reported only. `noise_share` and
`seed_r` from `fidelity_seeds.csv`, 141-240.)

**The scatter split** (`fidelity_seeds.csv`, 141-240):

| | `single_sd` | `noise_sd` | `scene_sd` | `noise_share` | `seed_r` |
|---|---|---|---|---|---|
| the 4 splits - `sink_window` 9 | 0.077-0.118 | 0.045-0.062 | 0.064-0.105 | **0.20-0.33** | 0.69-0.79 |
| the 6 pairs of splits | 0.050-0.105 | 0.050-0.084 | 0-0.063 | **0.56-1.00** | -0.42-0.42 |
| levels (LPIPS per policy) | 0.10-0.12 | 0.05-0.08 | 0.08-0.11 | 0.23-0.51 | 0.49-0.79 |

Two seeds and 15 scenes give rough variance components: `scene_sd` 0 means a negative estimate truncated, in two rows.

**Decision rule:**
- **A1: no difference shown.** 1+2+6 - 1+4+4 = +0.019 [-0.005, +0.043], 11/15 farther. The mean is just under 0.02. It is not
  equivalent either, since the CI reaches +0.043. Seed 1 alone repeats seed 0 (+0.017 vs +0.022), and the segment shape repeats
  too (2 + 6 ahead early, behind on the return).
- **A2, A3: no difference shown.** At 9, neither 1+4+4 (+0.016) nor 1+6+2 (-0.018) is told apart from `sink_window` 9 with two
  seeds. The CIs barely narrowed (A2 ±0.058 vs ±0.064 with one seed), for the reason below.
- **A4: equivalent.** 1+3+5 - 1+4+4 = +0.005 [-0.017, +0.026], inside ±0.03. A 3-chunk and a 4-chunk window are the same at 9
  on these paths. It is the first "equivalent" reading of phase B.
- **A5: no difference shown on seed 1** (-0.006 per window chunk [-0.018, +0.006], 9/15 negative). The pre-set outcome
  withdraws stage 15's post hoc window trend at 9. The seed-1 mean has the same sign and about the same size (-0.006 vs
  -0.008), but a fresh draw doesn't show it.
- **A6: no difference shown on seed 1.** 1+6+2 - 1+2+6 = -0.049 [-0.104, +0.007], 9/15 closer. The mean replicates (-0.056 on
  seed 0), but the scene count doesn't (12/15 → 9/15). The two-seed CI, -0.052 [-0.097, -0.008], excludes 0. That is reported
  only: seed 0 picked the pair.
- **S = 0.58 (median of the 10 pairs) → "seed noise".** The median hides two groups, though:
  - **Spread vs no spread is a scene effect.** The four splits vs `sink_window` 9 have noise shares of 0.20-0.33 and
    seed-to-seed correlations of 0.69-0.79. Whether keeping any old chunks helps at 9 on the return depends on the scene, in
    both seeds. 165 gains 0.14-0.29 from every split in both seeds; 146 and 149 lose 0.04-0.12 from every split in both,
    158 from every split but 1+6+2 on seed 1 (up to 0.23).
  - **Which split is noise.** The six pairs of splits have noise shares of 0.56-1.00 and correlations of -0.42 to 0.42. How
    a given budget-9 spread is divided between window and spread slots barely depends on the scene. It depends on the draw.
  - **Scenes × seeds for a CI of ±0.02** (t, from these components):
    - A1: 14 scenes with 4 seeds, or 18 with 3; 15 scenes need 4 seeds.
    - A4: already equivalent (11 scenes with 4 seeds).
    - A6: 50 with 4 seeds.
    - A3: 49 / 44 scenes with 2 / 4 seeds.
    - A2: 103 / 95.
  - Per the rule, a third and fourth seed would size A1 (15 × 4 suffices). The rows against `sink_window` 9 can't be
    resolved by seeds, only by ~50-100 scenes.
- **Outcome: "A1 equivalent or no difference, and A5 not shown".** Stage 15's reading stands, now with two seeds behind it:
  - the 2-chunk-window rule stays the single recommendation;
  - at 9 on out-and-back paths it gains nothing over `sink_window` 9;
  - the window trend at 9 is withdrawn.
  To that it adds A4 (1+3+5 ≡ 1+4+4) and the split of the scatter: at 9, whether a spread helps is scene-dependent, while
  which split is used is within noise.
- **Predictions.**
  - **Scatter split: in range.** S was guessed at 0.7 (0.5-0.9), observed 0.58. `seed_r` was guessed at 0.2, observed 0.39.
    Level noise share: guessed 0.3, observed 0.23-0.51. The split into two groups (scene effect vs `sink_window`, noise among
    splits) wasn't foreseen.
  - **Seed 1 means: wrong.** They were guessed to shrink to about half of seed 0. They came out at 70-105% of it (A1 +0.017
    vs +0.022, A3 -0.018 vs -0.017, A6 -0.049 vs -0.056). The stage 15 means at 9 weren't flukes of the draw; they just
    aren't large against the scene scatter.
  - **Two-seed: about right.** A1 +0.019 (guess +0.015), A2 +0.016 (+0.01), A3 -0.018 (-0.015), A4 +0.005 (+0.004,
    "borderline equivalent": equivalent). A5 on seed 1 -0.006 (-0.004), A6 -0.049 (-0.02, too small). CI widths: A1 ±0.024
    (guess ±0.035; scene_sd ≈ 0 there), A2 ±0.058 (±0.045), A3 ±0.040 (±0.04).

**Per scene** (chunks 141-240, seed 0 / seed 1):

| scene | `sw` 9 | 1+6+2 | 1+4+4 | 1+3+5 | 1+2+6 |
|---|---|---|---|---|---|
| n70 | 0.686 / 0.664 | 0.695 / 0.656 | 0.696 / 0.680 | 0.751 / 0.712 | 0.759 / 0.733 |
| n71 | 0.569 / 0.544 | 0.600 / 0.512 | 0.619 / 0.689 | 0.623 / 0.714 | 0.701 / 0.722 |
| n97 | 0.680 / 0.744 | 0.673 / 0.679 | 0.571 / 0.693 | 0.594 / 0.660 | 0.700 / 0.646 |
| n99 | 0.574 / 0.596 | 0.547 / 0.599 | 0.538 / 0.558 | 0.575 / 0.615 | 0.716 / 0.581 |
| n101 | 0.446 / 0.402 | 0.537 / 0.435 | 0.599 / 0.393 | 0.454 / 0.382 | 0.451 / 0.387 |
| n146 | 0.482 / 0.577 | 0.551 / 0.631 | 0.557 / 0.612 | 0.594 / 0.625 | 0.573 / 0.672 |
| n149 | 0.519 / 0.566 | 0.615 / 0.657 | 0.627 / 0.672 | 0.585 / 0.662 | 0.634 / 0.636 |
| n158 | 0.379 / 0.433 | 0.459 / 0.405 | 0.502 / 0.647 | 0.469 / 0.619 | 0.530 / 0.663 |
| n160 | 0.451 / 0.486 | 0.362 / 0.522 | 0.576 / 0.665 | 0.719 / 0.675 | 0.655 / 0.633 |
| n165 | 0.594 / 0.658 | 0.339 / 0.520 | 0.301 / 0.475 | 0.346 / 0.424 | 0.306 / 0.418 |
| n169 | 0.536 / 0.521 | 0.454 / 0.425 | 0.551 / 0.376 | 0.640 / 0.384 | 0.502 / 0.478 |
| n171 | 0.416 / 0.494 | 0.406 / 0.483 | 0.370 / 0.496 | 0.363 / 0.504 | 0.397 / 0.559 |
| n175 | 0.381 / 0.535 | 0.366 / 0.527 | 0.405 / 0.472 | 0.417 / 0.452 | 0.421 / 0.478 |
| n176 | 0.553 / 0.613 | 0.482 / 0.506 | 0.660 / 0.615 | 0.579 / 0.663 | 0.581 / 0.640 |
| n178 | 0.739 / 0.609 | 0.667 / 0.610 | 0.697 / 0.600 | 0.665 / 0.597 | 0.670 / 0.652 |

Stage 15's extremes partly re-draw:
- In 160, 1+6+2 was 0.362 and 1+3+5 0.719 on seed 0; on seed 1 they are 0.522 and 0.675.
- In 169, 1+3+5 drops from 0.640 to 0.384.
- In 101, 1+4+4 drops from 0.599 to 0.393.
- 165 (every split far better than `sink_window`) and 146 / 149 / 158 (`sink_window` best) hold in both seeds: those are the
  scene effects.
Per scene, seed 1 has the same sign as seed 0 in 11/15 scenes for A2, 9/15 for A3, 8/15 for A1 and 10/15 for A4 / A6.

**101 and 160 vs the other 13** (post hoc, two-seed, 141-240): A1 is -0.077 in 101 and +0.023 in 160; on the other 13 it is
+0.026 [+0.004, +0.048], 10/13 farther. On the path-shaped out-and-back scenes alone, 1+2+6 is behind 1+4+4 at 9. But the 13
are a post hoc subset (stage 15 named 101 / 160 after seeing the data). A2 on the 13: +0.001 [-0.061, +0.062]; A3: -0.023
[-0.067, +0.021], 9/13; A6: -0.050 [-0.090, -0.010], 10/13 (160 alone is -0.202 the other way).

**Slots and cost.** The slot table pooled over both seeds (`retention_slots.csv`) matches the simulation: same-pose ±2
22% / 31% / 35% / 39% for 1+6+2 / 1+4+4 / 1+3+5 / 1+2+6, and `dist_to_kept_mean` 16.4 / 10.1 / 8.32 / 7.29. Cost is the
same as at seed 0: KV 6.04 GiB at the last chunk, median chunk 376-382 ms.

**What it means / next.**
- **RQ3 at budget 9 on out-and-back paths, Matrix-Game, two seeds.**
  - No split is told apart from `sink_window` 9. 1+3+5 and 1+4+4 are equivalent.
  - 1+2+6 sits behind 1+4+4 by +0.019 in the mean (not shown).
  - The 2-chunk rule stays the single recommendation across budgets, with no gain at 9 on these paths.
- **Why 9 doesn't resolve.** Whether a spread helps at all is a property of the scene: it is a large gain in some scenes and
  a loss in others, consistent across seeds. That puts the mean against `sink_window` 9 near 0 with a scene SD of ~0.06-0.10,
  and more seeds can't fix it. Among splits, the differences are mostly the draw, and small.
- **The next step at 9 per the rule:**
  - A1 alone could be sized with a third and fourth seed on the 15 scenes (15 × 4 for ±0.02): ~7 B200-h for `full` seeds 2, 3
    plus 1+2+6 and 1+4+4.
  - The stake is a 0.02 LPIPS difference between two policies that are both ~1.9x the seed spread from the reference. My
    reading is that it isn't worth the hours before the open questions at 33.
  - The rows against `sink_window` 9 would need ~50-100 scenes.
- Caveats: Matrix-Game only; fidelity to the full-history session of the same seed, not quality. The variance components come
  from 2 seeds × 15 scenes and are rough. Seed 1 also redraws the per-scene schedules, so "seed noise" includes schedule
  noise. The 13-scene rows are post hoc.
- Next candidates:
  - the window at 33 (1+4+28, 1+8+24 vs 1+2+30; the 2-chunk window was never tested against other splits there);
  - a third and fourth seed at 9 for A1 only (above);
  - something that predicts the scene effect at 9 (what makes 165 gain and 146 / 149 / 158 lose from a spread: e.g.
    same-pose coverage per scene vs the per-scene gain), which needs no GPU;
  - a path that never revisits; LingBot at 17 with 1+2+14; quality metrics for the recommended rule.
- *Done in [stage 17](#phase-b-stage-17-the-window--k-split-at-33-out-and-back-scenes-and-loops-matrix-game-b200-2026-11-27):
  the 2-chunk window holds at 33. 1+4+28 ≡ 1+2+30 on both sets; 1+8+24 is behind (+0.045 out-and-back, 13/15; +0.007
  loops); 1+16+16 is far behind on the return (+0.177, 15/15).*

## Phase B stage 17: the window / k split at 33, out-and-back scenes and loops, Matrix-Game (B200, 2026-11-27)

**Question.** At 33 the only phase B arm is 1+2+30 (stage 14, and on the 15 new scenes in stage 15). It beats `sink_window`
33 on both path shapes (out-and-back -0.353, 15/15; loops -0.110, 20/20), but no other split was tried at 33. Its 2-chunk
window comes from budget 17. There the split curve is monotone in k down to a 4-chunk window and flat below it (stage 15:
1+12+4 > 1+8+8 > 1+4+12 ≈ 1+2+14). This stage asks:
- **Is 2 still the right window at 33, or should the window grow with the budget?** Run 1+4+28 and 1+8+24 against 1+2+30.
- **Where does the curve at 33 bend?** At 33, 30 spread slots over ~240 chunks are dense: the youngest spread chunk is ~6
  back. So the spread may lose little by giving up a few slots, and 2, 4 and 8 may all read the same. To find out where a
  longer window starts to cost, the stage adds **1+16+16** (`gap_scene` at 33, window = k, as 1+8+8 is at 17). This was
  not in stage 16's plan. Without it, a flat result at 2-8 would need another stage.

**Arms** (3 new policy rows on each set, 120 runs, seed 0, clean): `coverage` **1+4+28**, **1+8+24** and **1+16+16**
`spread: gap, per_scene: true` (tags `coverage-k28-per_sceneTrue-sink1-spreadgap-window4`, `coverage-k24-…-window8`,
`coverage-k16-…-window16`).
- `rq3_retention_oab.yaml`: on all 20 out-and-back scenes, 60 runs.
- `rq3_retention.yaml`: on the 20 loops, 60 runs.

Baselines are already run: 1+2+30 and `sink_window` 1+32 on both sets (stages 14-15), the `full` seed-1 ceilings, and the
stage 11-15 splits at 17.

**Analysis change.** Two new kinds, `gap_scene_k28` (1+4+28) and `gap_scene_k24` (1+8+24). 1+16+16 is the existing
`gap_scene` kind at budget 33. The new kinds are listed before `gap_scene_k30`, so in `pairs` the longer window comes first:
1+4+28 - 1+2+30, 1+8+24 - 1+2+30, 1+8+24 - 1+4+28, and each - `sink_window` 33. With 1+16+16 the rows are 1+2+30 / 1+4+28 /
1+8+24 - 1+16+16. They use tri markers, as stage 15's window-side splits did ("3" / "4"). The x nudges at 33 are distinct:
1+16+16 1/1.5, 1+8+24 1/1.19, `sink_window` 1, 1+4+28 1.19, 1+2+30 1.32. `fidelity_window.csv` gains a row at 33 (windows
2/4/8/16/32), but that row is dominated by `sink_window` 33, so it is reported only. All six existing rq3_retention figure
sets rebuild with byte-identical CSVs and PNGs on the existing data. Tests cover:
- both experiments (3 × 20 new runs each, seed 0);
- the fixed `gap` kept sets of the three new splits at 241 and 61 chunks;
- the kinds, budgets, window lengths, rule rows, nudges, markers and dashes.

**Prediction (simulated from the policy alone, irreversibly, before the runs; `simulate_kept.py`).**

Out-and-back, 15 new scenes, chunks 141-240 (`--workloads rq3_oab --chunks 241 --late-from 141 --lap 0`; the old 5 in brackets):

| | `dist_to_kept_mean` | median age of k (youngest) | same-pose ≥ 16 back: one / ±2 | nearest of them to the kept set | LPIPS 141-240 (stage 15) |
|---|---|---|---|---|---|
| `sink_window` 33 (1+32) | 33.0 | | 26% / 29% | 30.7 | 0.540 |
| **1+16+16** | 2.48 (2.48) | 102 (23.5) | 26% / 70% (17% / 64%) | 1.8 | |
| **1+8+24** | 1.84 (1.84) | 99 (13) | 32% / 85% (24% / 82%) | 1.2 | |
| **1+4+28** | 1.64 (1.65) | 97 (9) | 37% / 92% (24% / 87%) | 1.0 | |
| 1+2+30 | 1.57 (1.57) | 96 (6) | 37% / 91% (27% / 88%) | 1.0 | 0.187 |
| *for scale, at 17:* 1+4+12 / 1+8+8 | 3.74 / 5.21 | 97 (15) / 99 (23) | 19% / 58%, 16% / 48% | 2.5 / 3.5 | 0.362 / 0.420 |

Loops, chunks 45-60 (defaults):

| | `dist_to_kept_mean` | median age of k (youngest) | keeps c-20 / any c-22..c-18 / c-40 | LPIPS 45-60 (stage 14) |
|---|---|---|---|---|
| `sink_window` 33 (1+32) | 2.04 | | 100% / 100% / 0% | 0.182 |
| **1+16+16** | 0.37 | 34 (18) | 43% / 100% / 49% | |
| **1+8+24** | 0.37 | 30 (9) | 55% / 100% / 57% | |
| **1+4+28** | 0.37 | 28 (5) | 56% / 100% / 61% | |
| 1+2+30 | 0.37 | 27 (3) | 60% / 100% / 62% | 0.073 |

Fixed-schedule `gap` (tests) at chunk 240:
- 1+4+28 keeps 0, 8, 16, …, 56, 68, 80, 86, …, 220, 231 (+ c-4..c-1);
- 1+8+24 keeps 0, 8, …, 48, 60, 72, 84, 94, …, 216, 229;
- 1+16+16 keeps 0, 16, 32, 44, 56, 66, 76, 90, 104, 122, 133, 144, 157, 170, 185, 200, 217.

At chunk 60 on the loops:
- 1+4+28 keeps every other chunk 0-54 plus 55;
- 1+8+24 keeps 0, 4, 6, …, 48, 51;
- 1+16+16 keeps 0, 4, 8, 12, 14, …, 32, 35, 38, 41.

Per scene, kept sets differ at 207 of 240 out-and-back chunks and 27 of 60 loop chunks, and all are distinct at the last chunk.

What the simulation says:
- **Out-and-back.** At 33 the window side costs little coverage until the window reaches 16. Coverage is 1.57 / 1.64 / 1.84
  / 2.48 for windows 2 / 4 / 8 / 16. Same-pose ±2 is 91 / 92 / 85 / 70%. The stage 14 reading that the spread works once ±2
  same-pose ≳ 55% holds for all four. The step from 2 to 8 is smaller than any step tried at 17: 1+2+14 → 1+4+12 was +0.45
  chunks of coverage, and 1+4+12 → 1+8+8 was +1.47.
- **Loops.** With at most 60 past chunks and 33 kept, every split keeps one chunk in two, so coverage is the same (0.37) for
  all four. All four hold a chunk within ±2 of one lap back at every chunk. They differ only in how much of the kept set is a
  contiguous recent run (c-1..c-w) and how much is every-other-chunk spread further back. The exact c-20 / c-40 shares fall
  a little as the window grows (60 → 43%, 62 → 49%). On the loops this is a clean test of contiguous recent context at
  equal coverage.

Estimates, out-and-back (15 new scenes, 141-240; 1+2+30 = 0.187, seed spread 0.302):
- **Coverage cost.** Within budget 17, fidelity moved ~0.04 per chunk of `dist_to_kept_mean` (1+4+12 → 1+8+8: +0.058 for
  +1.47). Doubling the budget under the rule gave ~0.11 per chunk (1+2+14 → 1+2+30: -0.185 for -1.72), but that also keeps
  twice as much. At 0.04-0.08 per chunk the costs are +0.003-0.006 (1+4+28), +0.011-0.022 (1+8+24) and +0.036-0.073 (1+16+16).
- **Window gain.** At 17, c-3 and c-4 were worth about what their coverage cost (1+4+12 ≈ 1+2+14, B4: +0.010 not shown; ~0.02).
  At 33 the spread already holds a chunk ~6 back, so a longer window adds less. Guess c-3..c-4 -0.005, c-3..c-8 -0.01,
  c-3..c-16 -0.015.
- **1+4+28 - 1+2+30 ≈ 0.000 (-0.02 to +0.02).** **1+8+24 - 1+2+30 ≈ +0.005 (-0.015 to +0.03).** **1+2+30 - 1+16+16 ≈
  -0.035 (-0.07 to -0.01).**
- The scene SD of paired differences between neighbouring splits was ~0.08 at 17 (B4), at levels twice as high. At 33 guess
  0.03-0.05, so a t CI of about ±0.02-0.03. Expected readings: W1 "equivalent", W2 "no difference" or "equivalent", W3
  "shown" or "same direction".

Estimates, loops (45-60; 1+2+30 = 0.073, seed spread 0.297): every split keeps the near-one-lap-back chunk. Stage 13 found
that once that is held, the exact c-20 does not matter (1+1+15 ≈ 1+4+12). Coverage is equal. **1+4+28 - 1+2+30 ≈ 0, 1+8+24 -
1+2+30 ≈ 0, 1+2+30 - 1+16+16 ≈ -0.01 (-0.03 to 0)** (c-40 drops from 62% to 49%). The scene SD of a difference between
similar arms is ~0.02 (stage 14's R5 CI was ±0.012), so the CIs should be about ±0.01. Expected: L1, L2 "equivalent"; L3
"equivalent" or a small "shown". This is the least certain guess: if contiguous recent context matters at equal coverage, a
longer window wins here.

**Decision rule (fixed before the runs).** Equivalence band ±0.03 as in stages 15-16. That is about a tenth of the seed
spread on both sets (0.302 / 0.297).

Out-and-back scenes: the decision set is **the 15 new scenes**, chunks 141-240, paired over scenes, t 95% CI (df 14),
`figures/rq3_retention_oab15/fidelity_pairs.csv`. All 20 are reported (`figures/rq3_retention_oab20/`), as in stage 15. Each
row reads:
- CI excludes 0: **shown**, in the direction of the mean;
- otherwise, CI inside [-0.03, +0.03]: **equivalent**;
- otherwise, |mean| ≥ 0.02 with ≥ 12/15 scenes on the side of the mean: **same direction, not shown**;
- otherwise: **no difference shown**.

The rows:
- **W1, "4 recent chunks vs 2 at 33"**: 1+4+28 - 1+2+30, either sign.
- **W2, "8 recent chunks vs 2 at 33"**: 1+8+24 - 1+2+30, either sign.
- **W3, "a 16-chunk window costs at 33"**: 1+2+30 - 1+16+16 < 0.

Loops: chunks 45-60, paired over the 20 scenes, bootstrap 95% CI, `figures/rq3_retention/fidelity_pairs.csv`. The same
readings, with ≥ 16/20 for "same direction". **L1, L2, L3** are the same three rows.

Outcomes:
- **The 2-chunk window holds at 33** if none of W1, W2, L1, L2 is shown < 0. The recommendation for Matrix-Game stays "sink
  + c-1, c-2 + smallest-gap spread" at 17-33 on both path shapes.
  - Where those rows also read "equivalent", the window length is not load-bearing at 33 within ±0.03 (2-4 or 2-8).
  - If any is shown > 0, a 2-chunk window is the best tried, not just as good.
- **The window should grow with the budget** if W1 or W2 (or L1 or L2) is shown < 0 and no row is shown > 0 on the other
  set. Then the best window is ≥ 4 at 33 and 2-4 at 17 (B4 flat). The rule becomes "window ≈ budget / 8", still
  path-free.
- **Path-dependent split at 33** if a row is shown < 0 on one set and > 0 on the other.
- **W3 / L3 shown < 0**: the curve at 33 bends between a window of 8 and 16. On the out-and-back scenes coverage goes from
  1.84 to 2.48 there and same-pose ±2 from 85 to 70%. **W3 / L3 equivalent**: at 33, 16 spread slots already capture the
  spread's gain over `sink_window` 33, and the split curve is flat from 2 to 16. Then what matters at 33 is having ≥ 16
  spread slots, not the split.
- Six decision rows, no multiplicity correction (as in every stage).
- Reported, not part of the rule:
  - all 20 out-and-back scenes and the old 5;
  - 18-240 / 18-60 and from chunk 34 (`check_runs.py --common-from 34`);
  - by segment (1-40 / 41-140 / 141-240) and by lap;
  - each split - `sink_window` 33 (all expected shown < 0);
  - 1+8+24 - 1+4+28 and 1+4+28 / 1+8+24 - 1+16+16;
  - 1+16+16 33 - 1+8+8 17 (what doubling the budget buys at window = k);
  - the window slope at 33;
  - 101 and 160 vs the other 13;
  - the per-scene table, the slot table and cost. Every arm at 33 has the same KV (~20.55 GiB at the last chunk) and chunk
    time (~0.73 s).

**Runs.**
- Out-and-back: 60 runs in 8 shards (`--filter policy=<3 tags> --shard I/8`), each ~7-8 runs × ~3.6 min plus ~6 min of load
  and VAE autotune, ~35 min.
- Loops: 60 runs in 4 shards of 15, ~1.1 min a run, ~23 min each.
- About 6 B200-h in all. Each shard runs `tests/test_kv_swap_matrixgame.py` first.
- Then one scoring job, after all 12: `evaluate.py runs/rq3_retention_oab --scorers fidelity` with `--ref-root
  runs/rq2_sweep`, then with `--ref-root runs/rq3_retention_oab`, as in stage 15; then `evaluate.py runs/rq3_retention
  --scorers fidelity --ref-root runs/rq2_sweep`.

**Ran.**
- Out-and-back: jobs 23558238-45 ran 16:41-17:49, 29-34 min each.
- Loops: jobs 23558246-49 ran 17:46-18:06, 17-18 min each.
- In all 5.38 B200-h. Each shard ran `tests/test_kv_swap_matrixgame.py` first (2 passed).
- Scoring: job 23558250, 6.4 min, 120 runs scored.

All 120 runs are complete (241 / 61 chunks). In every run the traced kept set at every chunk is exactly the simulated one
(`check_runs.py --trace-policy`, 20 sessions per tag and set; 0 chunks differ). The rebuilt CSVs only gain rows: no existing
row of `fidelity_pairs` / `_summary` / `_window` / `retention_slots` / `retention_cost` changed in any of the four seed-0
sets. The two-seed sets (`_oab15_2s`, `_oab15_s1`) are unchanged apart from their manifests' run lists.

Post-run fix in `analysis/rq3_retention.py` (plot only): the pre-set x nudge put 1+16+16 at 33 (`gap_scene`, 33 / 1.5 = 22)
inside the budget-17 cluster (17 / 1.5 .. 17 × 1.5), where it read as a 17 point. `NUDGE_AT` now moves only that point,
to 33 / 1.09. `gap_scene` at 9 and 17 keeps its nudge, and the stage 17 test checks that every 17 point lies left of every
33 point. CSVs unchanged.

**Results, out-and-back** (15 new scenes, chunks 141-240, LPIPS to `full`; `figures/rq3_retention_oab15/`; all 20 /
the old 5 from `_oab20` / `_oab`):

| | 141-240 | ÷ seed spread | 18-240 | all 20 | old 5 |
|---|---|---|---|---|---|
| `sink_window` 33 (1+32) | 0.540 | 1.79 | 0.426 | 0.505 | 0.402 |
| 1+16+16 | 0.364 | 1.21 | 0.277 | 0.347 | 0.297 |
| 1+8+24 | 0.232 | 0.77 | 0.166 | 0.217 | 0.172 |
| 1+4+28 | 0.192 | 0.64 | 0.133 | 0.180 | 0.144 |
| **1+2+30** (stage 15) | **0.187** | 0.62 | 0.130 | 0.181 | 0.165 |
| *at 17:* 1+4+12 / 1+2+14 / 1+8+8 | 0.362 / 0.372 / 0.420 | 1.20 / 1.23 / 1.39 | | | |

| paired Δ, t 95% CI, first closer | 141-240 | from 34 | 18-240 | by segment 1-40 / 41-140 / 141-240 | all 20 (141-240) | old 5 | rule → reading |
|---|---|---|---|---|---|---|---|
| **W1** 1+4+28 - 1+2+30 | **+0.005 [-0.006, +0.017]**, 7/15 | +0.003 [-0.006, +0.012] | +0.003 [-0.005, +0.011] | -0.000 / +0.001 / +0.005 | -0.001 [-0.013, +0.011], 10/20 | -0.021 [-0.054, +0.012], 3/5 | **equivalent** |
| **W2** 1+8+24 - 1+2+30 | **+0.045 [+0.024, +0.066]**, 2/15 | +0.039 [+0.024, +0.053] | +0.036 [+0.022, +0.049] | -0.000 / +0.035 / +0.045 | +0.036 [+0.017, +0.055], 5/20 | +0.008 [-0.042, +0.058], 3/5 | **shown > 0** (1+8+24 farther) |
| **W3** 1+2+30 - 1+16+16 | **-0.177 [-0.221, -0.133]**, 15/15 | -0.158 [-0.191, -0.126] | -0.147 [-0.177, -0.117] | -0.001 / -0.150 / -0.177 | -0.166 [-0.202, -0.131], 20/20 | -0.133 [-0.202, -0.064], 5/5 | **shown < 0** |
| 1+8+24 - 1+4+28 | +0.040 [+0.021, +0.058], 2/15 | +0.035 | +0.033 | -0.000 / +0.034 / +0.040 | +0.037, 2/20 | +0.029, 0/5 | |
| 1+4+28 - 1+16+16 | -0.172 [-0.210, -0.134], 15/15 | -0.155 | -0.144 | -0.001 / -0.149 / -0.172 | -0.167, 20/20 | -0.154, 5/5 | |
| 1+8+24 - 1+16+16 | -0.132 [-0.166, -0.099], 15/15 | -0.120 | -0.111 | -0.001 / -0.115 / -0.132 | -0.130, 20/20 | -0.125, 5/5 | |
| 1+16+16 - `sink_window` 33 | -0.176 [-0.217, -0.134], 15/15 | -0.160 | -0.148 | -0.003 / -0.153 / -0.176 | -0.158, 20/20 | -0.104, 5/5 | |
| 1+8+24 - `sink_window` 33 | -0.308 [-0.359, -0.257], 15/15 | | -0.259 | | -0.288, 20/20 | -0.229, 5/5 | |
| 1+4+28 - `sink_window` 33 | -0.348 [-0.401, -0.294], 15/15 | | -0.292 | | -0.325, 20/20 | -0.258, 5/5 | |
| 1+16+16 33 - 1+8+8 17 | -0.056 [-0.099, -0.014], 11/15 | -0.109 [-0.156, -0.062] | | -0.125 / -0.153 / -0.056 | | | |
| 1+16+16 33 - 1+4+12 17 | +0.002 [-0.034, +0.038], 7/15 | | -0.041 [-0.079, -0.003] | -0.117 / -0.047 / +0.002 | | | |

(The last two rows are `check_runs.py --pair`; the rest are from `fidelity_pairs.csv`, which `check_runs.py` reproduces.)

**Results, loops** (20 scenes, chunks 45-60, bootstrap CI; `figures/rq3_retention/`):

| | 45-60 | ÷ seed spread | 18-60 |
|---|---|---|---|
| `sink_window` 33 | 0.182 | 0.61 | 0.084 |
| 1+16+16 | 0.101 | 0.34 | 0.047 |
| 1+8+24 | 0.079 | 0.27 | 0.039 |
| 1+4+28 | 0.079 | 0.27 | 0.039 |
| **1+2+30** (stage 14) | **0.073** | 0.24 | 0.036 |

| paired Δ, bootstrap 95% CI, first closer | 45-60 | from 34 | 18-60 | by lap 1-20 / 21-40 / 41-60 | rule → reading |
|---|---|---|---|---|---|
| **L1** 1+4+28 - 1+2+30 | **+0.007 [-0.000, +0.015]**, 8/20 | +0.004 [-0.000, +0.010] | +0.003 [-0.000, +0.006] | +0.000 / -0.000 / +0.006 | **equivalent** |
| **L2** 1+8+24 - 1+2+30 | **+0.007 [+0.001, +0.012]**, 6/20 | +0.004 [+0.001, +0.008] | +0.003 [+0.001, +0.005] | +0.000 / -0.000 / +0.006 | **shown > 0** (inside ±0.03 too) |
| **L3** 1+2+30 - 1+16+16 | **-0.028 [-0.037, -0.021]**, 20/20 | -0.018 [-0.024, -0.013] | -0.011 [-0.015, -0.008] | -0.000 / -0.000 / -0.024 | **shown < 0** |
| 1+8+24 - 1+4+28 | -0.000 [-0.009, +0.007], 3/20 | -0.000 | -0.000 | | |
| 1+4+28 / 1+8+24 - 1+16+16 | -0.021, 17/20 / -0.022, 19/20 | -0.013 / -0.013 | -0.008 / -0.008 | | |
| 1+16+16 / 1+8+24 / 1+4+28 - `sink_window` 33 | -0.081 / -0.103 / -0.103, 20/20 each | -0.058 (1+16+16) | -0.036 / -0.045 / -0.045 | | |
| 1+16+16 33 - 1+8+8 17 | -0.191 [-0.224, -0.159], 20/20 | -0.199 | | -0.013 / -0.198 / -0.194 | |
| 1+16+16 33 - 1+4+12 17 | -0.135 [-0.165, -0.102], 19/20 | | -0.157 | -0.017 / -0.178 / -0.142 | |

Nothing differs before chunk 34, where all 33 past chunks are still kept, so lap 2 (21-40) is ~0 for the rows at 33.

**Window slope** (reported only). `fidelity_window.csv` at 33 (windows 2/4/8/16/32, `sink_window` included):
- out-and-back: +0.012 per window chunk [+0.010, +0.014], 0/15 negative;
- loops: +0.004 [+0.003, +0.004], 0/20 negative.

Without `sink_window` (post hoc, windows 2-16, per doubling):
- out-and-back: +0.057 [+0.043, +0.071], 0/15 negative;
- loops: +0.009 [+0.006, +0.012], 2/20 negative.

**Decision rule:**
- **W1, L1: equivalent.** 1+4+28 - 1+2+30 = +0.005 [-0.006, +0.017] on the return, +0.007 [-0.000, +0.015] on the loops.
  Both CIs are well inside ±0.03. A 2- and a 4-chunk window are the same at 33 on both path shapes.
- **W2: shown > 0.** 1+8+24 is 0.045 [0.024, 0.066] farther than 1+2+30, in 13/15 scenes. The cost is there from the out leg
  on (41-140: +0.035) and on all 20 (+0.036, 15/20). On the old 5 alone it isn't shown (+0.008, 3/5 farther).
- **L2: shown > 0, but small:** +0.007 [+0.001, +0.012], 14/20 farther. The CI is also inside ±0.03.
- **W3, L3: shown < 0.** 1+16+16 is 0.177 behind 1+2+30 on the return (15/15) and 0.028 behind on the loops (20/20).
- **Outcome: "the 2-chunk window holds at 33".** None of W1, W2, L1, L2 is shown < 0, and W2 / L2 are shown > 0, so 2 is
  the best window tried at 33 (tied with 4), not just as good. The recommendation for Matrix-Game stays **sink + c-1, c-2 +
  smallest-gap spread** at 17-33 on both path shapes. A 4-chunk window is equivalent at 33, as 1+4+12 ≈ 1+2+14 was at 17.
  The window does not grow with the budget: 2-4 at both 17 and 33.
- **W3 / L3 shown: the curve bends, and sooner than the rule's wording.** The pre-set reading was "between windows 8 and 16".
  On the out-and-back scenes the curve already costs from 4 to 8 (W2). The steps from window 2 → 4 → 8 → 16 are +0.005 /
  +0.040 / +0.132 on the return, and +0.007 / -0.000 / +0.022 on the loops. At 33 the curve is flat only between windows 2
  and 4.

**Prediction check.**
- **W1: right.** Guessed 0.000 (-0.02 to +0.02), got +0.005 "equivalent", as expected.
- **W2: wrong.** Guessed +0.005 (-0.015 to +0.03, "no difference or equivalent"), got +0.045, shown.
- **W3: reading right, size wrong.** Guessed -0.035 (-0.07 to -0.01), got -0.177: five times the guess and far outside the
  range.
- **Loops: about right.** L1 and L2 were guessed ≈ 0 and came out +0.007 each, but L2's CI just excludes 0. L3 was guessed
  -0.01 (-0.03 to 0) and came out -0.028, at the edge.
- **CI widths: about right.**
  - out-and-back: guessed ±0.02-0.03, got ±0.012 / ±0.021 / ±0.044;
  - loops: guessed ±0.01, got ±0.008 / ±0.005 / ±0.008.
- **The out-and-back estimate was a coverage slope taken from 17, and it doesn't transfer.**
  - At 17, fidelity moved ~0.04 per chunk of `dist_to_kept_mean`. At 33 it moves 0.07 (2 → 4), 0.21 (4 → 8) and 0.21
    (8 → 16) per chunk.
  - Across budgets the coverage order is also wrong. 1+16+16 at 33 has far better coverage than 1+4+12 at 17 (2.48 vs 3.74;
    same-pose ±2 70% vs 58%) but the same fidelity on the return (+0.002 [-0.034, +0.038]).
  - The guessed window gains (-0.005 to -0.015 for keeping c-3..c-16) didn't show: a longer window only cost.
- **On the loops, the open question went against the longer window.** The least certain guess was whether contiguous recent
  context helps at equal coverage. It doesn't: at the same coverage (0.37 for all four), the longer windows lose a little.
  The loss shows only in lap 3, where 1+16+16 keeps the exact c-40 in 49% of chunks vs 62% for 1+2+30.

**What sets the return-leg level at 17-33 (post hoc).** On the out-and-back return, the level follows the number of spread
slots k more closely than the budget or the coverage:

| k (spread slots) | 4 | 8 | 12 | 14 | 15 | 16 | 24 | 28 | 30 |
|---|---|---|---|---|---|---|---|---|---|
| split, budget | 1+12+4, 17 | 1+8+8, 17 | 1+4+12, 17 | 1+2+14, 17 | 1+1+15, 17 | 1+16+16, 33 | 1+8+24, 33 | 1+4+28, 33 | 1+2+30, 33 |
| `dist_to_kept_mean` | 9.25 | 5.21 | 3.74 | 3.29 | 3.11 | 2.48 | 1.84 | 1.64 | 1.57 |
| LPIPS 141-240 | 0.492 | 0.420 | 0.362 | 0.372 | 0.392 | 0.364 | 0.232 | 0.192 | 0.187 |

The 16 window chunks that 1+16+16 at 33 adds over 1+4+12 at 17 buy nothing on the return (+0.002). Doubling the budget by
adding spread slots (1+2+14 → 1+2+30) buys 0.185. The 16 extra window chunks do help on the out leg, though (41-140:
-0.047 vs 1+4+12 17, -0.153 vs 1+8+8 17).

One guess at why: on the return the content to reproduce is the out leg's, and only spread slots reach it. The window holds
the session's own recent return chunks. This is a post hoc reading over 9 cells, with no scene-level test. It also doesn't
hold at 9, where the window-heavy 1+6+2 was the best split (stage 15-16). On the loops coverage still orders the cells:
1+16+16 at 33 beats 1+4+12 at 17 by 0.135, 19/20.

**Per scene** (15 new scenes, chunks 141-240):

| scene | `sw` 33 | 1+2+30 | 1+4+28 | 1+8+24 | 1+16+16 | *1+4+12 at 17* |
|---|---|---|---|---|---|---|
| n70 | 0.782 | 0.235 | 0.245 | 0.326 | 0.539 | 0.619 |
| n71 | 0.679 | 0.270 | 0.268 | 0.329 | 0.431 | 0.445 |
| n97 | 0.640 | 0.258 | 0.260 | 0.338 | 0.501 | 0.414 |
| n99 | 0.560 | 0.160 | 0.173 | 0.276 | 0.383 | 0.322 |
| n101 | 0.424 | 0.105 | 0.104 | 0.131 | 0.227 | 0.341 |
| n146 | 0.418 | 0.177 | 0.155 | 0.187 | 0.287 | 0.358 |
| n149 | 0.727 | 0.208 | 0.230 | 0.246 | 0.432 | 0.371 |
| n158 | 0.419 | 0.151 | 0.138 | 0.173 | 0.243 | 0.208 |
| n160 | 0.327 | 0.151 | 0.132 | 0.141 | 0.249 | 0.310 |
| n165 | 0.451 | 0.216 | 0.248 | 0.302 | 0.384 | 0.371 |
| n169 | 0.453 | 0.135 | 0.120 | 0.117 | 0.214 | 0.250 |
| n171 | 0.472 | 0.187 | 0.194 | 0.233 | 0.358 | 0.324 |
| n175 | 0.577 | 0.196 | 0.203 | 0.224 | 0.284 | 0.296 |
| n176 | 0.570 | 0.177 | 0.176 | 0.238 | 0.452 | 0.432 |
| n178 | 0.591 | 0.174 | 0.234 | 0.213 | 0.476 | 0.372 |

- At 33 every split beats `sink_window` 33 in every scene, by 0.18 (160) to 0.55 (70) for 1+2+30. This includes 146 / 149 /
  158, where at 9 `sink_window` was best in both seeds (stage 16). The scene effect at 9 is gone at 33.
- W1 has no consistent sign: 1+4+28 is farther in 178 (+0.060) and 165 (+0.032) and closer in 146 (-0.022) and 160 (-0.019).
- W2: 1+8+24 is closer only in 169 and 160.
- W3: 1+16+16 is farther in every scene, by 0.08 (169) to 0.30 (70, 178). Per scene, its loss tracks the spread's gain over
  `sink_window` 33 (r = 0.70).

Loops per scene: L1 sits within about ±0.02 except loops 102 and 86, where 1+4+28 is 0.047 / 0.060 farther. 1+16+16 is farther
than 1+2+30 in all 20, by 0.001 (loop 5) to 0.087 (loop 33).

**101 and 160 vs the other 13** (post hoc; the readings don't change):

| row | 101 | 160 | other 13 |
|---|---|---|---|
| W1 | -0.001 | -0.019 | +0.008 [-0.005, +0.021] |
| W2 | +0.026 | -0.010 | +0.051 [+0.029, +0.073], 12/13 |
| W3 | -0.122 | -0.097 | -0.188 [-0.237, -0.139], 13/13 |

**Slots and cost** (`retention_slots.csv`, `retention_cost.csv`): the traced slot tables match the simulation.

| | out-and-back 141-240: same-pose one / ±2 | `dist_to_kept_mean` | median k age | loops 45-60: c-20 / c-22..c-18 / c-40 |
|---|---|---|---|---|
| 1+16+16 | 26% / 70% | 2.48 | 102 | 43% / 100% / 49% |
| 1+8+24 | 32% / 85% | 1.84 | 99 | 55% / 100% / 57% |
| 1+4+28 | 37% / 92% | 1.64 | 97 | 56% / 100% / 61% |
| 1+2+30 | 37% / 91% | 1.57 | 96 | 60% / 100% / 62% |

Coverage on the loops: 0.374 for 1+16+16, 0.367 for the other three.

Cost doesn't depend on the split. Every arm at 33 has 20.55 GiB of KV at the last chunk (peak 32.0 GiB). The median chunk
takes 730-744 ms on the out-and-back scenes (`sink_window` 33: 761 ms) and 706-707 ms on the loops.

**What it means / next.**
- **RQ3 at 33, Matrix-Game, both path shapes:**
  - the 2-chunk window is the best split tried, tied with 4 (equivalent within ±0.03 on both sets);
  - 8 is worse (+0.045 on the return, +0.007 on the loops);
  - 16 is far worse (+0.177 / +0.028).
  - With stages 13-15 at 17, the recommendation is one rule for 17-33 and both shapes: **sink + 2 recent chunks +
    smallest-gap spread of the rest** (2-4 recent is equivalent). It beats `sink_window` at the same KV by 0.35 on the
    return and 0.11 on the loops at 33.
  - At 9 it gains nothing on the out-and-back paths (stages 15-16).
- **The prediction method needs fixing before the next GPU stage.** The simulated coverage, scaled by a slope fitted at 17,
  missed W2 and W3 by 5-9x. On the return, the spread-slot count fits the 17-33 levels better (table above), but that is
  post hoc and fails at 9.
- Caveats: Matrix-Game only; fidelity to the full-history session of the same seed, not quality; one seed; 15 scenes decide
  the out-and-back rows (the old 5 alone don't show W2). The k reading and the 101 / 160 split are post hoc.
- Next candidates:
  - **A fidelity model over every phase B cell, no GPU.** Covers both sets and every policy × budget cell at
    budgets 5-33, from the existing `fidelity_summary` / `retention_slots` and per-scene values. Which kept-set statistic predicts
    the level: k, coverage, same-pose ±2, window, exact c-20 / c-40? Fit it on stages ≤ 16 and check it against stage 17,
    which the old method missed. It would also take up "what predicts the per-scene gain at 9" and give the next stage
    better guesses.
  - LingBot at 17 with 1+2+14 vs `sink_window` 17: does the rule carry to another model?
  - a path that never revisits (needs new workloads and `full` references);
  - quality metrics (not fidelity) for the recommended rule;
  - a 3rd / 4th seed at 9 for A1 only (stage 16).
- *The fidelity model is done in [stage 18](#phase-b-stage-18-a-fidelity-model-over-every-phase-b-cell-and-the-per-scene-gain-at-9-matrix-game-no-gpu-2026-11-28):
  the selected model (log2 coverage + log2 budget) passes the pre-set rule on neither set.*

## Phase B stage 18: a fidelity model over every phase B cell, and the per-scene gain at 9, Matrix-Game (no GPU, 2026-11-28)

**Question.** Stage 17's pre-run estimates scaled the simulated coverage by a slope fitted at 17, and missed W2 and W3 by
0.040 and 0.142 LPIPS. Two questions, both answered from runs already scored:
- **Which kept-set statistic predicts the fidelity level of a policy?** The candidates are spread slots k, coverage, same-pose
  ±2, exact same-pose (c-20 / c-40 on the loops), the window and the budget.
- **What predicts the per-scene gain of a spread at budget 9?** Stage 16: it is a scene effect, not seed noise.

**The check is held out, not blind.** The stage 17 cells stay out of every fit and of the model selection (a test feeds
the selection arbitrary stage 17 values and checks that nothing moves). But this stage was designed after their results were
written up. Stage 17's post hoc table already shows the return-leg level following k, roughly linearly, so both the k terms and
their linear form were known to fit those 9 cells, which include the 3 test cells. So a pass of a k model is weak evidence. Three
things limit the damage:
- selection uses the stage ≤ 16 cells only, with linear and log forms of k and coverage both in the list;
- the same model terms must work on the loops, where the post hoc reading didn't hold;
- the selected model's predictions for cells nobody has run are written to `prospective.csv` and committed. Those are the
  blind test, for the next GPU stage.

**Data.** Seed 0, Matrix-Game, every policy kind × budget cell at budgets 5-33 run on every scene of its set:

| set | scenes | window | cells ≤ 16 (fit) | stage 17 cells (test) |
|---|---|---|---|---|
| `oab15` | 15 new out-and-back | chunks 141-240 | 14 (4 `sink_window`, 10 splits) | 1+4+28, 1+8+24, 1+16+16 |
| `loops` | 20 | chunks 45-60 | 27 (4 `sink_window`, all irreversible and `readmit` kinds) | the same 3 |

Outcome: the level in `fidelity_summary.csv` (scene-mean LPIPS to `full` over the window). `native` and `sink_window` 3 are
outside 5-33.

**Predictors** (`analysis/rq3_fidelity_model.py: TERMS`), computed from the traced `ctx_chunks` (`sink_window`: from its definition),
averaged over the window's chunks within a scene, then over scenes: log2 B; log2 w; k and log2(1 + k) (nominal, 0 for
`sink_window`); `old`, kept chunks ≥ 16 back other than chunk 0; `cov` and log2 `cov` (`dist_to_kept_mean`); `exact` (share of chunks with
a same-pose chunk ≥ 16 back that keep one of them); `pose2` (one within ±2); log2(1 + `pdist`) (distance from the nearest of them to
the kept set). `c20`, `c40` exact shares are loops-only and reported beside them, not in the selection. The statistics were
checked against the published slot tables before any fit, with the outcome masked (`cov`, c-20, c-40 identical; `exact` / `pose2` /
`pdist` are scene means here, chunk-pooled there, so they differ in the 2nd digit on the out-and-back scenes).

**Models.** Least squares of the level on: each of the 10 terms alone; each of the 8 reach terms (all but log2 B, log2 w) + log2 B;
the same + log2 w; log2 B + log2 w. 27 in all, no interactions or 3-term models (14 cells on `oab15`). Coefficients separate per
set (the decision form); `pooled` (shared slopes, per-set intercept) reported, as is an intercept-only `null`.

**Selection (training cells only).** Leave one budget out (5 / 9 / 17 / 33 as folds), which is the extrapolation the next
guess needs; LOBO RMSE per set, averaged over the two sets; the lowest wins. LOCO (leave one cell out) reported.

**Success criterion (fixed before the fit), on the stage 17 cells:**
- **S1, level:** RMSE over the 3 cells ≤ 0.04 on each set.
- **S2, contrasts:** each of W1, W2, W3 (out-and-back) and L1, L2, L3 (loops), predicted vs observed, within max(0.03, half the observed
  CI width). Stage 17's own guesses missed W2 and W3.
- **S3, over scenes:** the model refit in each scene (its own 14 / 27 cells) has a lower test RMSE than log2 B alone and than coverage alone
  (the better of `cov` / log2 `cov` by LOBO), paired over scenes, CI excluding 0 (t on `oab15`, bootstrap on the loops), on each set.
- Also reported: `lookup`, i.e. predicting 1+2+30's level for all three. It is the baseline that matters for W1 / L1 and is hard
  to beat on the loops, where all of 33 sits within 0.03.

Readings:
- **S1 + S2 + S3 on both sets: the statistic predicts fidelity** (on these two paths, for held-out but not blind cells). The next GPU stage uses
  it for its estimates.
- **S1 + S2 + S3 on one set only: path-specific.** Say which and use the model only there.
- **S3 only, on a set:** better than the old method but not accurate enough to guess contrasts. Guess ranges from its LOBO RMSE.
- **Otherwise:** no listed statistic does it; the next stage's guesses go back to ranges from neighbouring cells.

**Scene gain at 9.** Outcome: per scene, level(split) - level(`sink_window` 9), mean of the 4 splits 1+6+2, 1+4+4, 1+3+5, 1+2+6 (stage 16:
which split is noise) and both seeds (each seed against `full` of its seed), 15 scenes, chunks 141-240. Predictors, nine:
`pose2`, log2 `cov`, log2(1 + `pdist`) (of the splits' kept sets in that scene, seeds and splits averaged); `n_same` (same-pose chunks ≥ 16
back per chunk, log2(1 + n), from the workload only); `ref_change` / `ref_revisit` (mean |pixel difference| of the `full` seed-0
session between consecutive chunk ends / between a chunk and its earlier same-pose chunks; keyframes 320×176); `seed_spread` (`full` seed 1
vs seed 0); `sw17` (`sink_window` 17 level); `gain17` (1+4+12 - `sink_window` 17). The last two are other-budget fidelity
outcomes. The gain at 9 is not built from them, but they share the reference session.
- **G1:** permutation p (20000, two-sided, Pearson r, 15 scenes) with Bonferroni over the nine < 0.05, and the same sign of r in both seeds.
- **G2:** G1, and the same sign on the old 5 scenes (seed 0) and on the loops (seed 0; there the splits are 1+4+4 and 1+2+6).
- Power: 15 scenes and nine predictors need |r| ≈ 0.68 for G1. The two seeds' gains correlate 0.69-0.79, so the gain is
  measured with reliability ~0.85 and |r| can't exceed ~0.92.

**Prediction (before the fit).** A k model (with log2 w or log2 B) is selected; it meets S1 and S2 on the out-and-back set, where the k table came
from, with W3 predicted near -0.13 and W2 near +0.05. On the loops coverage or k with a window term wins LOBO, and L3 is
missed because the 33 cells differ by less than the fit error. So I expect "path-specific" or "S3 only". For the gain at 9: nothing
passes G1; `sw17` or `gain17` is the largest |r|, about 0.5, because scenes where a short window drifts far gain most.

**Ran (no GPU).** `make_figures.py --only rq3_fidelity_model`, ~1.5 min on the login node. The protocol, code and tests were committed
before the fit (e9c8ad0). After the fit, two additions. Neither touches the selection, S1, S2 or the G rules, and the `cells`,
`contrasts` and `scene_gain*` CSVs are byte-identical before and after:
- the intercept-only row is called `mean` instead of `null` (pandas reads "null" back as NaN);
- `scene_test.csv` and `prospective.csv` gained the per-set model with the lowest LOBO (`set_best`), because the selected model's
  errors differ by set. Its S3 row is post hoc.

**Results: levels** (`models.csv`; RMSE of the LPIPS level; LOBO = one budget left out, stages ≤ 16; test = the 3 stage 17 cells):

| model | oab15 LOBO | oab15 test (max error) | loops LOBO | loops test (max error) | mean LOBO |
|---|---|---|---|---|---|
| **log2 cov + log2 B** (selected) | 0.067 | 0.064 (0.074) | 0.045 | **0.010 (0.011)** | **0.056** |
| pose2 + log2 B | 0.065 | 0.043 (0.056) | 0.059 | 0.093 (0.100) | 0.062 |
| log2 B + log2 w | 0.073 | 0.091 (0.113) | 0.053 | 0.075 (0.101) | 0.063 |
| log2 pdist + log2 B | 0.070 | 0.070 (0.088) | 0.056 | 0.081 (0.087) | 0.063 |
| **k + log2 B** (lowest LOBO on oab15) | **0.054** | **0.027 (0.046)** | 0.084 | 0.032 (0.047) | 0.069 |
| log2 cov | 0.084 | 0.093 (0.127) | 0.065 | 0.029 (0.034) | 0.075 |
| log2 B | 0.086 | 0.102 (0.141) | 0.068 | 0.086 (0.092) | 0.077 |
| k | 0.060 | 0.016 (0.025) | 0.128 | 0.088 (0.144) | 0.094 |
| pose2 | 0.064 | 0.042 (0.053) | 0.132 | 0.262 (0.269) | 0.098 |
| exact | 0.079 | 0.063 (0.079) | 0.111 | 0.151 (0.155) | 0.095 |
| cov (linear) | 0.118 | 0.166 (0.218) | 0.105 | 0.211 (0.218) | 0.112 |
| log2 w | 0.141 | 0.243 (0.277) | 0.164 | 0.313 (0.343) | 0.152 |
| `mean` (intercept) | 0.139 | 0.227 (0.286) | 0.165 | 0.331 (0.338) | |
| c20 / c40 (loops only) | | | 0.133 / 0.153 | 0.253 / 0.245 | |

All 27 are in the CSV. The selected model's slopes, per set (intercept, log2 cov, log2 B): oab15 0.598, +0.046, -0.072; loops 0.646,
+0.064, -0.092. Pooled (shared slopes) it is also the lowest (LOBO 0.061 / 0.038), with the same out-and-back errors (test 0.065).

| contrast | observed [CI] | log2 cov + B | k + B | `lookup` | tolerance |
|---|---|---|---|---|---|
| W1 1+4+28 - 1+2+30 | +0.005 [-0.006, +0.017] | +0.003 ✓ | +0.021 ✓ | 0 ✓ | 0.030 |
| W2 1+8+24 - 1+2+30 | +0.045 [+0.024, +0.066] | +0.010 ✗ | +0.063 ✓ | 0 ✗ | 0.030 |
| W3 1+2+30 - 1+16+16 | -0.177 [-0.221, -0.133] | -0.031 ✗ | -0.147 ✓ | 0 ✗ | 0.044 |
| L1 1+4+28 - 1+2+30 | +0.007 [-0.000, +0.015] | 0.000 ✓ | +0.016 ✓ | 0 ✓ | 0.030 |
| L2 1+8+24 - 1+2+30 | +0.007 [+0.001, +0.012] | 0.000 ✓ | +0.048 ✗ | 0 ✓ | 0.030 |
| L3 1+2+30 - 1+16+16 | -0.028 [-0.037, -0.021] | -0.002 ✓ | -0.113 ✗ | 0 ✓ | 0.030 |

On the loops S2 tells the models apart only by what they get wrong: `lookup` and budget alone also score 3/3, because
every 33 split is within 0.03 of 1+2+30 there.

S3 (per-scene test RMSE of the model minus the baseline; `scene_test.csv`):

| set | model | vs log2 B | vs log2 cov |
|---|---|---|---|
| oab15 | log2 cov + B (selected) | -0.034 [-0.045, -0.023], 14/15 | -0.033 [-0.053, -0.013], 13/15 |
| oab15 | k + B (post hoc, set best) | -0.062 [-0.084, -0.041], 15/15 | -0.061 [-0.083, -0.039], 14/15 |
| loops | log2 cov + B (selected) | -0.041 [-0.065, -0.015], 16/20 | -0.007 [-0.015, +0.002], 13/20 |

**Decision (as pre-set):**
- **Out-and-back: S1 fails** (0.064 > 0.04). **S2 fails** (W1 only). **S3 holds** against both baselines. Reading: *"S3 only"*:
  better than budget or coverage alone, but not accurate enough to guess contrasts. Its W2 / W3 errors (-0.034 / +0.147) are about
  the same as stage 17's guesses (-0.040 / +0.142).
- **Loops: S1 and S2 hold** (0.010; 3/3), **S3 fails against coverage** (-0.007 [-0.015, +0.002]), holds against the budget alone. The
  readings didn't cover "S1 + S2 without S3". Strictly it is "otherwise". In substance, coverage with budget fits the loops well,
  but isn't shown to beat coverage alone, and S2 is easy there (table above: `lookup` also scores 3/3).
- **The selected model passes all three on neither set**, so the pre-set rule validates no statistic. The next stage's guesses go back
  to ranges around neighbouring cells, with the prospective table below as the model-based alternative.
- **A per-set choice, post hoc.** Picked by LOBO on the out-and-back training cells alone, `k + log2 B` (LOBO 0.054) does pass S1 (0.027),
  S2 (3/3) and S3 (0.062 better than either baseline) there. That is weak evidence for k: linear k was in the list because stage 17's
  post hoc table, which contains these test cells, suggested it, and 14 cells choose among 27 models. On the loops it has LOBO 0.084
  and misses L2 / L3 (L3 predicted -0.113 vs -0.028): the slot count ignores that at 33 the history (≤ 60 chunks) is already covered
  at every second chunk.

**What each statistic carries** (stages ≤ 16 cells, LOBO):
- Window length alone predicts nothing (0.141 / 0.164, against 0.139 / 0.165 for the set mean); exact c-20 / c-40 little (loops: 0.133 / 0.153
  against 0.165).
- Budget and coverage (log) each help and add to each other; linear coverage, the scale of stage 17's guess, is much worse (0.118 / 0.105).
- Same-pose ±2 alone is good on the out-and-back set (0.064) and useless on the loops (0.132, where it is ~1 in most cells).
- k alone fits the out-and-back set (0.060) and not the loops (0.128).
- log2 B + log2 w beats the budget alone on both sets (0.073 / 0.053) and is behind log2 cov + B (0.067 / 0.045).

**Prediction check.**
- **Selected model: wrong.** Guessed k with w or B; log2 cov + B was selected (k fails on the loops, as guessed).
- **Out-and-back: the guess described the per-set model, not the selected one.** k + B meets S1 and S2 as guessed (W3 -0.147 vs the guess -0.13,
  W2 +0.063 vs +0.05).
- **Loops: "L3 is missed" was wrong for the selected model** (passes within 0.03), right for k + B.
- **Overall reading:** guessed "path-specific" or "S3 only" (a k or coverage model winning on the loops was right: coverage + B). Got "S3 only" on out-and-back and an uncovered case on the loops.
- **Gain at 9:** guessed that nothing passes G1 and `sw17` / `gain17` is the largest. Right: `gain17`, r = 0.66.

**Scene gain at 9** (15 scenes, two-seed mean of the 4 splits minus `sink_window` 9; r per predictor):

| predictor | r | p (perm.) / p Bonf. | LOSO R² | seed 0 / seed 1 | old 5 | loops (r, p) |
|---|---|---|---|---|---|---|
| gain17 (1+4+12 - `sw` 17) | +0.66 | 0.006 / 0.051 | 0.22 | +0.69 / +0.56 | +0.31 | +0.47, 0.037 |
| ref_change | +0.55 | 0.034 / 0.31 | -0.05 | +0.60 / +0.47 | +0.43 | +0.02 |
| ref_revisit | +0.48 | 0.072 / 0.65 | -0.24 | +0.56 / +0.35 | +0.58 | -0.01 |
| sw17 level | -0.46 | 0.085 / 0.77 | -0.06 | -0.50 / -0.37 | +0.23 | +0.12 |
| seed_spread | +0.34 | 0.21 | -0.36 | +0.29 / +0.37 | -0.20 | +0.38, 0.10 |
| pose2 / n_same / logcov / logpdist | +0.26 / +0.24 / +0.14 / -0.24 | ≥ 0.29 | ≤ -0.21 | same signs | mixed | ≈ 0 / mixed |

- **G1: no predictor passes.** `gain17` is at the line (Bonferroni p 0.051 from 20000 permutations; 0.061 with 200000, seed-to-seed
  0.051-0.075), the rule needs < 0.05. Pearson r also needs |r| ≈ 0.68; it has 0.656.
- **`gain17` also keeps its sign** in both seeds, the old 5 and the loops (p 0.037 there). So do `ref_change` and `n_same`, but with loop r of
  only 0.02 and 0.14. Leaving out scene 165
  (the extreme of the gain) it keeps r = 0.64 (p 0.016, unadjusted). But `gain17` is itself a fidelity outcome of the same
  mechanism, at the other budget (a scene that gains from a spread at 17 gains at 9), so it describes the effect rather than explains it,
  and needs runs at 17.
- `ref_change` (how much the reference moves between chunks) is mostly scene 165: r 0.55 → 0.30 without it, and the loops don't repeat it.
- **Kept-set statistics don't predict the gain at 9** (|r| ≤ 0.26 for pose2, coverage, pdist of the splits' kept sets). Coverage barely
  varies across scenes at a fixed split (log2 cov 3.38-3.42), so it couldn't; pose2 does (0.16-0.97, set by scenes 101 and 160).
  What sets the scene effect of stage 16 is not in the list.

**Prospective predictions** (`prospective.csv`; kept sets simulated; refit on every cell incl. stage 17; committed before any of these
runs exists): the blind test for the next GPU stage. On the out-and-back set the last column is the per-set alternative; on the loops the per-set model is the selected one.

| cell | oab15 selected | oab15 k + B |
|---|---|---|
| 1+2+10, 13 | 0.427 | 0.452 |
| 1+4+8, 13 | 0.440 | 0.474 |
| 1+2+22, 25 | 0.304 | 0.280 |
| 1+4+20, 25 | 0.310 | 0.301 |
| 1+8+16, 25 | 0.322 | 0.344 |
| 1+1+31, 33 | 0.252 | 0.165 |
| 1+12+20, 33 | 0.274 | 0.282 |

The selected model predicts 0.264 at 1+2+30 on oab15 in the stage ≤ 16 fit (observed 0.187), so its 33 predictions are probably
too high. Loops (selected model; the per-set one is the same): 0.16 (25, any window), 0.088 (33), 0.25 / 0.32 (17, 1+2+14 / 1+12+4), 0.32-0.33 (13),
0.48 (9, 1+6+2). A 25-budget cell is the most informative next run: the two models
split there (1+8+16 0.322 vs 0.344; 1+2+22 0.304 vs 0.280), though by less than their LOBO RMSE (0.054-0.067), and 1+2+22 vs 1+8+16 as a contrast separates them more (-0.02 vs -0.06).

**What it means / next.**
- **The rule validates no kept-set statistic as a predictor of fidelity.** Coverage with budget is the best single description across
  both path shapes, good on the loops (RMSE 0.010 on the held-out cells) and insufficient on the return (0.064). On the out-and-back return
  the spread-slot count fits better, but that was known before this stage.
- **Guessing method for the next GPU stage:** paired-contrast guesses from `k + B` on out-and-back and from `log2 cov + B` on the loops, each
  with its LOBO RMSE as the range. Never one coverage slope scaled from 17.
- **The gain at 9 isn't explained by anything listed.** `gain17` is the closest (r 0.66, Bonferroni p 0.05-0.06, not shown), and describes
  the same scene effect at another budget.
- Caveats: Matrix-Game only; fidelity to the same-seed `full` session; 14 and 27 cells; 3 held-out cells per set that were already
  known; the cells share scenes, so cell errors are correlated; the scene-gain rows test nine predictors on 15 scenes (low power).
- Next candidates:
  - the blind test: 1+2+22 and 1+8+16 at 25 on both sets (the cells where the two models part; no new references needed);
  - LingBot at 17 with 1+2+14 vs `sink_window` 17;
  - a path that never revisits (needs new workloads and `full` references);
  - quality metrics (not fidelity) for the recommended rule.
- *The blind test is done in [stage 19](#phase-b-stage-19-the-blind-test-of-the-fidelity-models-at-25-out-and-back-scenes-and-loops-matrix-game-b200-2026-11-28):
  by the pre-set rule `k + log2 B` passes on the out-and-back scenes (it rests on seed 1) and neither model passes on the loops.*

## Phase B stage 19: the blind test of the fidelity models at 25, out-and-back scenes and loops, Matrix-Game (B200, 2026-11-28)

**Question.** Stage 18 ended with two candidate models of the fidelity level and committed their predictions for cells nobody has
run (`figures/rq3_fidelity_model/prospective.csv`, 89bcdfc). Which one predicts 1+2+22 and 1+8+16 at budget 25? No `sink_window`,
split or any other cell at 25 was ever run, so this is a blind test.
- **log2 cov + log2 B** (stage 18's selected model): coverage and budget.
- **k + log2 B** (the per-set best on the out-and-back scenes, a post hoc choice): spread-slot count and budget.

**Predictions (frozen; not refit).** The committed columns are for the **15 new out-and-back scenes** (`oab15`, the set the models
were fit on) and the 20 loops. They are not for all 20 out-and-back scenes: the 5 older ones weren't in the fit, and their levels
and contrasts differ (stage 17: W2 +0.008 there vs +0.045). The plan said "20 scenes": the 5 run too and are reported (`oab20`), but
do not decide.

| | 1+2+22 | 1+8+16 | contrast 1+2+22 - 1+8+16 | |
|---|---|---|---|---|
| oab15, log2 cov + B | 0.304 | 0.322 | **-0.017** | committed |
| oab15, k + B | 0.280 | 0.344 | **-0.064** | committed |
| oab15, `interp` | 0.264 | 0.311 | -0.046 | added (baseline) |
| loops, log2 cov + B | 0.159 | 0.165 | **-0.006** | committed |
| loops, k + B | 0.150 | 0.196 | -0.046 | **added** |
| loops, `interp` | 0.141 | 0.168 | -0.027 | added (baseline) |

- **The committed file has no `k + log2 B` prediction for the loops** (there the per-set best is the selected model), so it couldn't
  tell the two models apart on the loops. It is added here, before any run, by stage 18's recipe (least squares on all 30 loop
  cells). Stage 18 already knew that k + B misses the loops (L2, L3), so a fail there is expected, and only a pass would be news.
- **`interp`**, also added: the same-window splits at 17 and 33 interpolated in log2 B (loops: 1+4+12 stands in for 1+2+14, which wasn't
  run at 17). Stage 18 fell back on "ranges from neighbouring cells"; this is that fallback as a number, a reported baseline. Its
  out-and-back contrast, -0.046, lies between the two models' (-0.017, -0.064).
- Levels don't separate the models: the four out-and-back predictions differ by 0.022-0.024 from one model to the other, in opposite directions
  for the two cells, with the same mean (0.313 / 0.312). The contrast is what separates them. The seed noise of a 15-scene level at 9 is
  0.013-0.02.
- **Freeze.** `rq3_fidelity_model.py` used to rewrite `prospective.csv` on every rebuild. Now `freeze_prospective` never touches an existing
  file (it warns if the recomputed table differs), refuses to recreate a lost file if it would differ from the committed one
  (sha256 `ce17c5c0…`), and `rq3_blind25.py` checks that hash before it scores. Cells at 25 are outside stage 18's `BUDGETS` (5 / 9 / 17 / 33),
  so they can't enter its fit. Checked by rebuilding: every CSV of the 7 figure sets is byte-identical (below).

**Runs** (Matrix-Game, clean; 110 in all). `coverage` **1+2+22** and **1+8+16** `spread: gap, per_scene: true` (tags
`coverage-k22-…-window2`, `coverage-k16-…-window8`):
- seed 0 on the 20 loops (40 runs) and on all 20 out-and-back scenes (40);
- **seed 1 on the 15 new out-and-back scenes (30)**, scored against `full` seed 1, as in stage 16. **Not in the plan**: see the power check.

**Power check: can the planned scenes tell the models apart?** (`rq3_blind25/power.csv`). If one model's contrast is the true one and
the other's is 0.047 (oab15) / 0.040 (loops) away, the probability that the 95% CI contains the true prediction and not the other
(both / neither are the failures). The scene SD of the contrast at 25 is unknown; it was measured at 17 (1+2+14 - 1+8+8) and at 33
(1+2+30 - 1+8+24), and interpolated in log2 B:

| set | scene SD from | SD | 1 seed, told apart | 2 seeds |
|---|---|---|---|---|
| oab15 | 17 | 0.126 | 0.24 | 0.32 |
| oab15 | interpolated | 0.063 | **0.74** | **0.86** |
| oab15 | 33 | 0.038 | 0.95 | 0.95 |
| loops | 17 / interp / 33 | 0.061 / 0.024 / 0.012 | 0.78 / 0.95 / 0.95 | |

- **Out-and-back, one seed: not enough** (0.74 at the interpolated SD, below the target of 0.8, and 0.24 at the 17 SD). Doubling the scenes by
  the 5 older ones would give 0.86 too, but they aren't what the predictions are for.
- **So seed 1 is added on the 15 scenes** (30 runs, ~2 B200-h, references exist). Stage 16 found split-vs-split differences are mostly
  seed noise (share 0.56-1.00); the table takes 0.56, the low end. It gets 0.86 at the interpolated SD.
- **Loops, one seed: enough** (0.78-0.95), provided the added k + B prediction counts.
- Even two seeds would tell nothing at the 17 SD (0.32). Then the reading is "both", which is an answer too: these scenes can't separate the models.
- All of this is conditional on one model being exactly right. A truth between them, such as `interp`, reads "both" on out-and-back
  and "neither" on the loops.

**Decision rule (fixed before submitting)**, `rq3_blind25.py`:
- **Contrast.** 1+2+22 - 1+8+16, per scene. Out-and-back: `oab15`, chunks 141-240, mean over seeds 0 and 1 in each scene, t 95% CI over 15 scenes. Loops: 20
  scenes, chunks 45-60, seed 0, bootstrap CI. Reading: the CI contains the prediction of only log2 cov + B (**cov**), only k + B (**k**),
  **both**, or **neither**.
- **Level.** RMSE over the two cells of observed - predicted ≤ 0.04 (stage 18's S1), seed 0 (what was predicted). Two-seed levels are reported.
- **Verdict per set.**
  - CI names one model and its level is within 0.04: **that model passes the blind test on that set**.
  - CI names one model, level fails: **contrast only**.
  - **both: not told apart**. **neither**: no model.
  - out-and-back: if seed 0 alone names the other model than the two-seed mean, **seeds disagree**, no verdict.
- **What follows.** If k + B passes on out-and-back (and the loops read `cov`), the next stage's guesses use k + B on the return and log2 cov + B on
  the loops, as stage 18 recommended with ranges. If log2 cov + B passes on out-and-back, the k law is dropped there. If neither or both,
  the recommendation goes back to neighbouring cells (`interp`), with no model claimed.
- Reported, not part of the rule: `oab20` (seed 0); both seeds separately; `interp` contrast and levels; S2's tolerance, max(0.03, half the CI); `fidelity_pairs.csv`
  rows; the slot and cost tables; 18-60 / 18-240.

**Prediction (mine, before the runs).** The contrast comes out near the interpolation: out-and-back -0.045 (range -0.075 to -0.02), loops -0.027 (-0.045 to
-0.010). With half-widths of ~0.03 (two seeds) and ~0.011 on the loops, that reads **"both"** out-and-back (the CI contains both for an observed
contrast between -0.047 and -0.034) and **"neither"** on the loops. Levels 0.26 / 0.31 and 0.14 / 0.17: within 0.04 for both models on
both sets. The seed-1 contrast agrees with seed 0 to within 0.03.

**Kept sets (simulated).** Out-and-back 141-240: `dist_to_kept_mean` 2.13 / 2.71 (1+2+22 / 1+8+16), same-pose ±2 81% / 68%, youngest spread chunk 8 / 16 back;
the old 5: 2.12 / 2.71, 75% / 62%. Loops 45-60: 0.53 / 0.56, c-20 47% / 40%, c-40 45% / 39%, c-22..c-18 100% for both. Kept sets differ across scenes at
215 of 240 and 35 of 60 chunks. The cov columns equal `prospective.csv`'s.

**Plan of runs.** 8 out-and-back shards (70 runs: seed 0 all 20, seed 1 the 15 new) and 4 loop shards (40 runs), ~5 B200-h, each after `tests/test_kv_swap_matrixgame.py`.
One scoring job after all 12, as in stage 17.

**Changes.** New kinds `gap_scene_k22` / `gap_scene_k16` in `rq3_retention.py` (1+8+16 at 25 is window ≠ k, so not `gap_scene`); 25 gets an axis tick. 1+4+12 at 17 gets
its own x nudge (17 × 1.5 = 25.5 sat on the new points), so existing PNGs change there. `rq3_fidelity_model.py`: the freeze. New:
`analysis/rq3_blind25.py` (`figures/rq3_blind25/`, currently `power.csv`). Tests: both experiments, the kept sets of the two cells, kinds and positions, the freeze,
the reading / verdict rules, the power.

**Ran.**
- Out-and-back: jobs 23594494-501 ran 18:57-21:07, 30-34 min each (70 runs). Loops: jobs 23594502-05, 20:42-21:09, 12-13 min each (40 runs).
- In all 5.17 B200-h for the runs, 5.29 with scoring. Each shard ran `tests/test_kv_swap_matrixgame.py` first (2 passed in all 12).
- Scoring: job 23594506, 6.7 min, 110 runs scored, 0 errors.

All 110 runs are complete (241 / 61 chunks). In every session the traced kept set at every chunk is exactly the simulated one
(`check_runs.py --trace-policy`, both tags: 20 loop sessions, 35 out-and-back sessions; 0 chunks differ). `check_runs.py --pair` reproduces the
`fidelity_pairs` row of the contrast in every set. The rebuilt CSVs of all 7 sets only gain rows (no existing row changed), and `prospective.csv`
is unchanged (sha256 `ce17c5c0…`, also what `rq3_blind25.py` checked when it scored).

**Results** (`rq3_blind25/`; contrast = 1+2+22 - 1+8+16, LPIPS to `full`).

| set | seeds | observed contrast, 95% CI | 1+2+22 closer | contains: cov (-0.017 / -0.006) | k (-0.064 / -0.046) | `interp` (-0.046 / -0.027) | reading |
|---|---|---|---|---|---|---|---|
| **oab15** (decides) | 0+1 | **-0.079 [-0.116, -0.042]** | 14/15 | no | **yes** | yes | **k** |
| oab15 | 0 | -0.054 [-0.091, -0.016] | 11/15 | yes, by 0.001 | yes | yes | both |
| oab15 | 1 | -0.104 [-0.146, -0.062] | 14/15 | no | yes | no | k |
| **loops** (decides) | 0 | **-0.022 [-0.035, -0.011]** | 16/20 | no | no | yes | **neither** |
| oab20 (reported) | 0 | -0.046 [-0.077, -0.016] | 14/20 | yes | yes | yes | both |

(Seed 1 alone is not in `contrast.csv`; it is the `fidelity_pairs` row of `rq3_retention_oab15_s1`. The old 5 alone: -0.024, 3/5, [-0.094, +0.045].)

| level, LPIPS | 1+2+22 obs | 1+8+16 obs | RMSE over 2 cells: cov | k | `interp` |
|---|---|---|---|---|---|
| oab15, seed 0 (the rule) | 0.259 | 0.312 | 0.033 | 0.027 | **0.004** |
| oab15, seeds 0+1 | 0.263 | 0.342 | 0.033 | **0.012** | 0.022 |
| loops, seed 0 (the rule) | 0.126 | 0.149 | 0.026 | 0.038 | 0.017 |
| oab20, seed 0 (reported) | 0.248 | 0.295 | 0.044 | 0.041 | 0.016 |

All rule levels are within 0.04, so as expected **the levels don't separate the models**; only `oab20` misses 0.04. On the loops every model overpredicts
every cell (by 0.015-0.048).

Verdicts (`verdict.csv`, rule fixed before submitting):
- **oab15: k + log2 B passes** (reading k; level 0.027 ≤ 0.04). The seed-0 reading is "both", so the pre-set "seeds disagree" case (seed 0 alone naming the other single model) doesn't apply.
- **loops: neither**. The contrast is outside both models' predictions and inside `interp`'s.

Other rows (`fidelity_pairs.csv`; chunks 141-240 oab15, seed 0; 45-60 loops):

| | oab15 | loops |
|---|---|---|
| 1+2+22 - 1+8+16, 18-end (seed 0) | -0.052 [-0.075, -0.029], 13/15 | -0.010 [-0.016, -0.004], 15/20 |
| 1+2+22 at 25 - `sink_window` 33 | -0.281, 15/15 | -0.056, 18/20 |
| 1+2+22 at 25 - 1+2+30 at 33 (`check_runs.py --pair`) | +0.072 [+0.051, +0.094], 0/15 | +0.054 [+0.042, +0.066], 0/20 |
| 1+8+16 at 25 - 1+8+24 at 33 | +0.081 [+0.052, +0.110], 0/15 | +0.070 [+0.055, +0.086], 1/20 |
| 1+2+14 at 17 - 1+2+22 at 25 | +0.113 [+0.070, +0.157], 1/15 | not run at 17 |

By segment (oab15, seeds 0+1; chunks 1-40 / 41-140 / 141-240): the contrast is -0.004 / -0.078 / -0.079; the two splits are nearly the same for the first 40
chunks. By lap (loops): 0.000 / -0.003 / -0.019. S2's tolerance, max(0.03, half the CI) (reported): oab15, two seeds (0.037), k and `interp` in (0.015, 0.033), cov out (0.062); oab15, seed 0 (0.038), all three in (0.036 / 0.010 / 0.007); loops (0.03), all three in (0.017 / 0.024 / 0.005).

Cost, out-and-back / loops: KV 15.71 GiB (peak 27.2 / 27.0 GiB), median chunk 611-616 ms / 610-616 ms, the same for both splits (1+2+30 and
`sink_window` at 33: 20.55 GiB).

**Decision.** By the rule, log2 cov + B is ruled out on the out-and-back contrast, and k + B passes there; on the loops no model passes.
- The rule's "what follows" names two branches. The first (k + B on the return, log2 cov + B on the loops) required the loops to read `cov`;
  they read "neither". The second (nothing separates) is for "neither" or "both" on out-and-back, which isn't what we got. **The rule did not cover this
  combination, so I pick the cautious reading, not the first branch:** k + B is the leading description of the out-and-back levels at 25,
  and on the loops no model is claimed. Guesses for the next stage: k + B for out-and-back (range = its two-seed RMSE, about 0.01-0.03) and `interp` for the loops.
- **The k pass is weaker than the CI makes it look.** Post hoc, not part of the rule:
  - **The seed moves the contrast by more than scene noise.** Seed 1 minus seed 0 is -0.051 (SD 0.058 over scenes, t -3.4; seed 1 more negative in 11 of 15): the level of 1+8+16 rises
    by 0.060 and that of 1+2+22 by 0.009. The seed is shared by all scenes, so the t interval over scenes leaves the seed variance out and is too narrow.
    Two seeds can't estimate that variance. A rough combination of the two errors (scene SE 0.017, between-seed SE 0.025) puts the cov prediction about 2 SE away,
    not the 3.6 that the interval says. `interp` (-0.046) is 1.9 SE away by the scene interval alone and can't be told from k either.
  - **The "k" reading depends on seed 1.** Seed 0 alone reads "both", with the cov prediction inside by 0.001, and the result would have been "not told apart" without
    the extra 30 runs. The seed-1 runs were added before any run, so this is not a choice after seeing the result, but a third seed could change it.
  - Leaving out one scene at a time, all 15 two-seed readings stay k (cov never inside); only 169 would push `interp` out.
- The frozen predictions were fitted on seed 0 only, so a seed-1 shift in level is part of the prediction error.

**Prediction check (mine, before the runs).**
- Out-and-back contrast -0.045 (range -0.075 to -0.02) and the reading "both": **wrong**, -0.079 with reading k, and just outside the range. Right at seed 0 (-0.054), wrong for the seed effect.
- Loops contrast -0.027 (-0.045 to -0.010), "neither": **right** (-0.022, neither).
- Levels 0.26 / 0.31 and 0.14 / 0.17, within 0.04 of both models: **right** (0.259 / 0.312; 0.126 / 0.149, the loops' 1+8+16 is 0.048 from k, inside only as the two-cell RMSE).
- Seed-1 contrast within 0.03 of seed 0: **wrong** (0.051).

**What it means / next.**
- **On the out-and-back return, log2 coverage + log2 budget does worse than k + B at 25** (as on stage 18's test cells), by the pre-set rule; with the seed effect counted the evidence against it is about 2 SE. The spread-slot law k + B fits the 25 cells to RMSE 0.012-0.027
  in level and gets the sign and rough size of the contrast. Interpolating the 17 and 33 cells is better at seed 0 (level RMSE 0.004 vs 0.027), worse at two seeds (0.022 vs 0.012).
- **On the loops only the interpolation's contrast is inside the CI.** Both models miss. A log2 cov + B miss there is new: stage 18 recommended it for the loops.
- The recommendation of stages 13-17 is unchanged: sink + 2 recent chunks + smallest-gap spread. 1+2+22 at 25 is closer than 1+8+16 on both sets (14/15; 16/20) and
  than `sink_window` at 33 (15/15, 18/20) at 24% less KV.
- Caveats: Matrix-Game only; fidelity to the same-seed `full` session; the 5 old out-and-back scenes aren't in the decision set (there the contrast is only -0.024); the seed effect above; two cells per set.
- Next candidates:
  - **more seeds on the 15 scenes at 25**: 30 runs (~2 B200-h) a seed, plus 15 `full` references for each seed from 2 up. The seed effect on the contrast can't be sized from two, and k and `interp` differ by only 0.017;
  - LingBot at 17 with 1+2+14 vs `sink_window` 17;
  - a path that never revisits (needs new workloads and `full` references);
  - quality metrics (not fidelity) for the recommended rule.

## Phase B stage 20: does the spread rule carry to LingBot? 1+2+14 vs `sink_window` 17 (B200, 2026-11-28)

**Question.** On Matrix-Game at 17, sink + 2 recent chunks + smallest-gap spread (`coverage gap` per scene 1+2+14) is closer to the full
history than `sink_window` 1+16 on both path shapes (stages 13-17). Is that a property of the rule or of Matrix-Game? Same arms, same budget, LingBot.

**What exists (checked 2026-11-28).**

| | sessions in `rq2_sweep`, LingBot, seed 0 | chunks | s/run (wall, loops) |
|---|---|---|---|
| `full` / `native` | 20 loops, 5 out-and-back (`rq2_oab`) | OOM at 38 or 39 (38 on all 5 out-and-back) | 260 |
| `sink_window` 1+2 / 1+4 / 1+8 / 1+16 / 1+32 | same 25 scenes | 61 / 241 | 308 for 1+16 (165 of it the first 38 chunks), 424 for 1+32 |
| `coverage` (any) | none | | |
| any seed other than 0 | none (also none of `full`) | | |
| 15 `rq3_oab` scenes | none | | |

- LingBot has no `full` past chunk 37: 17 past chunks first evict at chunk 18, so the exact-reference window is **18-37** (20 chunks). Every other
  phase B figure takes the 1+32 session as LingBot's reference, and it evicts from chunk 34 on: at 45-60 it isn't full history and shares the `sink_window`
  arm's recent chunks, so it favours `sink_window`. New: the 150 other LingBot runs of `rq2_sweep` scored against `full` (job 23607236; only adds `eval.json`
  entries).
- Levels, 18-37, seed 0, LPIPS to `full`: `sink_window` 3 / 5 / 9 / 17 / 33 = 0.625 / 0.604 / 0.580 / 0.400 / 0.024 on the 20 loops (0.588 / 0.567 / 0.529 /
  0.373 / 0.023 on the 5 out-and-back scenes). There is room at 17. LPIPS to `full` is 0 until the first eviction in every budget and scene.
- All 40 scenes have 4524 tokens per chunk, so a seed fixes one noise tensor, identical in every scene of a set. That is why a seed is shared
  by all scenes.
- Seed effect, Matrix-Game: stage 19's shift was -0.051 on 1+2+22 - 1+8+16 at 141-240. Post hoc, over the 14 other seed-0 / seed-1 contrasts
  of the 15 new scenes (budget 9 splits and 25, three windows): |shift| 0.000-0.020, 13 within one SE. So the shared effect was large there and
  once; the design below doesn't need to know its size.

**Seeds: one per scene.** With a shared seed, a CI over scenes omits the seed effect. Sharing costs power too if I add seeds to the same scenes
(each seed needs new `full` references for all 20 scenes). Instead **every scene gets its own seed** (seeds 1-20 the loops, 21-40 the out-and-back
scenes): the noise then differs between scenes, so the CI over the (scene, seed) sessions covers the seed draw. It costs one extra `full` per
session. Seeds are fixed here; no seed is re-drawn. Two new config features (no model code): a policy entry's `seeds` may map workload -> seeds,
and `max_chunks: 38` stops a run after 38 chunks (noise and path stay those of the whole session; `tests/test_runner.py`).

**Scenes: 40.** The 20 loops and the 20 out-and-back scenes (5 `rq2_oab` + 15 `rq3_oab`): no out-and-back scene of LingBot has a cost reason to be left
out with `max_chunks` (about 190 s a run instead of 1210 s). The first 38 chunks are one swing out and back for the out-and-back scenes (out 20, back 20) and
the first lap and most of the second for the loops.

**Power** (`rq3_lingbot17/power.csv`). P(`shown`) for a true contrast, session SD = LingBot's own `sw17 - sw9` contrast (0.067, pessimistic: a bigger contrast) and
Matrix-Game's 1+4+12 - `sink_window` 17 in the same window (0.031). Seed SD 0.036 = stage 19's shift / sqrt 2:

| design | seed SD | effect 0 (should be 0.05) | -0.02 | -0.03 | -0.05 |
|---|---|---|---|---|---|
| shared seed 0, 20 loops (existing references) | 0.036 | **0.43** / 0.70 | 0.39 / 0.56 | 0.49 / 0.67 | 0.69 / 0.83 |
| own seeds, 20 scenes | 0.036 | 0.05 | 0.20 / 0.43 | 0.39 / 0.76 | 0.79 / 0.99 |
| **own seeds, 40 scenes** | 0.036 | 0.05 | 0.36 / 0.74 | **0.68 / 0.97** | **0.98 / 1.00** |
| own seeds, 40 scenes | 0 | 0.05 | 0.45 / 0.98 | 0.79 / 1.00 | 1.00 / 1.00 |

(Pairs: session SD 0.067 / 0.031.) The available scenes with the shared seed are not enough: the false-positive rate is 0.43-0.70 if the seed effect is as large as
stage 19's. 40 own-seed sessions detect -0.05 with 0.98+ and -0.03 with 0.68-0.97; below 0.02 they can't decide.

**Runs** (LingBot, `runs/rq3_lingbot17`, `configs/experiments/rq3_lingbot17.yaml`, clean, 143):
- **own** (120): `full`, `sink_window` 1+16, `coverage` 1+2+14 gap per scene, on all 40 scenes with their seed, chunks 0-37.
- **seed 0** (20): `coverage` 1+2+14 on the 20 loops, all 61 chunks, against rq2_sweep's seed-0 `full` / `sink_window` 1+16 / 1+32. Reported: is the seed-0
  answer the own-seed one, and the late window (45-60) against 1+32, which favours `sink_window`.
- **regression** (3): `sink_window` 1+16 (2 loops) and `full` (1 loop), seed 0, `max_chunks: 38`: must match rq2_sweep's frames exactly (code, env and
  `max_chunks` since 2026-10-25).
- Each shard first runs `tests/test_lingbot_evict.py`: LingBot has only ever evicted the oldest chunk, so the scattered kept sets of `coverage` are new
  on its cache (K/V must stay byte-identical over 61 chunks).
- Estimated 9.5 B200-h: 120 runs x ~200 s + `full` / 1+16 resets, 20 x 308 s, 8 model loads. About twice stage 19's, from the own-seed `full` references.

**Outcome.** LPIPS of the chunk's last frame to the `full` session of the same scene and seed, mean over **chunks 18-37** per session. Contrast: 1+2+14 - `sink_window` 17.
Scored with `evaluate.py --scorers fidelity --ref-policy lingbot=full`: own seeds with `--ref-root runs/rq3_lingbot17`, seed 0 with
`--ref-root runs/rq2_sweep`. Analysis: `analysis/rq3_lingbot17.py` (`figures/rq3_lingbot17/`), which doesn't touch the older figure sets.

**Decision rule (fixed before submitting).** Over the **40 own-seed sessions**, t 95% CI (df 39):
- CI excludes 0: **shown** (its sign); else CI inside ±0.03: **equivalent**; else |mean| ≥ 0.02 and ≥ 80% of sessions on the mean's side: **same direction, not shown**;
  else **no difference shown**.
- **Verdict:**
  - shown < 0: **the rule carries** to LingBot at 17;
  - shown > 0: **recency beats the rule** on LingBot;
  - equivalent: **no gain at 17**;
  - otherwise: **not told apart**;
  - the seed-0 loops shown in the other direction than the own-seed ones: **seeds disagree**, no verdict.
- **Gates:** LPIPS to `full` is 0 at chunks ≤ 17 for both arms in every session, and the regression reproduces rq2_sweep exactly. If either fails, no verdict.
- **Reported, not part of the rule:** loops and out-and-back separately (20 each); 18-27 / 28-37; the seed-0 loops and the loops' two-session mean; own minus seed 0 over
  the loops (the shared-seed effect) and the noise / scene split; seed spread (own-seed `full` vs seed-0 `full`, loops); the `sink_window` budget that 1+2+14 equals;
  45-60 against 1+32; cost. A `shown` smaller than 0.02 is written as such, not as a practical gain.
- Two multiplicity notes: one decision row, so no correction; the two halves (loops, out-and-back) are read as reported rows. If one half is
  shown < 0 and the other shown > 0, the verdict gets "path-dependent" added.

**Prediction (mine, before the runs).** The kept set changes less than at 17 on Matrix-Game: with ≤ 37 past chunks, both hold about half; `dist_to_kept_mean` over
18-37 is 0.35 (1+2+14) vs 1.31 (`sink_window` 17). Attention mass kept, chunks 18-33 on the loops (phase A, computed from the policy alone; LingBot at 1+32 context):
0.742 (1+2+14) vs 0.772 (`sink_window` 17); Matrix-Game 0.711 vs 0.752, where the spread still won, so mass says nothing about the sign. On Matrix-Game at 18-37 the
contrast was -0.081 (1+4+12) and -0.088 (1+1+15), 20/20, at a level of 0.253 for `sink_window` 17. LingBot's is 0.400, it looks more chaotic, and it leans on the previous
chunk far more (4.9x uniform against 2.3x), so I expect a **smaller effect: -0.03 (-0.08 to +0.02)**, "shown < 0" with about 55%, "no difference / same
direction" 30%, "shown > 0" 15%. Session SD 0.04-0.06. No strong view on loops vs out-and-back. Own minus seed 0 over the loops within ±0.02. At 45-60 against 1+32: -0.02 to +0.03, favouring `sink_window`.

**Ran.** Jobs 23608479-86 (8 shards, 00:46-03:38, 60-84 min each), 143 runs, all complete; scoring 23608487 (5.7 min). 9.4 B200-h for the runs, 9.5 with scoring (estimate 9.5).
Each shard passed `tests/test_lingbot_evict.py` first (2 passed in all 8). Every run is at the pre-run commit (5955bc1) on a B200.

**Gates: all pass.**
- LPIPS to `full` is 0 at chunks ≤ 17 for both arms in all 60 (scene, seed) sessions of the analysis (`checks.csv`).
- The 3 repeated seed-0 sessions reproduce rq2_sweep: 38 of 38 keyframe files byte-identical in each, so code, env and `max_chunks` changed nothing since 2026-10-25.
- In every session the traced kept set at every chunk is the simulated one (`check_runs.py --trace-policy`: 60 sessions of 1+2+14, 42 of `sink_window` 1+16, 0 chunks differ);
  1+2+14 keeps a different set in every session at chunk 37.
- The contrast recomputed straight from `eval.json`, outside the analysis code: -0.0781, 36/40, the same.

**Results** (`figures/rq3_lingbot17/`; contrast = 1+2+14 - `sink_window` 17, LPIPS to `full`, chunks 18-37, t 95% CI).

| set | sessions | `sink_window` 17 | 1+2+14 | contrast | closer | reading |
|---|---|---|---|---|---|---|
| **own seeds, 40 scenes (decides)** | 40 | 0.374 | 0.295 | **-0.078 [-0.103, -0.053]** | 36/40 | **shown < 0** |
| own seeds, loops | 20 | 0.404 | 0.318 | -0.086 [-0.118, -0.055] | 19/20 | shown < 0 |
| own seeds, out-and-back | 20 | 0.343 | 0.273 | -0.070 [-0.110, -0.029] | 17/20 | shown < 0 |
| shared seed 0, loops | 20 | 0.400 | 0.308 | -0.092 [-0.132, -0.052] | 19/20 | shown < 0 |
| loops, mean of both sessions | 20 | 0.402 | 0.313 | -0.089 [-0.119, -0.059] | 20/20 | shown < 0 |

| own seeds, other windows | 18-27 | 28-37 |
|---|---|---|
| 40 scenes | -0.063 [-0.085, -0.041], 34/40 | -0.094 [-0.128, -0.059], 36/40 |

**Decision: shown < 0, so the rule carries to LingBot at 17** (`verdict.csv`). Seed 0 is shown in the same direction, and so is each half, so neither "seeds disagree" nor "path-dependent" applies.

- **Shape over time.** 0 at chunk 18, growing to about -0.10 by chunk 26 and flat from there (-0.08 to -0.10 at 26-37). The gain isn't still growing at the end of the window.
- **Robustness (post hoc).** Leaving out any one session, the CI's upper end stays ≤ -0.050. The median is -0.059, above the mean: a few sessions gain a lot (out-and-back 178 -0.31, loop 36
  -0.24, out-and-back 160 -0.22). The 4 sessions where 1+2+14 is farther: loop 102 (+0.039), out-and-back 71 (+0.029), 99 (+0.054), 101 (+0.019). By motion, loops: turns -0.108 (5/5), pitch -0.124
  (3/4), forward -0.071 (5/5), strafe -0.061 (4/4), squares -0.049 (2/2). The 5 older out-and-back scenes -0.059 (5/5), the 15 new ones -0.073 (12/15).
- **Seeds** (`seeds.csv`). Own seed minus the shared seed 0 on the loops: +0.006 [-0.035, +0.046] (SE 0.019). No shared-seed effect shows here, but 20 scenes only bound it to about ±0.04, so stage 19's
  0.051 isn't clearly excluded either. On one loop the two sessions differ with a noise SD of 0.059 against a scene SD of 0.049 (noise share 0.59): much of the per-session scatter is noise.
- **Size against the seed.** Two `full` sessions with different seeds are 0.589 apart (seed spread, loops, 18-37; `levels.csv`). `sink_window` 17 is at 0.69 of that, 1+2+14 at 0.54. This is unlike Matrix-Game, where the
  seed spread (0.30) sat below every budget ≤ 17: LingBot's truncated sessions are still closer to their own full history than another seed is, though `sink_window` 9 (0.580) is already at the spread.
- **Late window, reported only** (`late.csv`, seed 0, loops, 45-60 against the 1+32 session, which favours `sink_window`): 0.551 vs 0.584, -0.033 [-0.063, -0.003], 13/20. Shown < 0 in spite of the
  bias, but barely, and both levels are close to the seed spread (a different window), so little range is left there.
- **Equivalent budget.** Interpolating the seed-0 `sink_window` curve puts 1+2+14 at budget ~20. **Don't use this number.** The curve between 17 and 33 is mostly eviction timing: `sink_window` 33 evicts first at chunk 34,
  so it reads 0.024 over 18-37 because it has hardly diverged. At 17 both arms start at chunk 18, which is why the contrast above is fair.
- **Cost** (`cost.csv`): identical for the two arms, KV 62.1 GiB, peak 106.5 GiB, 5.11 vs 5.13 s median chunk time. `full` at chunk 37: 131.2 GiB KV, 175.5 GiB peak, 9.0 s per chunk over 28-37.

**Against Matrix-Game** (same window 18-37, loops, seed 0, a different but neighbouring split): 1+4+12 -0.081 and 1+1+15 -0.088, 20/20 each, at a `sink_window` 17 level of 0.253; LingBot -0.086 (own seeds)
/ -0.092 (seed 0) at 0.40. The absolute gain is about the same; relative to the level it is smaller (21-23% against 32-35%). The two models' seed spreads differ, so neither comparison is one of matched units.

**Prediction check (mine, before the runs).**
- Contrast -0.03 (-0.08 to +0.02), "shown < 0" 55%: **reading right, size wrong**: -0.078 sits at the edge of the range, 2.6x the guess. I discounted the Matrix-Game effect for LingBot's leaning on the
  previous chunk, and that discount was wrong.
- Session SD 0.04-0.06: **wrong**, 0.077 (0.068 loops, 0.086 out-and-back), higher than both power-check proxies. The 40 sessions were worth having: at that SD 20 scenes would have given a CI of ±0.036.
- Own minus seed 0 within ±0.02: **right** (+0.006, though the CI is ±0.04).
- 45-60 against 1+32, -0.02 to +0.03: **wrong**, -0.033.

**What it means / next.**
- **RQ3 at 17, two models:** at equal KV bytes, sink + 2 recent chunks + smallest-gap spread stays closer to the full-history session than `sink_window` on both Matrix-Game and LingBot, on loops and on out-and-back
  paths. Keeping old chunks spread over history beats keeping only the recent ones; the rule needs no poses, scores or host memory. Phase A's attention mass would not have predicted the sign (the spread keeps less mass, 0.742 vs 0.772).
- Method: one seed per scene costs a `full` per session and makes the CI cover the seed draw. It also avoids the shared-seed false positives of the power check.
- Caveats: one split and one budget on LingBot (1+4+12 and 1+8+8 weren't run, so the window / k choice isn't tested there); chunks 18-37 only, with at most 37 past chunks, so the "spread" slots hold every other chunk and a
  session much longer than the cache isn't tested (Matrix-Game's larger gains are at 45-60 and 141-240); fidelity to the same-seed full session, not quality; commanded cameras, which LingBot doesn't follow closely, so "loops" aren't true returns.
- Next candidates:
  - **a LingBot full-history reference past chunk 37**: K/V in host memory, streamed per layer for the 15-20 chunks the GPU can't hold (a B200 node has 2 TB; 61 chunks are ~210 GiB). It would open the late window, where Matrix-Game's gain is largest;
  - the window / k split on LingBot at 17 (1+4+12, 1+8+8; about 190 s a run with `max_chunks`, references exist);
  - LingBot at 9, where fidelity has the least room (0.580 against a 0.589 seed spread), or 33 (needs the longer reference);
  - quality metrics (not fidelity) for the recommended rule on both models.

## Phase B stage 21: the window / k split on LingBot at 17, 1+4+12 and 1+8+8 vs 1+2+14 (B200, 2026-11-29)

**Question.** Stage 20 ran one split on LingBot: 1+2+14, closer to `full` than `sink_window` 17 by 0.078. The 2-chunk window comes from Matrix-Game (stages 13-17),
where windows of 1-4 tie and 8 and up cost. Is it the right window for LingBot, which leans on the previous chunk more (4.9x uniform attention mass, against 2.3x)?

**What it can test.** With at most 37 past chunks, 17 slots cover history almost equally in all three splits, so this is mainly a test of **how much contiguous recent
context matters at equal coverage**, not of coverage. Simulated with the 40 own seeds, chunks 18-37 (`kept.csv`):

| arm | `dist_to_kept_mean` (scene range) | at chunk 37 | contiguous recent chunks, mean | youngest k slot, median age | kept chunks shared with 1+2+14 | phase A mass kept, loops, 18-33 |
|---|---|---|---|---|---|---|
| 1+2+14 | 0.353 (0.352-0.356) | 0.55 | 3.6 | 3 | 17 | 0.743 |
| **1+4+12** | 0.357 (0.352-0.364) | 0.58 | 5.3 | 5 | 11.6 | 0.746 |
| **1+8+8** | 0.377 (0.366-0.394) | 0.65 | 8.8 | 10 | 11.9 | 0.752 |
| `sink_window` 1+16 | 1.309 | 2.97 | 16 | | 11.6 | 0.772 |

39-40 of the 40 sessions have their own kept set at chunk 37 in every split. About 5 of the 17 kept chunks differ between 1+2+14 and either split, as many as between 1+2+14 and
`sink_window`, so the arms aren't near-copies; only the coverage is alike.

**Design.** Stage 20's: the same 40 scenes with the same own seeds, `max_chunks: 38`, reference `full` of the same seed, LPIPS of the chunk's last frame, mean over chunks 18-37 per session, t 95% CI over the
40 sessions. `full`, `sink_window` 1+16 and 1+2+14 are reused from `runs/rq3_lingbot17`. The new runs get an experiment of their own
(`configs/experiments/rq3_lingbot17_split.yaml`, `runs/rq3_lingbot17_split`), so stage 20's run set, manifest and CSVs stay as they are. Analysis: `analysis/rq3_lingbot17_split.py`,
which imports stage 20's module unchanged.

**Runs** (82, clean): 1+4+12 and 1+8+8 on the 40 sessions (80), plus a **repeat of 1+2+14** on one loop (72, seed 19) and one out-and-back scene (146, seed 31). Stage 20's regression repeated `full` and
`sink_window` but never 1+2+14, which is the arm both decision rows are against, run by other jobs at another commit; 2 runs check it byte for byte. Each shard first runs
`tests/test_lingbot_evict.py`, extended to the kept sets of the two new splits.

**Cost.** Stage 20's 1+2+14 own-seed runs took 165 s each (chunk times and wall agree; sessions 188-220 s at most), and its 143 runs' 7.8 h of chunks took 9.4 B200-h with resets, loads and tests (~40 s a
run). 82 x ~205 s: **4.7 B200-h**, 8 shards of ~35 min, and ~3 min of scoring.

**Power** (`power.csv`, `mde.csv`). The SD of a split - split session contrast on LingBot is unknown. Three values, from stage 20 and Matrix-Game:

| session SD from | SD | CI half-width | smallest effect detected with 80% (one row / Holm's first step) | largest mean still read `equivalent` |
|---|---|---|---|---|
| Matrix-Game 1+4+12 and 1+8+8 - 1+2+14, 18-37, 20 out-and-back scenes (optimistic: the same kind of contrast, 0.029-0.030, but LingBot's other SDs are 2.5x Matrix-Game's) | 0.030 | 0.010 | 0.014 / 0.015 | 0.020 |
| **LingBot session noise**: two spread arms, each with stage 20's loop noise (0.057, own seed vs seed 0), correlated as 1+2+14 and `sink_window` are (0.29) | **0.068** | 0.022 | **0.031 / 0.034** | 0.008 |
| stage 20's own contrast (1+2+14 - `sink_window`) | 0.077 | 0.025 | 0.035 / 0.039 | 0.005 |

So **40 sessions detect a split effect of about 0.03**, 40% of stage 20's 0.078, and not less. Matrix-Game's effects in the same window are below that: 1+8+8 - 1+2+14 +0.021 [+0.007, +0.034] (16/20 farther),
1+4+12 - 1+2+14 +0.006 [-0.008, +0.020] on the 20 out-and-back scenes; 1+8+8 - 1+4+12 +0.010 [+0.000, +0.020] on the loops (1+2+14 was not run there). At SD 0.068 the chance to show +0.021 is 0.37 (0.77 for +0.033, the same effect scaled to
LingBot's level of 0.295; 0.99 for 0.05). If there is no difference at all, `equivalent` in both rows comes out only 34% of the time (a row: 56%). **A "not told apart" is a likely result and wouldn't mean "no difference"**; it
would bound the effect to about ±0.03-0.04. More sessions need new `full` references (~9 B200-h to double them), so that is a next step only if the answer turns on it.

**Decision rule (fixed before submitting).** Two decision rows over the 40 sessions, chunks 18-37: **D1 = 1+8+8 - 1+2+14** (the larger contrast, and twice the linear trend over log2 window 1, 2, 3), **D2 = 1+4+12 - 1+2+14**.
- Reading per row: Holm-adjusted t-test p < 0.05 over the two rows: **shown** (its sign); else 95% t CI inside ±0.03: **equivalent**; else |mean| ≥ 0.02 and ≥ 80% of sessions on the mean's side:
  **same direction, not shown**; else **no difference shown**. (Stage 20's reading, with the adjustment because there are two rows here.)
- **Verdict:**
  - any row shown < 0: **more recent context helps** (the rows named; if both are, 1+8+8 - 1+4+12 says which, as a reported row);
  - else any row shown > 0: **the 2-chunk window holds** (the longer window named is farther);
  - else both equivalent: **the window doesn't matter at 17 (2-8)**;
  - otherwise: **not told apart**. The recommendation then stays 1+2+14, by default and not by evidence.
  - A decision row shown in opposite directions on the loops and on the out-and-back scenes adds "path-dependent".
- **Gates** (`checks.csv`; any failure: no verdict): LPIPS to `full` 0 at chunks ≤ 17 in all four arms, 40 sessions each; traced kept sets = simulated ones at every chunk; the 2 repeats byte-identical to stage 20's
  keyframes (and equal LPIPS); 40 sessions with all four arms; the two old arms' session means equal stage 20's `scene_values.csv`.
- **Reported, not part of the rule** (unadjusted p): 1+8+8 - 1+4+12; each split - `sink_window` 17; curvature (1+4+12 against the mean of its neighbours); loops and out-and-back separately; 18-27 / 28-37; cost. A `shown` smaller
  than 0.02 is written as such, not as a practical gain.

**Prediction (mine, before the runs).** Stage 20's lesson was not to discount the Matrix-Game effect for LingBot's leaning on the previous chunk, so I take Matrix-Game's signs and sizes:
- **D1 +0.02** (-0.02 to +0.05), **D2 +0.005** (-0.02 to +0.03). The kept mass rises with the window (0.743 to 0.752) but it had the wrong sign at stage 20, so I give it no weight.
- Session SD 0.055-0.070 (noise, not a scene effect).
- Verdict: "not told apart" 50%, "the 2-chunk window holds" 30%, "more recent context helps" 12%, "doesn't matter" 8%.
- Both splits are shown closer than `sink_window` 17: 1+4+12 -0.073, 1+8+8 -0.058.
- D1 larger in 28-37 (+0.03) than in 18-27 (+0.01), as the sets diverge. No view on loops vs out-and-back.

**Ran.** Jobs 23631629-36 (8 shards, 2026-11-30 09:53-10:53, 35-39 min each, after a night in the queue), 82 runs, all complete; scoring 23631637 (2.6 min). 4.8 B200-h with scoring (estimate 4.7 + 3 min). Every
shard passed `tests/test_lingbot_evict.py` first (2 passed in all 8, now with the kept sets of the two new splits). Every run is at the pre-run commit (453d938), clean tree, B200.

**Gates: all pass** (`checks.csv`).
- LPIPS to `full` is 0 at chunks ≤ 17 in all four arms, 40 sessions each.
- The traced kept set is the simulated one at every chunk: 40 sessions of each of the four arms and the 2 repeats, 0 chunks differ.
- The 2 repeats of 1+2+14 reproduce stage 20's runs: 76 of 76 keyframe files byte-identical, LPIPS equal. So the arms of the two stages are comparable.
- 40 sessions with all four arms, and the old arms' session means equal stage 20's `scene_values.csv`. Stage 20's figure set is untouched.
- D1, D2 and 1+8+8 - 1+4+12 recomputed straight from `eval.json`, outside the analysis code: +0.0127, -0.0093, +0.0220, the same.

**Results** (`figures/rq3_lingbot17_split/`; LPIPS to `full`, chunks 18-37, t 95% CI, 40 own-seed sessions).

| arm | 1+2+14 | 1+4+12 | 1+8+8 | `sink_window` 1+16 |
|---|---|---|---|---|
| 40 sessions | 0.295 | 0.286 | 0.308 | 0.374 |
| loops / out-and-back | 0.318 / 0.273 | 0.304 / 0.268 | 0.334 / 0.283 | 0.404 / 0.343 |

| row | contrast | first closer | SD | p (Holm) | reading |
|---|---|---|---|---|---|
| **D1: 1+8+8 - 1+2+14** (decides) | **+0.013 [-0.008, +0.033]** | 19/40 | 0.064 | 0.22 (0.44) | no difference shown |
| **D2: 1+4+12 - 1+2+14** (decides) | **-0.009 [-0.031, +0.012]** | 21/40 | 0.067 | 0.39 (0.44) | no difference shown |
| 1+8+8 - 1+4+12 | +0.022 [+0.005, +0.039] | 13/40 | 0.052 | 0.011 unadjusted | shown > 0, reported only |
| curvature | -0.016 [-0.032, +0.001] | 23/40 | 0.051 | 0.06 unadjusted | no difference shown |
| 1+4+12 - `sink_window` 17 | -0.087 [-0.111, -0.063] | 36/40 | 0.075 | < 0.001 | shown < 0 |
| 1+8+8 - `sink_window` 17 | -0.065 [-0.087, -0.044] | 35/40 | 0.068 | < 0.001 | shown < 0 |
| 1+2+14 - `sink_window` 17 (stage 20) | -0.078 [-0.103, -0.053] | 36/40 | 0.077 | < 0.001 | shown < 0 |

| D1 / D2 | loops | out-and-back | 18-27 | 28-37 |
|---|---|---|---|---|
| 1+8+8 - 1+2+14 | +0.016 [-0.018, +0.050] | +0.010 [-0.017, +0.036] | +0.016 [-0.001, +0.032] | +0.010 [-0.018, +0.038] |
| 1+4+12 - 1+2+14 | -0.014 [-0.052, +0.024] | -0.005 [-0.029, +0.020] | -0.007 [-0.027, +0.012] | -0.012 [-0.038, +0.015] |

**Decision: not told apart** (`verdict.csv`). Neither row is shown and neither is equivalent (D2's lower end is -0.0308, just outside ±0.03; D1's upper end +0.033). Loops and out-and-back agree in sign, nothing is shown
in either, so no "path-dependent". As written before the runs, the recommendation stays 1+2+14 by default, not by evidence, and "not told apart" isn't "no difference".

- **What the 95% CIs do bound.** A window of 8 in place of 2 makes LingBot at most 0.008 closer and at most 0.033 farther; a window of 4 at most 0.031 closer and 0.012 farther. 1+2+14's gain over `sink_window` is 0.078 (0.065-0.087 over the
  three splits), so **the window's effect between 2 and 8 is less than half (≤ 43%) of 1+2+14's gain from keeping old chunks at all**. Raising the contiguous recent run from 3.6 to 8.8 chunks gains at most 0.008, even though LingBot leans on the previous chunk.
- **1+8+8 is farther than 1+4+12** (+0.022, 27/40 farther). This is a reported row: unadjusted p 0.011 (x3 for the three split pairs, post hoc: 0.034), so I don't count it as a finding. It has the sign and size of Matrix-Game's
  (+0.015 out-and-back, +0.010 loops, 18-37). Leaving out any one session its CI's lower end stays above 0 (+0.003). Its SD is the smallest (0.052): 1+4+12 and 1+8+8 are the closest pair over sessions (r 0.85 against 0.75 for each with
  1+2+14), so it is the easiest contrast to show, not the largest effect one expects.
- **Order of the arms**, not shown: 1+4+12 < 1+2+14 < 1+8+8 < `sink_window`. On Matrix-Game at 18-37 (20 out-and-back scenes) 1+2+14 < 1+4+12 < 1+8+8 < `sink_window`; the two models differ only in which of 2 and 4 comes first, a difference of 0.006-0.009 in both.
- **Shape over time.** D1 rises to +0.03 at chunk 22 and falls to about +0.01 from chunk 27; D2 dips to -0.03 at 27 and is back near -0.01 by 33. No trend in the second half.
- **A few sessions carry the means** (post hoc): loop 36 (+0.21, +0.18), out-and-back 97 (+0.20, +0.11) and loop 78 (+0.15, D1) are farther with the wider windows, loops 53 and 102 (D2 -0.19, -0.18) closer. The D1 median is +0.005. Loop 36 and
  out-and-back 97 are among the sessions where 1+2+14 gained most over `sink_window` at stage 20 (-0.24, -0.17), as regression to the mean would give. D1 and D2 correlate at 0.68 (they share the 1+2+14 arm).
- **Power, after the fact.** The SDs (0.064, 0.067) are what the LingBot-noise proxy said (0.068), so the half-widths (0.021, 0.022) are the planned ones. The observed D1 would need about 200 sessions for 80% power and D2 about 400; another 40 would narrow the CIs
  to ±0.015 for ~10 B200-h (three splits and a `full`), so they wouldn't settle it. Not worth running for this question.
- **Cost** (`cost.csv`): identical for all four arms: KV 62.1 GiB, peak 106.4-106.5 GiB, 5.11-5.13 s median chunk time. The split is free to choose.

**Prediction check (mine, before the runs).**
- D1 +0.02 (-0.02 to +0.05): **in range**, +0.013. D2 +0.005 (-0.02 to +0.03): **in range, wrong sign**, -0.009 (not shown either way).
- Session SD 0.055-0.070: **right** (0.064, 0.067).
- Verdict "not told apart" 50%: **right**.
- Splits against `sink_window` 17, -0.073 / -0.058: **right** on both readings, -0.087 and -0.065.
- D1 larger in 28-37 than in 18-27: **wrong** (+0.010 against +0.016).

**What it means / next.**
- **RQ3 at 17, LingBot:** what pays is spreading 8-14 slots over history. How many recent chunks sit beside them (2, 4 or 8) is within the noise of 40 sessions. The rule "sink + a few recent chunks + smallest-gap spread" doesn't
  depend on a LingBot-specific window; 2 and 4 are both safe picks, and 8 is the one the data lean against.
- Caveats: chunks 18-37 with ≤ 37 past chunks, so coverage is almost equal by construction and the split can't cost what it costs on Matrix-Game at 45-60 or 141-240 (there 1+8+8 gives up coverage); one budget; fidelity to the
  same-seed full session, not quality.
- Next candidates:
  - **a LingBot full-history reference past chunk 37** (stage 20's first candidate, K/V streamed from host memory): the only way to a window where the splits differ in coverage, which is where Matrix-Game's split effect is;
  - 1+12+4 on these sessions (40 runs, ~2.3 B200-h, references exist): coverage 0.47, between the splits and `sink_window`, where the curve must start to rise;
  - LingBot at 9, or quality metrics for the recommended rule on both models.

## Phase B stage 22: a LingBot `full` reference past chunk 37, K/V streamed from host memory (B200, 2026-11-30)

**Question.** Stages 20-21 stop at chunk 37, the last chunk `full` fits on a B200 (131 GiB KV, 175 GiB peak), where at most 37 past chunks make every 17-slot split cover history almost
equally. Can `full` run 61 chunks (210 GiB of KV) and stay exact, at an affordable time?

**Design** (`wmh/adapters/lingbot.py`, opt-in: model config `host_kv: {gpu_chunks: G}`; without it the adapter builds the same `_KVCache` as before).
- The first G cached chunks stay in the existing per-layer GPU buffers. From the G-th on, a chunk's K/V goes to page-locked host memory (`cudaHostRegister`, one 3.45 GiB slot per chunk,
  registered when first needed, kept for the process).
- In every forward (4 denoising + 1 cache update), each layer's whole context is assembled in one staging buffer shared by all layers, in session order: GPU chunks, host chunks, in-flight chunk. The kernel gets
  one contiguous K and V with the bytes, order and positions one GPU buffer would hold (keys are cached after RoPE). Nothing is approximated, evicted or split across calls.
- Copies are on the compute stream, so they are ordered with the kernels; no prefetch. Evicting is refused once a chunk is in host memory; a policy whose budget is below G never leaves the old path.
- Trace: `kv_bytes` is the GPU part (incl. staging), `extra.host_kv_bytes` / `host_rss_bytes` the host part.
- `G = 28`: from chunk 30 on the all-GPU `full` is slowed by the allocator near capacity (8.0 s at chunk 30, 12.2 s at 37, where the linear trend says 7.9 and 9.5), so a few more streamed chunks cost less than they save.

**Estimate before committing to it.** Median `full` chunk time over stage 20's sessions, chunks 10-32: 1.47 + 0.217 c seconds, so 14.5 s at chunk 60. Streaming: 5 forwards x 3.45 GiB per host chunk at ~45 GiB/s
(Matrix-Game's `kv_swap`) = 0.38 s per host chunk, 12 s at chunk 60. **About 27 s at chunk 60 and 11-12 min per 61-chunk session** (191 s for the 38-chunk one), 7-8 B200-h for 40 sessions. Prefetching the next
layer would hide most of the copies, but doesn't change what can be run, so the simplest exact version. B200 nodes have 2 TB and 8 GPUs (250 GB a GPU): 114 GiB of host K/V fits with `--mem=256G`.

**Gate, in this order** (each step only if the one before passes):
1. `tests/test_lingbot_stream.py`: the streamed context is byte-identical to the all-GPU one, chunk by chunk over 61 chunks and G = 1, 4, 28, 60, 100; the attention kernel is right at 38, 46, 47 and 61 chunks of
   LingBot's real shape (from 46.4 chunks one layer's K exceeds 2^31 bytes, which the comparison with the 38-chunk `full` can't cover).
2. `rq3_lingbot_stream_gate`: rq2_loop_72, seed 19, G = 4 (34 of 38 chunks streamed) = stage 20's `full` keyframes byte for byte, chunks 0-37.
3. `rq3_lingbot_full61`: the same session to 61 chunks, G = 28: no OOM, time, memory; chunks 0-37 byte-identical again.
4. `rq3_lingbot_full61_g12`: the same with G = 12: all 61 keyframes byte-identical to step 3's. There is no reference for 38-60, but the output mustn't depend on where the K/V lives.

**Ran.** Job 23689903 (2026-11-30 14:46-15:29, 43 min, B200 udc-ba11-7, commit 5f5a4b8, clean tree, `--mem=256G`). An earlier job, 23688979, stopped at step 1 before the model loaded: `test_lingbot_stream.py` compared the
stride of the size-1 batch dimension, which is the buffer's capacity and differs whenever a buffer has room to spare (the all-GPU cache's does after an eviction); the contents were equal. The test now compares the flattened
tensors, which is what the kernel gets. No cache code changed between the two jobs.

**Gate: all pass** (`figures/rq3_lingbot61/checks.csv`).

| step | result |
|---|---|
| 1. unit tests, kernel at 38-61 chunks | 10 passed (incl. the older eviction tests) |
| 2. G = 4, 38 chunks, against stage 20's `full` | **38 of 38 keyframe files byte-identical** |
| 3. G = 28, 61 chunks | complete, no OOM; chunks 0-37 against stage 20's `full`: 38 of 38 byte-identical |
| 4. G = 12, 61 chunks, against step 3 | **61 of 61 byte-identical** |

So `full` is exact through chunk 37 by comparison, and from 38 on by construction plus steps 1 and 4: there is no all-GPU run to compare with there. Step 4 can't see an error both splits share, e.g. one in the
kernel at long key lengths; step 1's kernel test covers that one (needles on both sides of the 2^31-byte point, a random context against the explicit softmax, 0.02 tolerance).
A keyframe is a chunk's last frame as PNG, so latents weren't compared; a difference in them would have to leave 61 frames unchanged.

**Time and memory** (`session.csv`; rq2_loop_72, seed 19).

| | G = 28 | G = 12 | stage 20, all on the GPU |
|---|---|---|---|
| chunks | 61 | 61 | 38 (OOM at 38) |
| sum of chunk times, s | **704** (0-37: 237; 38-60: 467) | 948 | 218 |
| s/chunk at 27 / 37 / 60 | 7.1 / 13.7 / **26.4** | 13.8 / 19.3 / 31.8 | 7.2 / 11.5 / - |
| GPU peak / reserved, GiB | **146.0** / 161.3 | 90.8 / 96.2 | 175.0 / 177.4 |
| host K/V / process RSS, GiB | **113.9** / 126.9 | 169.1 / 182.2 | - |

- The estimate held: 26.4 s at chunk 60 (27), 11.7 min a session (11-12). A host chunk costs 0.335 s a chunk (5 forwards; 51 GiB/s), against 0.38 assumed. The rest is attention, on the trend of the all-GPU run. Page-locking
  costs 1.0 s per slot, 33 s, once per process, inside the first session's chunk times.
- `--mem=256G` is enough for G = 28 (RSS 127 GiB; SLURM's MaxRSS of 251 GiB is probably page cache from the checkpoint, not measured: the 128G jobs also sat at their limit). `full` at G = 28 fits beside 8-GPU sharing: 2 TB a node, 250 GB a GPU.
- Not used for FPS or latency claims: this is a reference.

### Plan for the 61-chunk sweep (not run)

**Question.** Does the spread rule's gain over `sink_window` 17 (-0.078 at 18-37) persist at 38-60, where the kept sets really differ in coverage, and does coverage decide between the splits there?

**What differs at 38-60** (`kept.csv`; the 40 own seeds, simulated; means over chunks, scene range):

| arm | `dist_to_kept_mean` 18-37 | 38-60 | farthest past chunk, 38-60 | contiguous recent chunks | kept chunks shared with 1+2+14 |
|---|---|---|---|---|---|
| 1+2+14 | 0.353 | 0.765 (0.746-0.786) | 2.0 | 2.3 | 17 |
| 1+4+12 | 0.357 | 0.817 (0.799-0.836) | 2.2 | 4.2 | 7.3 |
| 1+8+8 | 0.377 | 1.001 (0.980-1.019) | 2.9 | 8.2 | 7.4 |
| 1+12+4 | 0.468 | 1.519 (1.470-1.583) | 4.7 | 12.1 | 7.1 |
| `sink_window` 1+16 | 1.309 | 5.578 | 16.3 | 16 | 7.2 |

39-40 of the 40 sessions have their own kept set at chunk 60 in every split. Coverage now separates the splits, but **1+4+12 is within 7% of 1+2+14**, so running it tests almost nothing; 1+12+4 is at twice its distance.

**What size to expect** (`scatter.csv`). Matrix-Game, same window, 20 out-and-back scenes: against 1+2+14, 1+4+12 is +0.012, 1+8+8 +0.091, 1+12+4 +0.213, `sink_window` +0.304, i.e. 4 / 30 / 70 / 100% of the rule's gain (18-37: 7 / 24 / 54 / 100%).
LingBot's gain was 0.094 over 28-37. Scaling by those shares at a late gain of 0.07-0.09 gives **1+4+12 +0.003, 1+8+8 +0.02-0.03, 1+12+4 +0.05-0.06**.
- LingBot has less room than Matrix-Game. At chunk 37 the arms are at 0.44 (1+2+14) and 0.53 (`sink_window`), still rising, and two seeds of `full` are 0.59 apart (18-37). But the distance isn't capped there: against
  1+32, `sink_window` 3 reads 0.667 over 38-60, where `sink_window` 17 reads 0.577 and 1+2+14 0.535 (seed 0; that reference evicts). The gain may shrink rather than grow as it does on Matrix-Game.

**Power at 40 sessions** (`mde.csv`, `power.csv`; smallest effect detected with 80%, one row / Holm's first step over 3 rows; P(shown) at Holm's last and first step):

| session SD from | SD | CI half-width | smallest effect | +0.02 | +0.03 | +0.05 | +0.06 |
|---|---|---|---|---|---|---|---|
| stage 21, split pairs, 18-37 | 0.065 | 0.021 | 0.030 / 0.034 | 0.48 / 0.31 | 0.81 / 0.67 | 1.00 / 0.99 | 1.00 / 1.00 |
| **LingBot split pairs, 28-37 (nearest window)** | 0.087 | 0.028 | 0.040 / 0.046 | 0.30 / 0.16 | 0.57 / 0.39 | 0.94 / 0.87 | 0.99 / 0.96 |
| 1+2+14 - `sink_window`, 28-37 | 0.107 | 0.034 | 0.049 / 0.057 | 0.21 / 0.11 | 0.41 / 0.25 | 0.82 / 0.68 | 0.93 / 0.85 |
| 0.065 x Matrix-Game's growth to 38-60 (1.9x) | 0.120 | 0.038 | 0.055 / 0.064 | 0.18 / 0.09 | 0.34 / 0.20 | 0.73 / 0.56 | 0.87 / 0.74 |

The stage 21 SD (0.065) is **optimistic for 38-60**: it is 0.087 already over 28-37. So the gain over `sink_window` (0.07-0.09 at SD 0.107: 0.94-1.00) and 1+12+4 (0.05-0.06 at 0.087: 0.87-0.99) can be decided; **1+8+8 (0.02-0.03) is about a coin flip at best (0.16-0.57)** and 1+4+12 not at all.
`equivalent` (±0.03) is out of reach: it needs |mean| ≤ 0.002 at SD 0.087.

**Cost** (`cost.csv`; measured: `full` 704 s of chunks, an arm at 17 282 s, +40 s a run outside the chunks, 8 loads and tests). Rerunning is from chunk 0: the sessions' K/V isn't saved.

| | runs | B200-h |
|---|---|---|
| `full`, 40 sessions | 40 | 8.3 |
| each arm (`sink_window` 17, 1+2+14, 1+4+12, 1+8+8, 1+12+4), 40 sessions | 40 | 3.6 |
| P1: `full` + `sink_window`, 1+2+14, 1+4+12, 1+8+8 (as first asked) | 200 | 22.9 |
| **P2 (proposed): `full` + `sink_window`, 1+2+14, 1+8+8, 1+12+4** | 200 | **22.9** |
| P3: all five arms | 240 | 26.5 |
| P4: `full` + `sink_window`, 1+2+14 | 120 | 15.8 |

8 shards of about 3 h each with `--mem=256G`, plus ~10 min of scoring. P2 costs what P1 does and swaps the arm that can't be told apart for the one that can. P4 answers only the first question; the splits could be added later
(the references stay). Seed-0 arms at 61 chunks already exist for `sink_window` 3-33 and 1+2+14 (20 loops), but without a seed-0 61-chunk `full` (4.1 B200-h more); a shared seed would also bring back the stage 19-20 seed problem. Not proposed.

**Runs (P2).** One new experiment (`rq3_lingbot61`), stage 20's 40 scenes and own seeds, `max_chunks: 61` (the loops are 61 chunks, the out-and-back scenes 241: noise and path are those of the whole session), model `host_kv: {gpu_chunks: 28}` for all runs; the arms hold 18 chunks and
never leave the all-GPU path. Stage 20/21 runs and CSVs stay as they are.

**Outcome.** LPIPS of the chunk's last frame to the same-seed `full`, mean over chunks **38-60** per session (23 chunks), t 95% CI over the 40 sessions.

**Proposed decision rule** (to be fixed before submitting). Three decision rows, Holm over the three: **D1 = 1+2+14 - `sink_window` 17**, **D2 = 1+12+4 - 1+2+14**, **D3 = 1+8+8 - 1+2+14**. Reading per row as in stage 21
(Holm p < 0.05: `shown`, its sign; else CI inside ±0.03: `equivalent`; else |mean| ≥ 0.02 and ≥ 80% on its side: `same direction, not shown`; else `no difference shown`).
- **Verdict on the rule:** D1 shown < 0: **the gain persists past chunk 37**; shown > 0: **recency wins late**; equivalent: **no gain late**; otherwise **not told apart**.
- **Verdict on coverage** (only from D2, D3): any shown < 0: **more recent context helps**, named; else D2 shown > 0 and D3 shown > 0: **coverage matters, already at 8**; D2 only: **coverage matters between 8 and 12**;
  D3 only: **inconsistent** (the smaller contrast shown alone), no coverage claim; both equivalent: **the window doesn't matter (2-12)**; otherwise **not told apart**.
- A row shown in opposite directions on loops and out-and-back adds "path-dependent". A `shown` below 0.02 is written as such, not as a practical gain. `no room` is added to any non-shown D2 / D3 if 1+2+14 is at ≥ 0.9 of the cross-seed
  distance (below), because then nothing could have been seen.
- **Gates** (any failure: no verdict): all 200 runs complete, no OOM; chunks 0-37 of `full`, `sink_window`, 1+2+14 and 1+8+8 **byte-identical to stage 20/21's keyframes** (160 sessions, so the streamed reference is re-checked in all 40); rq2_loop_72's `full` = `rq3_lingbot_full61`'s 61 keyframes;
  LPIPS to `full` 0 at chunks ≤ 17 in every arm; traced kept sets = simulated; `test_lingbot_stream.py` and `test_lingbot_evict.py` (extended to 1+12+4) pass at the start of each shard.
- **Reported, not part of the rule:** 38-48 / 49-60; loops and out-and-back; the growth of D1 from 18-37 to 38-60 in the same sessions (stage 20: -0.078); 1+12+4 and 1+8+8 - `sink_window`; 1+12+4 - 1+8+8; D2 / D1 and D3 / D1
  as shares; cross-seed distance at 38-60 (the 20 loops' seed-0 61-chunk 1+2+14 and 1+32 runs against the own-seed `full`, existing runs; a floor for it, since those truncate); cost.

**Prediction (mine, before the runs).** D1 -0.07 (-0.11 to -0.03), shown < 0 85%: the gain persists but doesn't grow as on Matrix-Game. D2 +0.04 (0 to +0.08), shown > 0 55%. D3 +0.015 (-0.02 to +0.05), shown 15%. Coverage verdict: "between 8 and 12" 40%, "not told apart" 45%,
"already at 8" 10%. Session SDs 0.07-0.10. `sink_window` level 0.57, 1+2+14 0.50.

Caveats that stay: one budget; fidelity to the same-seed session, not quality; chunks 38-60 are 2.2-3.5 times the 17-chunk cache (Matrix-Game's return leg at 141-240 is far longer); commanded cameras.

## Phase B stage 23: LingBot at 17 past chunk 37, 1+2+14 / 1+8+8 / 1+12+4 vs `sink_window` 17 (B200, 2026-11-30)

The sweep planned in [stage 22](#plan-for-the-61-chunk-sweep-not-run), plan P2 and its decision rule, agreed before submitting. Question, expected sizes, power, cost, gates and predictions are there; this section fixes what runs and
the few things that were left open.

**Runs** (200, clean; `configs/experiments/rq3_lingbot61.yaml`, `runs/rq3_lingbot61`): `full` (K/V streamed from chunk 28 on), `sink_window` 1+16, 1+2+14, 1+8+8, 1+12+4, each on stage 20's 40 scenes with their own seeds, first 61 chunks. 8 shards,
5 `full` runs each, `--mem=256G`, ~3 h; estimate 22.9 B200-h + scoring. Each shard first runs `tests/test_lingbot_stream.py` and `tests/test_lingbot_evict.py` (now with 1+12+4's kept sets). Stage 20-22 runs, CSVs and figure sets stay as they are.

**Outcome and rule: as in stage 22's plan** (LPIPS to the same-seed 61-chunk `full`, mean over chunks 38-60, 40 sessions; D1 = 1+2+14 - `sink_window` 17, D2 = 1+12+4 - 1+2+14, D3 = 1+8+8 - 1+2+14; Holm over three; two verdicts). Implemented in
`analysis/rq3_lingbot61_sweep.py`, tested in `tests/test_rq3_lingbot61_sweep.py`, both committed before submitting.
- **`no room`, made definite:** the cross-seed distance is the own-seed `full` of the 20 loops against the seed-0 1+2+14 (`rq3_lingbot17`) and the seed-0 1+32 (`rq2_sweep`) sessions of the same loops, chunks 38-60; the smaller of the two is used. If the
  loops' 1+2+14 level is ≥ 0.9 of it and D2 or D3 isn't shown, the coverage verdict gets `(no room)`. They truncate, so it is a stand-in; scored inside `rq3_lingbot61`, no older run's `eval.json` changes.
- **Gates** (`checks.csv`): stage 22's list, plus: `full` attends to every past chunk at every chunk; the arms never have K/V in host memory.

**First submission: invalid, no outcome read** (jobs 23692535-42, 17.0 B200-h, 2026-11-30 15:57-19:16; scoring 23692543). All 8 shards exited 0, but **108 of the 200 runs ended in OOM** (30 of the 40 `full`): the runner records an OOM as a
result, so neither the jobs nor the `afterok` dependency failed.
- **Cause 1, a leak in stage 22's code (mine).** `_StreamedLayerKV` held its cache and the cache its layers; that cycle kept a finished session's K/V on the GPU until Python's cyclic GC ran. The second session of every
  process started at 105 GiB (42 + the first one's K/V) instead of 42. Stage 22's jobs ran one session per process, so its gate couldn't see it, and its results stand. Fixed (weak reference);
  `tests/test_lingbot_stream.py` now checks that dropping a cache frees its memory with the GC off.
- **Cause 2, found through the byte-identity gate: a LingBot process that came near OOM no longer reproduces.** In every process the sessions before the first OOM match stages 20-21 byte for byte; from the chunk before that OOM (at most 1 grey level on 0.9% of the pixels, peak 176 of 178 GiB) on,
  every later session differs from **chunk 0** (2432 of 2774 comparable keyframes of the runs that completed), also after memory was freed. Probably the VAE's convolutions: PyTorch falls back to another cuDNN algorithm when
  the workspace of its first choice can't be allocated and remembers the choice for the process; a different VAE encoding of the conditioning then changes the session. Not proven. Matrix-Game's decoder noise has the same
  size. So the 92 runs that completed can't be kept either, and an arm and its `full` would have differed for reasons that aren't the cache.
- The runs are kept in `runs/rq3_lingbot61_leak` (not analysed, not scored against anything that is used). `scripts/run.py --fail-on-oom` stops a shard at its first OOM with exit code 1; the sweep uses it.
- Rule, arms, sessions and analysis are unchanged. Verification of the fix before rerunning: the 10 runs of rq2_loop_5 and rq2_loop_72 in **one process** (`full` and four arms, twice), byte-identical to stages 20-22, with the same memory
  at chunk 0 in every session.

**The fix, verified** (job 23700817, 1.2 B200-h): the 10 runs of rq2_loop_5 and rq2_loop_72 in one process. All 9 comparisons byte-identical (8 x 38 of 38 keyframes against stages 20-21, `full` of rq2_loop_72 61 of 61 against stage 22); every session starts
at 42.4 GiB; no OOM. 1+12+4 has no older counterpart. These 10 runs are part of the sweep.

**Ran (second submission).** Jobs 23702612-17, 23702619-20 (8 shards, 2.8-3.1 h each, 2026-11-30 20:58 to 2026-12-01 03:34, `--fail-on-oom`), submitted with `afterok` on the verification; scoring 23702621 (13 min). All 200 runs: 61 chunks, same clean commit (3a0826c), 42.4-42.9 GiB at chunk 0,
no OOM; the GPU tests passed in all 8 shards. **24.9 B200-h** with verification and scoring (estimate 22.9; the runs' time outside the chunks is ~80 s each, not 40), plus **17.2 lost** in the first submission: 42.1 in total.

**Gates: all 19 pass** (`checks.csv`), read before any outcome.
- 200 of 200 runs complete; chunks 0-37 of `full`, `sink_window`, 1+2+14 and 1+8+8 byte-identical to stages 20-21 (6080 of 6080 keyframes, 160 sessions); rq2_loop_72's `full` = stage 22's (61 of 61).
- LPIPS to `full` 0 at chunks ≤ 17 in every arm; traced kept sets = simulated; `full` attends to every past chunk; the arms never have K/V in host memory.

**Results** (`figures/rq3_lingbot61_sweep/`; LPIPS to the same-seed 61-chunk `full`, chunks 38-60, t 95% CI, 40 own-seed sessions).

| arm | 1+2+14 | 1+8+8 | 1+12+4 | `sink_window` 1+16 |
|---|---|---|---|---|
| 40 sessions, 38-60 | 0.521 | 0.541 | 0.563 | 0.578 |
| loops / out-and-back | 0.525 / 0.516 | 0.546 / 0.536 | 0.575 / 0.550 | 0.586 / 0.570 |
| 18-37, same sessions | 0.295 | 0.308 | 0.329 | 0.374 |

| row | contrast, 38-60 | first closer | SD | p (Holm) | reading |
|---|---|---|---|---|---|
| **D1: 1+2+14 - `sink_window` 17** (decides) | **-0.057 [-0.077, -0.037]** | 32/40 | 0.062 | < 0.0001 | shown < 0 |
| **D2: 1+12+4 - 1+2+14** (decides) | **+0.042 [+0.020, +0.063]** | 9/40 | 0.067 | 0.0003 (0.0006) | shown > 0 |
| **D3: 1+8+8 - 1+2+14** (decides) | **+0.021 [+0.005, +0.036]** | 10/40 | 0.048 | 0.009 (0.009) | shown > 0 |
| 1+12+4 - 1+8+8 | +0.021 [+0.006, +0.036] | 13/40 | 0.046 | 0.006 unadjusted | shown > 0, reported only |
| 1+8+8 - `sink_window` 17 | -0.037 [-0.052, -0.021] | 32/40 | 0.049 | < 0.0001 unadjusted | shown < 0, reported only |
| 1+12+4 - `sink_window` 17 | -0.016 [-0.027, -0.004] | 26/40 | 0.037 | 0.012 unadjusted | shown < 0, below 0.02, reported only |

| | loops | out-and-back | 38-48 | 49-60 | 18-37 |
|---|---|---|---|---|---|
| D1 | -0.061 [-0.092, -0.030] | -0.054 [-0.081, -0.026] | -0.070 [-0.096, -0.044] | -0.046 [-0.062, -0.029] | -0.078 [-0.103, -0.053] |
| D2 | +0.050 [+0.015, +0.086] | +0.033 [+0.006, +0.060] | +0.046 [+0.021, +0.072] | +0.038 [+0.018, +0.058] | +0.033 [+0.008, +0.058] |
| D3 | +0.021 [+0.001, +0.042] | +0.020 [-0.005, +0.044] | +0.018 [-0.003, +0.039] | +0.023 [+0.007, +0.039] | +0.013 [-0.008, +0.033] |

**Decision** (`verdict.csv`): **the gain persists past chunk 37**; **coverage matters, already at 8**. No qualifier: loops and out-and-back agree in sign on all three rows; the loops' 1+2+14 is at 0.83-0.84 of the cross-seed distance (0.627-0.629, limit 0.9).
- **D1 and D2 are solid, D3 is at the edge.** D3's mean (+0.0206, median +0.0196) sits on the 0.02 practical threshold, and out-and-back alone or 38-48 alone doesn't show it. Not planned: without each row's 3 most extreme sessions D1 is -0.047 [-0.064, -0.030],
  D2 +0.029 [+0.012, +0.046], D3 +0.014 [0.000, +0.028], whose CI just reaches 0 (trimming one side is biased towards 0 by construction). So what stands firmly is the ordering and the 12-chunk window's cost; the 8-chunk window's is small.
- **Against stage 21**, which couldn't tell the splits apart over 18-37: 1+8+8 goes from +0.013 (not shown) to +0.021 (shown). The change between the windows is itself not tested; D3 is not shown to have grown. So the split that stage 21 couldn't resolve, where
  coverage is equal by construction, is resolved (narrowly) where history is long.
- **The share of the rule's gain given up** is 36% at window 8 and 73% at 12. Matrix-Game over 38-60 gave 30% and 70%. The scaled LingBot sizes planned from it were +0.02-0.03 and +0.05-0.06; observed +0.021 and +0.042, because the gain itself is smaller here (0.057, planned 0.07-0.09).
- **The gain doesn't grow as it does on Matrix-Game.** D1 is -0.078 over 18-37 and -0.057 over 38-60; difference +0.021 [-0.007, +0.048], not shown. It peaks at chunks 26-33 (0.10) and is 0.046 over 49-60.
  All arms keep drifting from `full` (chunk 60: 0.57-0.61, cross-seed distance 0.63), so there is less room to differ: on the loops `sink_window` is already at 0.93 of it. The shrinking is what a ceiling would look like; it isn't evidence that the rule stops working.
- **The late contrast isn't just carried over** (not planned): per session the 38-60 contrast correlates at 0.28-0.30 with the same contrast at 28-37, and at equal LPIPS there its expected value is still -0.041 (D1, se 0.013), +0.035 (D2, 0.011), +0.019 (D3, 0.007). Noise in the
  early contrast biases the slope towards 0 and the intercept away from it, so this is a weak check. The arms differ from chunk 18 on, so a late level always includes the early history; this design can't isolate the late kept sets.
- **Cost** (`cost.csv`): identical in all four arms: KV 62.1 GiB, peak 106.5 GiB, 5.12-5.14 s median chunk over 38-60. `full`: 677 s of chunks, 146.5 GiB peak, 113.9 GiB host.

**Prediction check (mine, before the runs).**
- D1 -0.07 (-0.11 to -0.03), shown < 0 at 85%: **right**, -0.057.
- D2 +0.04 (0 to +0.08), shown > 0 at 55%: **right**, +0.042.
- D3 +0.015 (-0.02 to +0.05), shown at 15%: **in range, wrong on the reading**: +0.021, shown.
- Coverage verdict: I gave "already at 8" **10%**, so a miss; "between 8 and 12" had 40%, "not told apart" 45%. The size was right and the SD too pessimistic.
- Session SDs 0.07-0.10: **wrong, smaller**: 0.062, 0.067, 0.048. The stage 22 table's optimistic row (0.065) was the closest, and 0.048 for D3 is what made it detectable.
- Levels: `sink_window` 0.57 (observed 0.578) **right**; 1+2+14 0.50 (0.521) close.

**What it means / next.**
- **RQ3 at 17, LingBot:** the smallest-gap spread rule beats recency past chunk 37 too, and 1+2+14 is the closest to `full` of the splits tested here over 38-60, on both paths, the same order as on Matrix-Game in this window.
  1+4+12 wasn't run here (7% apart from 1+2+14 in coverage), so 2 against 4 is still open on LingBot.
- Caveats: one budget; the two models' windows aren't separated from how the k slots are spread (a larger window *is* less coverage at fixed budget); fidelity to the same-seed `full`, not quality; 61 chunks is 3.5 times the cache; commanded cameras; own seed per scene, one seed each.
- Next candidates: (a) LingBot at 9 or 33 (does the rule hold at another budget; needs no new `full`: the references exist. At 33 the arms run without `host_kv`, whose G = 28 is below the budget; an arm at 17 is ~3.6 B200-h plus overhead, other budgets not measured); (b) quality metrics for the recommended rule on both models; (c) a test of the cuDNN hypothesis behind the near-OOM pitfall.

## Phase B stage 24: LingBot at 9, 1+2+6 / 1+4+4 / 1+6+2 vs `sink_window` 1+8 (B200, 2026-12-01)

Everything from here to **Ran** was written and committed before the sweep was submitted (3d2dde3, 209070e); only the title has changed since.

**Question.** Does the spread rule beat `sink_window` at a smaller budget than 17 (9 past chunks, 1+8), and does the recent window matter there? Same 40 scenes and own seeds as stage 23, 61 chunks, scored against the
existing `full` runs of `runs/rq3_lingbot61` (no new `full`). 1+2+6 and 1+4+4 are Matrix-Game's splits at 9 (stages 7-16). **1+6+2 is added**: it doubles 1+2+6's distance to the kept set, and 1+4+4 alone is a 1.3x difference, the one that was at the edge at 17.

**What exists.** `sink_window` 1+8 seed 0 ran 61 chunks on 20 loops (rq2_sweep, 2026-10-25: 205-207 s of chunks per run, peak 78 GiB); no `coverage` arm at 9 and no own-seed run of any 9 arm.

**Design notes (room to differ).** With 9 past chunks the first eviction is before chunk 10, so LingBot at 9 is out of its full-history range from chunk 10 on.
- Seed 0 loops, LPIPS to `full` (20 scenes): `sink_window` 9 rises from 0.07 at chunk 10 to 0.56 at chunk 20 and 0.63 at 37-38, and sits at 0.97-1.06 of the cross-seed distance of two `full` sessions
  from chunk 20 to 37 (own-seed against seed-0 `full`, 0.57-0.59; the stand-ins are 0.63 at 38-60). At 17 the `sink_window` level was 0.93 of it at 38-60 and 1+2+14 0.83. So at 9 `sink_window` is **probably at its ceiling over 38-60** (extrapolated: no
  `sink_window` 9 session past chunk 38 has been scored against an exact `full`). A spread arm can still show a gain by staying below the ceiling, but most of the room is in the chunks right after the first evictions, which is why an earlier window decides as well.
- Two decision windows: **E = 10-29** (the 20 chunks from the first eviction; the same distance from it as 18-37 at 17) and **L = 38-60** (stage 23's window, same chunk numbers; compared there). Other windows are reported (10-37, 30-37, 20-32 (2.2-3.5x the cache, the scale of 38-60 at 17), 49-60).

**Arms and kept sets** (simulated, `figures/rq3_lingbot9/kept.csv`; own seeds, 40 sessions; `dist_to_kept_mean` = mean over past chunks of the distance to the nearest kept one):

| arm | window + k | coverage 10-29 | coverage 38-60 (ratio to 1+2+6) | farthest past chunk 38-60 | contiguous recent | kept chunks shared with 1+2+6 (38-60) | distinct kept sets at chunk 60 |
|---|---|---|---|---|---|---|---|
| **1+2+6** | 2 + 6 | 0.560 | 1.721 | 4.3 | 2.1 | 9.0 | 38 of 40 |
| **1+4+4** | 4 + 4 | 0.644 | 2.253 (1.31x) | 5.8 | 4.1 | 3.8 | 39 |
| **1+6+2** | 6 + 2 | 0.850 | 3.433 (1.99x) | 8.6 | 6.0 | 3.7 | 22 |
| **sink_window 1+8** | 8 | 1.774 | 8.580 (4.99x) | 20.3 | 8 | 3.6 | 1 |

The coverage ratios of 1+4+4 and 1+6+2 to 1+2+6 (1.31, 1.99) are the ones of stage 23's 1+8+8 and 1+12+4 to 1+2+14 (1.31, 1.99) and `sink_window` is further (4.99x here, 7.3x at 17). Only 3.6-3.8 of the 9 kept chunks are
shared with 1+2+6 in window L, so the arms are far from near-copies.

**Runs** (162, clean; `configs/experiments/rq3_lingbot9.yaml`, `runs/rq3_lingbot9`): `sink_window` 1+8, 1+2+6, 1+4+4, 1+6+2, each on stage 23's 40 scenes with their own seeds (160); plus a regression:
`sink_window` 1+8 at seed 0, rq2_loop_5 and rq2_loop_72, 61 chunks (2), which must equal the rq2_sweep runs byte for byte. No `host_kv`: the arms hold 10 chunks on the GPU (plain `lingbot` model config). 8 shards
(`run.py --shard`, `--fail-on-oom`); each first runs `tests/test_lingbot_evict.py` (now also the 9-budget kept sets). `full` is not run again. Stage 20-23 runs, CSVs and figure sets stay as they are (scoring writes only
`runs/rq3_lingbot9`'s `eval.json`).

**Cost.** Measured in a timing job before the sweep (below): an arm at 9 takes **206-214 s of chunks** per 61-chunk session (`sink_window` 207.6 s, 1+2+6 214.1 s; the seed-0 `sink_window` 9 runs of rq2_sweep took 205-207 s), 3.5 s
per chunk over 38-60, KV 34.5 GiB, peak 78.3 GiB. Stage 23's 282 s at 17 doesn't carry over. With 80 s per run outside the chunks (stage 23's: 70-80 s; the timing job's runs took 22-42 s between their start and DONE, plus
a model load and tests of ~2.5 min a job): 162 x 292 s = 13.1 B200-h, plus 8 loads and tests (0.3 h) and scoring (~0.2): **13.6 B200-h** (11.3 at the measured overhead). 8 shards of 20-21 runs, ~1.7 h each.

**Timing job** (23741767, 2026-12-01 18:32-18:47, 0.25 B200-h, commit 3d2dde3, clean tree): rq2_loop_5's `sink_window` 9 (own seed 1 and the seed-0 regression) and 1+2+6 (seed 1), in one process, `--fail-on-oom`. These 3 runs are part of
the sweep (not scored or looked at before it). All pass: `test_lingbot_evict.py` 2 passed (with the 9-budget kept sets); the seed-0 `sink_window` 9 session **61 of 61 keyframes byte-identical to rq2_sweep's**; chunks 0-9 of both
own-seed arms **10 of 10 byte-identical to `rq3_lingbot61`'s `full`**. No OOM.

**Power** (`figures/rq3_lingbot9/power.csv`, `mde.csv`, `sd.csv`). Session SDs from stage 23's contrasts (38-60 and 18-37, own-seed 40 sessions) and one budget-9 contrast that exists (`sink_window` 9 - 17, seed 0, 25 scenes, SD 0.050 over 10-29 and 0.064 over 18-37):

| session SD from | SD | CI half-width | smallest effect detected at 80%: one row / first of 2 (D1) / first of 4 (D2, D3) |
|---|---|---|---|
| stage 23 D1 38-60 / 18-37 | 0.062 / 0.077 | 0.020 / 0.025 | 0.028 / 0.031 / 0.034, 0.035 / 0.039 / 0.042 |
| stage 23 D2 38-60 / 18-37 | 0.067 / 0.078 | 0.021 / 0.025 | 0.030 / 0.034 / 0.037, 0.035 / 0.039 / 0.043 |
| stage 23 D3 38-60 / 18-37 | 0.048 / 0.064 | 0.015 / 0.020 | 0.022 / 0.024 / 0.026, 0.029 / 0.032 / 0.035 |
| `sink_window` 9 - 17, 10-29 | 0.050 | 0.016 | 0.023 / 0.025 / 0.027 |

What it means: a D1 of -0.06 (E) is found with >0.98; -0.03 (L, a guess) with 0.56-0.77 at Holm-2's first step and 0.67-0.85 at one row alone; D2 / D3 of +0.02 with 0.18-0.51 (Holm-4), of +0.04 with 0.73-0.99. A "no difference shown" for a split at
9 bounds it only to about ±0.03. More sessions can't be bought cheaply for `full` (exact references exist only for the 40 here).

**Decision rule (fixed before submitting).** Two windows, E = 10-29 and L = 38-60 (per session the mean LPIPS of the chunk's last frame to the same-seed `full`). Reading per row as stage 21 (Holm-adjusted p < 0.05: `shown`, its sign; else CI inside ±0.03:
`equivalent`; else |mean| ≥ 0.02 and ≥ 80% of the sessions on its side: `same direction, not shown`; else `no difference shown`); `p` adjusted inside a family:
- **rule family** (Holm over 2): D1 = 1+2+6 - `sink_window` 9, in E and in L. Verdict (`rule_verdict`): shown < 0 in both -> "beats sink_window at 9, early and late"; in E only -> "early, not shown late"; in L only -> "late, not early";
  shown > 0 anywhere -> "recency wins" (there); both equivalent -> "no gain at 9"; else "not told apart".
- **split family** (Holm over 4): D2 = 1+6+2 - 1+2+6 and D3 = 1+4+4 - 1+2+6, each in E and L. Verdict per window (`split_verdict`): any shown < 0 -> "a longer recent window helps"; both shown > 0 -> "the recent window matters, already at 4"; D2 only ->
  "between 4 and 6"; D3 only -> "inconsistent"; both equivalent -> "the window doesn't matter (2-6)"; else "not told apart".
- `(no room)` on a window's non-shown result if the loops' 1+2+6 level there is >= 0.9 of the cross-seed distance of `full` (E: own-seed `full` against seed-0 `full`, exact, `rq3_lingbot17`; L: stage 23's stand-ins, the smaller). `(path-dependent)`: a decision row shown in opposite directions on the loops and on the out-and-back scenes.
- Windows and families are fixed; a result in a reported window (10-37, 30-37, 20-32, 49-60) does not change the verdict. A `shown` below 0.02 is written as such.
- **Gates** (`checks.csv`, any failure: no verdict): all 162 runs complete, 61 chunks, no OOM; **chunks 0-9 of each arm's 40 sessions byte-identical to `rq3_lingbot61`'s `full` keyframes** (1600 files) and LPIPS 0 at chunks ≤ 9, and > 0 at chunk 10 (first eviction) in every arm; traced kept sets = simulated, 160 sessions; `test_lingbot_evict.py` passes in every shard;
  the 2 seed-0 `sink_window` 9 sessions 61 of 61 keyframes byte-identical to rq2_sweep's; no arm uses host memory (no `host_kv`); all 40 sessions have all four arms in E and L; stage 20-23 CSVs and figure sets unchanged (`git status` clean of them).
- Reported, not part of the rule: the E-L difference, 10-37 / 30-37 / 20-32 / 49-60, loops and out-and-back, 1+6+2 - 1+4+4, 1+4+4 / 1+6+2 - `sink_window`, levels, ceilings, cost (per-arm time).

**Prediction (mine, before the runs).** On LingBot, `sink_window` 9 ≈ ceiling after ~20 chunks, so the spread gain is in the early window and shrinks to almost nothing late:
- **D1(E) -0.06** (-0.10 to -0.02), shown 75%; **D1(L) -0.025** (-0.05 to +0.01), shown 45%. Rule verdict: "beats early and late" 35%, "early, not shown late" 40%, "not told apart" 15%, else 10%. I expect no `recency wins`.
- D2(E) +0.02 (0 to +0.05), shown 35%; D2(L) +0.015, shown 20%; D3(E) +0.01 (-0.02 to +0.03), shown 10%; D3(L) +0.005, 5%: the split family mostly "not told apart" (both windows, 75%), with `(no room)` possible in L.
- Levels E: `sink_window` 9 0.46, 1+2+6 0.41; L: 0.63 / 0.60 (cross-seed 0.62-0.63 there, so `(no room)` in L is a likely outcome, ~50%). Session SDs 0.05-0.07 for D1(E), 0.06 for D1(L), 0.05-0.08 for D2 / D3 (E).
- Order: 1+2+6 < 1+4+4 < 1+6+2 < `sink_window` 9 in E by ratio of coverages; in L 1+2+6 < 1+4+4 < 1+6+2 ≲ `sink_window`.

Caveats: 61 chunks are 6.7 x the cache; one budget; fidelity to the same-seed `full`, not quality; own seed per scene; commanded cameras; `full` here is the exact 61-chunk reference.

**Ran.** Jobs 23749306-13 (8 shards, 1.36-1.46 h each, 2026-12-01 19:55-21:34, `--fail-on-oom`, clean commit 209070e), scoring 23749314 (6 min, `afterok`). All 8 shards exited 0, no OOM; `test_lingbot_evict.py` passed in all 8. 160 runs scored against
`rq3_lingbot61`'s `full`; the 2 seed-0 regression runs have no reference there and are checked against rq2_sweep by keyframe instead. **11.8 B200-h** with the timing job and scoring (estimate 13.6; 11.3 at the measured overhead).

**Gates: all 19 pass** (`checks.csv`), read before any outcome.
- 162 of 162 runs complete with 61 chunks; **chunks 0-9 of every arm byte-identical to `rq3_lingbot61`'s `full`** (1600 of 1600 keyframes); LPIPS 0 at chunks ≤ 9 and > 0 at chunk 10 in all 160 sessions.
- Traced kept sets = simulated (4 arms x 40 sessions); no arm chunk with K/V in host memory (9882 chunks checked); the 2 seed-0 `sink_window` 9 sessions 122 of 122 keyframes byte-identical to rq2_sweep's; all 40 sessions have all four arms in E and L.
- Stage 20-23 CSVs and figure sets unchanged (`git status`: only `figures/rq3_lingbot9/` is new).

**Results** (`figures/rq3_lingbot9/`; LPIPS to the same-seed 61-chunk `full`, per session the mean over the window, t 95% CI, 40 own-seed sessions).

| arm | 1+2+6 | 1+4+4 | 1+6+2 | `sink_window` 1+8 |
|---|---|---|---|---|
| E (10-29), 40 sessions | 0.347 | 0.378 | 0.403 | 0.425 |
| E, loops / out-and-back | 0.377 / 0.318 | 0.396 / 0.361 | 0.415 / 0.391 | 0.442 / 0.408 |
| L (38-60), 40 sessions | 0.591 | 0.604 | 0.608 | 0.614 |
| L, loops / out-and-back | 0.599 / 0.584 | 0.620 / 0.588 | 0.617 / 0.599 | 0.625 / 0.603 |

| row | window | contrast | first closer | SD | p (Holm) | reading |
|---|---|---|---|---|---|---|
| **D1: 1+2+6 - `sink_window` 9** (decides) | E | **-0.078 [-0.093, -0.063]** | 38/40 | 0.047 | < 0.0001 (< 0.0001) | shown < 0 |
| **D1** (decides) | L | **-0.023 [-0.034, -0.011]** | 28/40 | 0.035 | 0.0002 (0.0002) | shown < 0 |
| **D2: 1+6+2 - 1+2+6** (decides) | E | **+0.056 [+0.035, +0.077]** | 6/40 | 0.065 | < 0.0001 (< 0.0001) | shown > 0 |
| **D2** (decides) | L | **+0.017 [+0.007, +0.027]** | 11/40 | 0.031 | 0.0012 (0.0025) | shown > 0, below 0.02 |
| **D3: 1+4+4 - 1+2+6** (decides) | E | **+0.031 [+0.018, +0.045]** | 10/40 | 0.042 | < 0.0001 (0.0001) | shown > 0 |
| **D3** (decides) | L | **+0.013 [+0.002, +0.024]** | 15/40 | 0.035 | 0.025 (0.025) | shown > 0, below 0.02 |
| 1+6+2 - 1+4+4 | E / L | +0.025 [+0.011, +0.038] / +0.004 [-0.006, +0.014] | 11 / 19 | 0.042 / 0.031 | unadjusted | shown > 0 / equivalent, reported only |
| 1+4+4 - `sink_window` 9 | E / L | -0.047 [-0.059, -0.035] / -0.010 [-0.020, +0.001] | 36 / 28 | 0.038 / 0.032 | unadjusted | shown < 0 / equivalent, reported only |
| 1+6+2 - `sink_window` 9 | E / L | -0.022 [-0.036, -0.009] / -0.006 [-0.017, +0.006] | 31 / 21 | 0.041 / 0.035 | unadjusted | shown < 0 / equivalent, reported only |

Reported windows and paths (not part of the rule):

| | E loops | E out-and-back | L loops | L out-and-back | 10-37 | 20-32 | 30-37 | 49-60 |
|---|---|---|---|---|---|---|---|---|
| D1 | -0.066 [-0.086, -0.045] | -0.090 [-0.113, -0.068] | -0.026 [-0.042, -0.010] | -0.019 [-0.037, -0.002] | -0.070 [-0.084, -0.057] | -0.075 [-0.094, -0.055] | -0.051 [-0.068, -0.034] | -0.022 [-0.035, -0.008] |
| D2 | +0.038 [+0.020, +0.056] | +0.073 [+0.035, +0.111] | +0.019 [+0.004, +0.033] | +0.016 [+0.001, +0.030] | +0.049 [+0.030, +0.069] | +0.057 [+0.030, +0.084] | +0.033 [+0.011, +0.056] | +0.019 [+0.006, +0.032] |
| D3 | +0.019 [+0.005, +0.033] | +0.043 [+0.020, +0.066] | +0.021 [+0.005, +0.037] | +0.005 [-0.011, +0.021] | +0.031 [+0.017, +0.046] | +0.033 [+0.012, +0.055] | +0.032 [+0.009, +0.055] | +0.011 [-0.002, +0.023] |

**Decision** (`verdict.csv`): **the spread rule beats `sink_window` at 9, early and late**; **the recent window matters, already at 4**, in both windows. No qualifier.
- `(no room)` doesn't apply: it qualifies only a result that isn't shown, and all six decision rows are shown. Its condition did hold in L: the loops' 1+2+6 is at 0.95 of the cross-seed distance there (0.599 against the stand-ins' 0.627-0.629), and
  `sink_window` 9 at 0.99-1.00. In E the loops' 1+2+6 is at 0.66 of it (0.377 against 0.574, exact). `(path-dependent)` doesn't apply: no row is shown in opposite directions on the two paths (D3(L) is shown on the loops, equivalent on out-and-back).
- **E is solid, L is small.** In E all three rows are large (D1 -0.078, 38 of 40 sessions closer with 1+2+6). In L, D2 and D3 are shown but below 0.02, and D1 is 0.023. Not planned: without each row's 3 most extreme sessions, L gives D1
  -0.018 [-0.029, -0.008], D2 +0.012 [+0.004, +0.021], D3 +0.007 [-0.002, +0.016]. So D3(L) is at the edge, as stage 23's D3 was (trimming one side is biased towards 0 by construction).
- **The gain shrinks from E to L** (not planned as a test): D1(L) - D1(E) +0.055 [+0.036, +0.074], shown; D2 -0.039 [-0.058, -0.019] and D3 -0.018 [-0.034, -0.002] shrink too. Per chunk (left panel of `lingbot9.png`), D1 is largest at about -0.09 to -0.10
  over chunks 14-21, then falls back to -0.02 to -0.03 over 38-55 and about -0.01 at 57-60; 1+4+4 and 1+6+2 come within about 0.01 of `sink_window` from about chunk 35. All arms drift from `full` by 0.19-0.24 between E and L, `sink_window` least, so the late contrasts
  are differences near the ceiling. Per session, D1(E) and D1(L) are uncorrelated (r = -0.01; D2 0.37, D3 0.19): the late gain isn't the early one carried over, but this design can't separate them.
- **Against stage 23 (17).** In the window that starts at the first eviction and lasts 20 chunks (E here, 18-37 there), D1 is the same: -0.078 at 9 and -0.078 at 17. Over 38-60 it is -0.023 at 9 and -0.057 at 17: at 9, chunks 38-60 are
  further from the first eviction and nearer the ceiling. The window costs about the same share of the gain at equal coverage ratios (1.31x, 1.99x): 40% and 71% of D1 in E here, 36% and 73% over 38-60 at 17 (57% and 75% in L here, where D1 is small and
  the shares noisy). These comparisons across stages are descriptive, not tested.
- **Cost** (`cost.csv`): identical in all four arms: KV 34.5 GiB, peak 78.9 GiB, 206.1-206.3 s of chunks per session, 3.52 s median chunk over 38-60 (at 17: 62.1 GiB, 106.5 GiB, 5.13 s). Fidelity at 9 costs no time.

**Prediction check (mine, before the runs).**
- D1(E) -0.06 (-0.10 to -0.02), shown at 75%: **right**, -0.078. D1(L) -0.025 (-0.05 to +0.01), shown at 45%: **right**, -0.023, shown.
- Rule verdict: "beats early and late" had **35%**; my most likely was "early, not shown late" (40%). The session SD of D1(L) was 0.035, not the 0.06 I assumed, which made 0.023 detectable.
- D2(E) +0.02 (0 to +0.05): **wrong, larger**, +0.056 (above the range). D3(E) +0.01 (-0.02 to +0.03): **just above the range**, +0.031. D2(L) +0.015 and D3(L) +0.005: +0.017 and +0.013, both shown (I gave 20% and 5%).
- Split verdict: "not told apart" at 75%: **wrong**; "already at 4" in both windows. I scaled the window effect down with the budget; it scaled with the coverage ratio instead, as stage 23's shares suggest.
- Levels: E `sink_window` 0.46 / 1+2+6 0.41: **too high** (0.425 / 0.347); L 0.63 / 0.60: close (0.614 / 0.591). `(no room)` in L, ~50%: its condition held (0.95), but there was nothing unshown for it to qualify.
- Order: **right** in both windows (1+2+6 < 1+4+4 < 1+6+2 < `sink_window` in E and L).

**What it means / next.**
- **RQ3 on LingBot, now at 9 and 17:** the smallest-gap spread rule beats recency at both budgets, and among the splits tested the shortest recent window (2) is the closest to `full` at both, on both paths, as on Matrix-Game. At 9 most of the gain
  is in the 20 chunks after the first eviction (0.078); past chunk 38 every arm is near the cross-seed distance and the gain is 0.023.
- Caveats: one seed per scene; fidelity to the same-seed `full`, not quality; 61 chunks are 6.7 times the cache; commanded cameras; L's cross-seed distance is a truncated stand-in; the windows aren't separated from how the k slots are spread.
- Next candidates: (a) LingBot at 33 (the references exist; `sink_window` 1+32 already ran 61 chunks on the GPU in rq2_sweep; time a spread arm first); (b) quality metrics for the recommended rule on both models; (c) a test of the cuDNN hypothesis behind the near-OOM pitfall.

## Phase B stage 25: LingBot at 33, 1+2+30 / 1+16+16 / 1+28+4 vs `sink_window` 1+32 (B200, 2026-12-02)

Everything from here to **Ran** was written and committed before the sweep was submitted (9ec2f15, a8f0703); only the title has changed since.

**Question.** Does the spread rule beat `sink_window` at 33 (1+32) too, and **does a long recent window cost when coverage is equal?** Stages 23-24 found that a longer window costs a share of the rule's gain that tracks the coverage ratio
(1.31x: 36-40%, 1.99x: 71-73%), but there a longer window *is* worse coverage at a fixed budget, so the two weren't separated (the caveat of both stages). At 33 within 61 chunks they come apart by construction. Same 40 scenes and own seeds
as stages 23-24, 61 chunks, scored against `runs/rq3_lingbot61`'s `full` (no new `full`).

**Why 33 separates them.** The first eviction is before chunk 34, so at most 27 chunks are ever evicted. Any split with k >= 16 spread slots can then keep every other past chunk: 1+8+24 and 1+12+20 have exactly 1+2+30's distance to the kept set at every
chunk, and **1+16+16 is at 1.015x over 38-60 with an 8x longer window** (`kept.csv`). Only beyond window 16 does coverage fall off (1+24+8 1.17x, 1+28+4 1.58x, 1+30+2 2.20x). Matrix-Game's loops (stage 17, the same 61 chunks at 33) gave 1+4+28 ≡ 1+2+30, 1+8+24
+0.007, but **1+16+16 +0.028, 20/20**: 26% of the rule's gain there at equal coverage. On LingBot, stage 21's equal-coverage splits at 17 (18-37) were +0.013 (1+8+8) and -0.009 (1+4+12), not told apart.

**Arms and kept sets** (simulated, `figures/rq3_lingbot33/kept.csv`; own seeds, 40 sessions; coverage = mean over past chunks of the distance to the nearest kept one, ratio to 1+2+30):

| arm | role | coverage 38-60 (ratio) | 34-53 | 48-60 | farthest past chunk 38-60 | contiguous recent | kept chunks shared with 1+2+30 | distinct kept sets at 60 |
|---|---|---|---|---|---|---|---|---|
| **1+2+30** | the rule | 0.314 (1) | 0.228 (1) | 0.386 (1) | 1.0 | 4.7 | 33 | 40 of 40 |
| **1+16+16** | long window, equal coverage | 0.318 (**1.015**) | 0.228 (1.000) | 0.394 (1.021) | 1.2 | 16.9 | 23.6 | 40 |
| **1+28+4** | long window, worse coverage (positive control) | 0.495 (**1.58**) | 0.306 (1.34) | 0.676 (1.75) | 2.6 | 28.2 | 23.3 | 31 |
| **`sink_window` 1+32** | recency | 1.571 (**5.01**) | 0.864 (3.80) | 2.262 (5.86) | 8.3 | 32 | 23.3 | 1 |

`sink_window`'s ratio over 38-60 is the one it had at 9 (4.99x). The splits share only 23-24 of 33 kept chunks with 1+2+30, so they are far from copies even where coverage is equal (which every-other chunks are kept differs).
- **1+28+4, not 1+26+6.** 1+26+6 matches the earlier 1.31x exactly, but the coverage model below puts its cost at ~+0.024, which 40 sessions show only 40-77% of the time (SD 0.065-0.045, Holm over 2). As the positive control that coverage costs at 33,
  it has to be visible, or an `equivalent` 1+16+16 couldn't be read as "coverage, not the window". 1+28+4 (1.58x) is predicted at ~+0.035 and also tests the coverage model between its fitted points.

**What exists.** `sink_window` 1+32, seed 0, 61 chunks on the 20 loops and 241 on the 5 rq2 out-and-back scenes (rq2_sweep, 2026-10-25): **400 s of chunks per 61-chunk session, 8.37 s a chunk from chunk 34 on, KV 117.4 GiB, peak 161.2 GiB allocated,
reserved 173-177 GiB** of the B200's 178.3, several sessions per process; phase A's instrumented 1+32 runs reproduced all 20 loops byte for byte in other processes. No spread arm at 33, no own-seed run at 33. After its first eviction `sink_window` 33 leaves
`full` more slowly than at 9 or 17 (seed 0, 25 scenes, LPIPS at 0-3 chunks after: 0.03 / 0.09 / 0.15 / 0.20 at 33, 0.07 / 0.15 / 0.22 / 0.25 at 17), so over 38-60 it should be well below the cross-seed distance (0.63), unlike at 9.

**Memory.** The arms hold 34 chunks on the GPU: no `host_kv` (its G = 28 is below the budget, and evicting streamed chunks is refused). The allocated peak (161 GiB) is 17 GiB below capacity, far from stage 23's near-OOM (176 of 178); the reserved pool comes
within ~1 GiB, as in rq2_sweep, which reproduced. Two gates guard the near-OOM pitfall: every run's peak >= 8 GiB below the GPU's memory, and every session starting at <= 43.5 GiB allocated (stages 23-24: 42.4-42.9; a leaked session at 33 would add ~117).

**Runs** (162, clean; `configs/experiments/rq3_lingbot33.yaml`, `runs/rq3_lingbot33`): `sink_window` 1+32, 1+2+30, 1+16+16, 1+28+4, each on stage 23's 40 scenes with their own seeds (160); plus a regression: `sink_window` 1+32 at seed 0, rq2_loop_5 and
rq2_loop_72, 61 chunks, which must equal rq2_sweep's byte for byte. Plain `lingbot` model config. 8 shards (`run.py --shard`, `--fail-on-oom`, `--mem=128G`); each first runs `tests/test_lingbot_evict.py` (now also the 33-budget kept sets). `full` is not run
again. Stage 20-24 runs, CSVs and figure sets stay as they are (scoring writes only `runs/rq3_lingbot33`'s `eval.json`).

**Cost.** Measured in the timing job (below): an arm at 33 takes **400.0-400.8 s of chunks** per 61-chunk session (rq2_sweep's seed-0 1+32: 399-402 s), 8.32-8.35 s a chunk over 38-60, and ~432 s from start to DONE in a running process.
The 159 runs left: 159 x 432 s = 19.1 B200-h, plus 8 loads and tests (~3.5 min each, 0.5 h), scoring (~0.2 h) and the timing job (0.41 h): **~20.2 B200-h**. 8 shards of 20-21 runs, ~2.5 h each. Fidelity costs no time: all four arms
hold the same bytes. Cheaper variant (not proposed): drop 1+28+4, 122 runs, ~15 B200-h, but D3 would then have no positive control.

**Timing job** (23788056, 2026-12-02 14:14-14:39, 0.41 B200-h, commit 9ec2f15, clean tree): rq2_loop_5's `sink_window` 33 (own seed 1 and the seed-0 regression) and 1+2+30 (seed 1), in one process, `--fail-on-oom`, after `test_lingbot_evict.py`.
These 3 runs are part of the sweep (not scored or looked at before it). **All pass:** `test_lingbot_evict.py` 2 passed (with the 33-budget kept sets); the seed-0 `sink_window` 33 session **61 of 61 keyframes byte-identical to rq2_sweep's**; chunks 0-33
of both own-seed arms **34 of 34 byte-identical to `rq3_lingbot61`'s `full`**; no OOM; all three sessions start at 42.42 GiB allocated and peak at 161.2 GiB (**17.2 GiB headroom**; reserved 173.3-173.9).

**Power** (`figures/rq3_lingbot33/sd.csv`, `mde.csv`, `power.csv`). Session SDs of the earlier own-seed contrasts: D1 0.035-0.077 (stage 24 L 0.035, E 0.047; stage 23 0.062-0.077), splits 0.042-0.067 (stage 21's equal-coverage pairs 0.064-0.067).

| session SD | CI half-width | smallest effect at 80%: D1 alone / Holm's first of 2 | largest mean still `equivalent` | P(`equivalent`) if the true effect is 0 / 0.01 |
|---|---|---|---|---|
| 0.035 | 0.011 | 0.018 / 0.019 | 0.019 | 0.99 / 0.77 |
| 0.045 | 0.014 | 0.023 / 0.025 | 0.016 | 0.97 / 0.76 |
| 0.055 | 0.018 | 0.028 / 0.030 | 0.012 | 0.83 / 0.60 |
| 0.065 | 0.021 | 0.033 / 0.036 | 0.009 | 0.62 / 0.44 |

So a D1 of -0.05 or more is found at any of these SDs; D2 at +0.035 with 0.78-0.99; and a null D3 reads `equivalent` with 0.62-0.97, depending on the SD. The weak spot: at stage 21's split SD (0.065) a null D3 is `equivalent` only 62% of the time, and a true
+0.01 can't be told from 0. Only exact references bound the sessions (40), so this is the design's limit.

**Coverage model, for the predictions only** (`share.csv`). The share of the rule's gain a split gives up, 1 - exp(-1.2 log2 ratio), fits stages 23-24's four splits (1.31x: 0.37 vs 0.36 / 0.40; 1.99x: 0.70 vs 0.73 / 0.71). It predicts **1+16+16 at 2.5%** and
**1+28+4 at 55%** of D1. Matrix-Game's 26% for 1+16+16 on the loops is the alternative.

**Decision rule (fixed before submitting).** One decision window, **W = 38-60** (per session the mean LPIPS of the chunk's last frame to the same-seed `full`; the chunk numbers of stage 23's and stage 24's L, 4-26 chunks after the first eviction; chunks
34-37, where at most 4 chunks are evicted, are left out). Reading per row as stage 21 (Holm-adjusted p < 0.05: `shown`, its sign; else CI inside ±0.03: `equivalent`; else |mean| ≥ 0.02 and ≥ 80% of the sessions on its side: `same direction, not shown`; else
`no difference shown`).
- **Rule row** (alone): **D1 = 1+2+30 - `sink_window` 1+32.** Verdict (`rule_verdict`): shown < 0 -> "the spread rule beats sink_window at 33"; shown > 0 -> "recency wins at 33"; equivalent -> "no gain at 33"; else "not told apart".
- **Split family** (Holm over 2): **D2 = 1+28+4 - 1+2+30** (longer window, coverage 1.58x), **D3 = 1+16+16 - 1+2+30** (longer window, coverage 1.015x). Verdict (`split_verdict`), first match:
  any shown < 0 -> "a longer recent window helps" (named); D2 shown > 0 and D3 equivalent -> **"coverage, not the window, sets the cost"**; both shown > 0 -> **"a long window costs even at equal coverage"**; D2 shown > 0 otherwise -> "coverage costs; the window
  at equal coverage not bounded"; D3 shown > 0 alone -> "inconsistent, no claim"; both equivalent -> "neither the window (2-28) nor coverage (to 1.58x) matters at 33"; else "not told apart".
- `(no room)` on a non-shown verdict if the loops' 1+2+30 level over W is >= 0.9 of the cross-seed distance (stage 23's stand-ins, either). `(path-dependent)`: a decision row shown in opposite directions on the loops and the out-and-back scenes. A `shown`
  below 0.02 is written as such.
- **Gates** (`checks.csv`, any failure: no verdict): all 162 runs complete, 61 chunks, no OOM; **chunks 0-33 of each arm's 40 sessions byte-identical to `rq3_lingbot61`'s `full`** (5440 files) and LPIPS 0 at chunks ≤ 33, > 0 at chunk 34 in every arm; traced
  kept sets = simulated, 160 sessions; `test_lingbot_evict.py` passes in every shard; the 2 seed-0 `sink_window` 33 sessions 122 of 122 keyframes byte-identical to rq2_sweep's; no arm uses host memory; every run's peak >= 8 GiB below the GPU's memory and every
  session starting at <= 43.5 GiB allocated; all 40 sessions have all four arms in W; stage 20-24 CSVs and figure sets unchanged.
- **Reported, not part of the rule:** 34-60, 34-53 (the 20 chunks from the first eviction, as E at 9 and 18-37 at 17), 34-47, 48-60, 38-48, 49-60; loops and out-and-back; D2 / D1 and D3 / D1 as shares against the coverage model; 1+28+4 - 1+16+16; each split -
  `sink_window`; D1 at 9 / 17 / 33 over 38-60 and the first 20 chunks (`budgets.csv`); levels, ceiling, cost.

**Prediction (mine, before the runs).**
- **D1 -0.065** (-0.10 to -0.03), shown < 0 90%. Over 34-53 about the same as at 9 and 17's first 20 chunks (-0.078), maybe smaller (the arms differ in fewer chunks early). Levels over W: `sink_window` 0.40 (0.33-0.48), 1+2+30 0.34; `(no room)` doesn't apply (< 0.9 of 0.63).
- **D2 +0.035** (+0.015 to +0.055), shown > 0 70%. **D3 +0.005** (-0.01 to +0.02), shown 15%, `equivalent` 50%.
- Split verdict: "coverage, not the window" 30%; "coverage costs; window not bounded" 25%; "a long window costs even at equal coverage" 15%; "not told apart" 20%; else 10%.
- Order over W: 1+2+30 ≈ 1+16+16 < 1+28+4 < `sink_window`. Session SDs 0.045-0.065.

Caveats: 61 chunks are 1.85 times the cache, so only 27 chunks evict (the reason coverage can be held equal, and the limit of what 33 can show: Matrix-Game's return leg at 141-240 was where its splits differed most); one seed per scene; fidelity to
the same-seed `full`, not quality; commanded cameras; the cross-seed distance over W is a truncated stand-in; "equal coverage" is equal distance to the kept set, not the same chunks (1+16+16 shares 24 of 33 with 1+2+30).

**Ran.** Jobs 23790356-63 (8 shards, 2.39-2.53 h each, 2026-12-02 14:40-18:49, `--fail-on-oom`, clean commit a8f0703; the timing job's 3 runs at clean 9ec2f15), scoring 23790364 (9 min, `afterok`). All 8 shards exited 0, no OOM (162 of 162 runs
`complete` with 61 chunks); `test_lingbot_evict.py` passed (2 passed) in all 8. 160 runs scored against `rq3_lingbot61`'s `full`; the 2 seed-0 regression runs have no reference there and are checked against rq2_sweep by keyframe. **20.6 B200-h** with the
timing job and scoring (estimate 20.2).

**Gates: all pass**, read before any outcome: the 20 rows of `checks.csv`, plus `test_lingbot_evict.py` in every shard (logs) and `git status` (only new files in `figures/rq3_lingbot33/`; its pre-run CSVs and the stage 20-24 sets unchanged).
- 162 of 162 runs complete with 61 chunks; **chunks 0-33 of every arm byte-identical to `rq3_lingbot61`'s `full`** (5440 of 5440 keyframes); LPIPS 0 at chunks ≤ 33 and > 0 at chunk 34 in all 160 sessions.
- Traced kept sets = simulated (4 arms x 40 sessions); no arm chunk with K/V in host memory (9882 checked); the 2 seed-0 `sink_window` 33 sessions 122 of 122 keyframes byte-identical to rq2_sweep's; all 40 sessions have all four arms in W.
- Memory: every run peaks at 161.7 GiB allocated (16.6 GiB below the GPU's 178.3; reserved up to 177.4, as in rq2_sweep) and every session starts at ≤ 43.5 GiB (no leak).

**Results** (`figures/rq3_lingbot33/`; LPIPS to the same-seed 61-chunk `full`, per session the mean over the window, t 95% CI, 40 own-seed sessions).

| arm | 1+2+30 | 1+16+16 | 1+28+4 | `sink_window` 1+32 |
|---|---|---|---|---|
| W (38-60), 40 sessions | 0.390 | 0.367 | 0.390 | 0.412 |
| W, loops / out-and-back | 0.380 / 0.399 | 0.349 / 0.384 | 0.390 / 0.389 | 0.402 / 0.422 |
| 34-53, 40 sessions | 0.307 | 0.279 | 0.299 | 0.323 |

| row | window | contrast | first closer | SD | p (Holm) | reading |
|---|---|---|---|---|---|---|
| **D1: 1+2+30 - `sink_window` 33** (decides) | W | **-0.023 [-0.045, +0.000]** | 23/40 | 0.071 | 0.050 (alone) | no difference shown |
| **D2: 1+28+4 - 1+2+30** (decides) | W | **+0.000 [-0.023, +0.023]** | 19/40 | 0.071 | 0.99 (0.99) | equivalent |
| **D3: 1+16+16 - 1+2+30** (decides) | W | **-0.023 [-0.046, +0.000]** | 28/40 | 0.072 | 0.053 (0.106) | no difference shown |
| 1+28+4 - 1+16+16 | W | +0.023 [+0.005, +0.041] | 12/40 | 0.055 | 0.013 unadjusted | shown > 0, reported only |
| 1+16+16 - `sink_window` 33 | W | -0.045 [-0.062, -0.029] | 33/40 | 0.051 | < 0.0001 unadjusted | shown < 0, reported only |
| 1+28+4 - `sink_window` 33 | W | -0.023 [-0.036, -0.009] | 27/40 | 0.043 | 0.002 unadjusted | shown < 0, reported only |

Reported windows and paths (not part of the rule):

| | W loops | W out-and-back | 34-60 | 34-53 | 34-47 | 38-48 | 48-60 | 49-60 |
|---|---|---|---|---|---|---|---|---|
| D1 | -0.022 [-0.059, +0.016] | -0.024 [-0.053, +0.006] | -0.020 [-0.039, +0.001] | -0.017 [-0.037, +0.003] | -0.010 [-0.030, +0.010] | -0.015 [-0.040, +0.010] | -0.030 [-0.055, -0.005] | -0.030 [-0.055, -0.005] |
| D2 | +0.010 [-0.027, +0.047] | -0.010 [-0.039, +0.020] | -0.001 [-0.021, +0.019] | -0.008 [-0.028, +0.012] | -0.015 [-0.032, +0.003] | -0.016 [-0.038, +0.007] | +0.014 [-0.012, +0.040] | +0.015 [-0.012, +0.041] |
| D3 | -0.031 [-0.070, +0.008] | -0.015 [-0.043, +0.013] | -0.022 [-0.042, -0.002] | -0.028 [-0.049, -0.007] | -0.032 [-0.050, -0.013] | -0.037 [-0.062, -0.013] | -0.011 [-0.037, +0.015] | -0.010 [-0.035, +0.016] |
| 1+16+16 - `sink_window` | -0.053 [-0.080, -0.025] | -0.038 [-0.058, -0.019] | -0.041 [-0.055, -0.027] | -0.044 [-0.059, -0.030] | -0.042 [-0.057, -0.027] | -0.052 [-0.071, -0.033] | -0.041 [-0.062, -0.019] | -0.039 [-0.061, -0.018] |

**Decision** (`verdict.csv`): rule verdict **"not told apart"**; split verdict **"not told apart"**. No qualifier.
- D1 is not shown (p 0.0504, the CI's upper end at +0.0000), not `equivalent` (its CI reaches -0.045), and only 23 of 40 sessions (58%) are closer with 1+2+30, below the 80% of `same direction, not shown`. In the split family the positive control failed: D2 is
  `equivalent`, so no branch that reads D3 applies, and D3 (28 of 40, Holm p 0.106) is not shown either way. The rule, as fixed, says the spread rule is **not told apart** from `sink_window` at 33, and the window question is **not answered**.
- `(no room)` doesn't apply: the loops' 1+2+30 over W is at 0.60-0.61 of the cross-seed distance (0.380 against the stand-ins' 0.627-0.629). `(path-dependent)` doesn't apply: no decision row is shown on either path.
- Not planned: without the 3 most extreme sessions on each side, D1 -0.021, D3 -0.023, D2 0.000 (one side only: D1 -0.011 / -0.033, D3 -0.012 / -0.034). The nominal effects don't hinge on a few sessions; what is wide is the spread.
- **1+2+30 is the noisy arm** (not planned). The three decision rows all contain it and have session SDs 0.071-0.072, above the 0.045-0.065 the power table assumed (at 0.071 a D1 is found at 80% only from ~0.036). The three reported rows without it have 0.043-0.055.
  Per session D1, D2 and D3 correlate -0.82 / -0.75 / +0.70: in a session where 1+2+30 drifts far from `full`, all three move with it (e.g. rq2_loop_5: D1 +0.115, D2 -0.166, D3 -0.151; rq2_loop_33: -0.180 / +0.142 / +0.056).
- **Over time** (per chunk, left panel of `lingbot33.png`; not planned). At chunks 38-41 1+2+30 is further from `full` than `sink_window` (D1 +0.007 to +0.010) and than both longer-window splits (D3 -0.034 to -0.045, D2 -0.028 to -0.031). From chunk 44 on it is ahead of `sink_window` by 0.02-0.04.
  At 52-60 the splits fall into coverage order: D3 -0.006 to +0.005 (equal coverage, equal fidelity), D2 +0.012 to +0.023. In the reported windows D3 is shown < 0 over 34-47 and 38-48 (unadjusted, -0.032 / -0.037) but not over 48-60 (-0.011).
- **A candidate reason** (simulated kept sets, not tested). At 33 at most 27 chunks are evicted, gaps tie almost everywhere, and the per-scene tie-breaks of the smallest-gap rule put 1+2+30's evictions anywhere past its 2-chunk window, including recent chunks. Its
  youngest evicted chunk is 12 / 8 / 6 chunks old at chunks 35 / 38 / 44, and by chunk 60 it has evicted 6.5 of the 16 most recent. 1+16+16, 1+28+4 and `sink_window` never evict any of their last 16. At 9 and 17 1+2+k also evicted recent chunks and was the closest
  split, but there those evictions bought better coverage than every longer window tested (1.07x for 1+4+12 at 17, 1.31-1.99x for the others); at 33, 1+16+16 has the same coverage without them. Per session, how many recent chunks 1+2+30 evicts varies little (1.0-2.0 of the last 8, mean over W) and doesn't predict D1, D2 or D3
  (Spearman |r| ≤ 0.08), so this doesn't explain the session noise.
- **The long-window arms** (reported only, unadjusted). 1+16+16 beats `sink_window` 33 by 0.045 [0.029, 0.062], 33 of 40 sessions, on both paths (-0.053 loops, -0.038 out-and-back) and in every reported window (-0.039 to -0.052): it is the only arm clearly
  closer to `full` than recency at 33. 1+28+4 - 1+16+16 is +0.023 [+0.005, +0.041]: coverage at 1.58x gives up 50% of 1+16+16's gain over `sink_window` (the coverage model said 55%), but mostly on the loops (+0.041; out-and-back +0.005).
- **Against stages 23-24** (`budgets.csv`, descriptive). D1 over the 20 chunks from the first eviction: -0.078 at 9, -0.078 at 17, **-0.017 at 33** (not shown); over 38-60: -0.023 / -0.057 / -0.023. `sink_window`'s coverage ratio to the rule is the same at 33 as at
  9 (5.01x, 4.99x), so the ratio alone doesn't set the rule's gain; at 33 the absolute distances are ~5x smaller (1.57 against 8.58 past chunks over 38-60). Measured against 1+2+30, the coverage model fails at 33: it put 1+28+4 at 55% of D1 (observed 0%) and
  1+16+16 at 2.5% (observed about -100%: D3 ≈ D1, 1+16+16 is about as far below 1+2+30 as 1+2+30 is below `sink_window`).
- **Cost** (`cost.csv`): identical in all four arms: KV 117.4 GiB, peak 161.7 GiB, 400.3-401.4 s of chunks per session, 8.33-8.37 s median chunk over 38-60 (at 9: 34.5 GiB, 78.9 GiB, 3.52 s; at 17: 62.1 GiB, 106.5 GiB, 5.13 s).

**Prediction check (mine, before the runs).**
- D1 -0.065 (-0.10 to -0.03), shown < 0 at 90%: **wrong**, -0.023, outside the range and not shown. Over 34-53 "about -0.078, maybe smaller": **wrong**, -0.017.
- Levels over W: `sink_window` 0.40 (0.33-0.48): **right**, 0.412. 1+2+30 0.34: **wrong**, 0.390 (level with 1+28+4). `(no room)` doesn't apply: **right** (0.60).
- D2 +0.035 (+0.015 to +0.055), shown at 70%: **wrong**, +0.000, `equivalent`: the positive control failed. D3 +0.005 (-0.01 to +0.02), `equivalent` at 50%: **wrong**, -0.023 (1+16+16 nominally closer), not shown and not equivalent.
- Split verdict: "not told apart" had **20%**; my most likely, "coverage, not the window" (30%), didn't happen.
- Order over W: 1+2+30 ≈ 1+16+16 < 1+28+4 < `sink_window`: **wrong**; observed 1+16+16 (0.367) < 1+2+30 (0.390) = 1+28+4 (0.390) < `sink_window` (0.412).
- Session SDs 0.045-0.065: **too low** for the rows with 1+2+30 (0.071-0.072), right for those without it (0.043-0.055).
- What I missed: I carried 1+2+k's lead at 9 and 17 over to 33 as a fixed reference and checked only coverage (distance to the kept set), not where the evictions fall when gaps tie. The coverage model was fitted to splits whose evictions differed in coverage; at 33 that
  isn't what separates the arms.

**What it means / next.**
- **RQ3 on LingBot at 33:** the pre-set rule doesn't show the smallest-gap rule (1+2+30) beating `sink_window` (D1 -0.023, p 0.050), and doesn't answer the window question (the positive control D2 is `equivalent`). At 9 and 17, 1+2+k was the closest split and beat
  recency clearly; at 33 within 61 chunks it is not, and the nominal best arm is 1+16+16 (-0.045 against `sink_window`, reported only). So the "1+2+k" recommendation does not carry to a budget this large relative to the evicted history as stated.
- A candidate rule, not tested: the **longest recent window that doesn't worsen coverage** (spread slots still reach every other evicted chunk). It is 1+2+k at 9 and 17 among the splits tested (every longer one cost coverage: 1.07x for 1+4+12 at 17, 1.31x or more otherwise; 1+3+k
  wasn't simulated), and 1+16+16 at 33 within 61 chunks. Whether it beats 1+2+30 here is exactly D3, which wasn't shown (-0.023, p 0.053 unadjusted).
- Caveats: one seed per scene; fidelity to the same-seed `full`, not quality; 61 chunks are 1.85 times the cache, so only 27 chunks evict; commanded cameras; W's cross-seed distance is a truncated stand-in; the eviction-recency explanation is
  post hoc, from simulated kept sets, and doesn't explain the per-session noise.
- Next candidates: (a) a pre-registered test of that candidate rule (1+16+16 at 33) against 1+2+30 and `sink_window` on new sessions: exact references exist only for these 40, so it needs new `full` runs (~704 s each with `host_kv`, ~8 B200-h for 40, plus ~14 B200-h of arms);
  longer sessions at 33 (more evictions) would cost more again; (b) quality metrics for the recommended rule on both models; (c) a test of the cuDNN hypothesis behind the near-OOM pitfall.

## Phase B stage 26: the longest recent window at no coverage cost, LingBot at 33 on held-out sessions (B200, 2026-12-02)

Everything from here to **Ran** was written and committed before the sweep was submitted (e7234a8 before any run; the timing job's results and cost in the next commit).

**Question.** Stage 25 left a candidate rule untested: **keep the longest recent window whose spread slots still reach every other evicted chunk** (1+16+16 at 33 within 61 chunks). There 1+16+16 was the nominally closest arm (1+16+16 - 1+2+30
-0.023, p 0.053; - `sink_window` 33 -0.045, 33/40), but it was singled out after looking, so those numbers lean in its favour. **On sessions it wasn't picked on, does 1+16+16 beat both 1+2+30 and `sink_window` 33?** And, since stage 25's
post-hoc reason was that 1+2+30's random tie-breaks evict recent chunks: **is it the window, or only the tie-break?**

**New sessions.** Exact 61-chunk references exist only for stage 23's 40 sessions, so new sessions need new `full` runs. Stage 23's 40 scenes (the only LingBot workloads built), each with a **new seed: its stage 23 seed + 40** (41-80),
each with its own new 61-chunk `full` (`host_kv` G = 28, as stage 23; `configs/experiments/rq3_lingbot61_held.yaml`). A new seed changes the noise and, through `per_scene`, the tie-break schedules of 1+2+30 and 1+16+16; the scenes stay the
same, so a scene-level quirk that favoured 1+16+16 in stage 25 would carry over (stage 20: about 40% of a LingBot session's scatter is the scene, noise share 0.59).

**Why 1+16+16** (`figures/rq3_lingbot33_held/kept.csv`, and the same simulation over windows on the new seeds): the coverage ratio to 1+2+30 over 38-60 is 1.000 up to window 8, 1.001 at 12, 1.006 at 14, **1.016 at 16**, 1.032 at 18, 1.06 at 20, 1.10 at 22,
1.18 at 24. 16 is the last window within ~1.5% (a looser threshold would admit 18 at 3%).

**A fourth arm (added): 1+2+30 with ties to the oldest** (`coverage gap` without `per_scene`: when gaps tie, the oldest goes, as in Matrix-Game stages 6-7). It is the same smallest-gap rule as 1+2+30, so its coverage is 1+2+30's **exactly**
(1.000), but it evicts every other chunk from the oldest end and never a recent one while an older tie exists: its recent run is **17.0 chunks on average over 38-60**, as 1+16+16's (17.0), against 1+2+30's 4.8. It needs no window parameter.
If stage 25's post-hoc reason holds, it should do as well as 1+16+16; if a fixed 16-chunk window is what matters, it shouldn't. It's deterministic: one schedule for all scenes. Cost: +4.8 B200-h a batch.

**Arms and kept sets** (simulated, 80 sessions = both batches' seeds; coverage = mean over past chunks of the distance to the nearest kept one, ratio to 1+2+30):

| arm | role | coverage 38-60 (ratio) | recent run 38-60 / 34-47 / 48-60 | kept chunks shared with 1+2+30 / 1+16+16 | distinct kept sets at 60 |
|---|---|---|---|---|---|
| **1+16+16** | the candidate | 0.319 (1.016) | 17.0 / 18.8 / 16.4 | 23.4 / 33 | 80 of 80 |
| **1+2+30** | the rule of stages 20-25 (random ties) | 0.314 (1) | 4.8 / 8.0 / 3.5 | 33 / 23.4 | 80 |
| **1+2+30 oldest-tie** | same rule, ties to the oldest | 0.314 (1.000) | 17.0 / 25.5 / 12.0 | 23.5 / 25.1 | 1 |
| **`sink_window` 1+32** | recency | 1.571 (5.01) | 32 | 23.2 / 25.4 | 1 |

The batch-1 seeds alone give the same values to ±0.1 (stage 25's seeds: 1+16+16 1.015, recent run 16.9 vs 4.7).

**Two sessions per scene, in two batches, with a futility look.** One session per scene isn't enough: at stage 25's session SD of H (0.072), 40 sessions find H = -0.02 only 40% of the time and -0.03 73%. Batch 2 adds a second new session per
scene (seed + 80, 81-120, with its own `full`), and the decision unit becomes the **scene** (the mean of its two sessions), 40 units, so the CI still covers scenes. Batch 2 costs as much as batch 1, so it runs only if batch 1 leaves the question
open: **after batch 1, stop if both H and T have mean ≥ 0 over W** (neither alternative to 1+2+30 is even nominally closer); otherwise run batch 2. No efficacy stop, so the look spends no α (a binding futility stop can only lower it). Batch 2's
seeds are added to both configs only when the interim says continue (`tests/test_config.py` pins the batch-1 maps now).

**Power** (`power.csv`, `mde.csv`, `sd.csv`; simulated, 20000 draws). Session SDs from stage 25 over W (40 sessions): D1 0.071, H 0.072, R (1+16+16 - `sink_window`) 0.051; T has no precedent, H's is used. How much of a session's scatter averages
out over two sessions depends on the noise share: stage 20's D1 at 17 gave 0.59; Matrix-Game's stage 16 gave 0.20-0.33 against `sink_window` and 0.56-1.00 between splits. Shown with the true sign at the final (not stopped), noise share 0.6 / 0.9:

| row | session SD | true -0.01 | -0.015 | -0.02 | -0.03 | 80% at | 40 sessions only: -0.02 / -0.03 | P(stop), true 0 / -0.01 / -0.02 | P(`equivalent`), true 0 / -0.01 |
|---|---|---|---|---|---|---|---|---|---|
| H, T | 0.072 | 0.17 / 0.21 | 0.33 / 0.41 | 0.53 / 0.63 | 0.87 / 0.93 | 0.027 / 0.024 | 0.40 / 0.73 | 0.50 / 0.19 / 0.04 (one row; both: ~0.33 at 0) | 0.60 / 0.46 (share 0.6), 0.66 / 0.56 (0.9) |
| R | 0.051 | 0.30 / 0.37 | 0.58 / 0.68 | 0.82 / 0.90 | 0.99 / 1.00 | 0.019 / 0.017 | 0.68 / 0.95 | - | - |
| D1 | 0.071 | 0.17 / 0.21 | 0.34 / 0.42 | 0.55 / 0.65 | 0.88 / 0.94 | 0.027 / 0.024 | 0.41 / 0.74 | - | - |

P(`equivalent`) counts a stopped stage read on its 40 sessions. What it means: stage 25's H (-0.023), if true, is found 60-70% of the time; a true H of -0.01 isn't found (≤ 0.21) but reads `equivalent` about half the time, which would itself
answer the question ("the window at no coverage cost buys less than 0.03"). If stage 25's H was mostly selection, the likely outcome is `equivalent` or "not told apart". A third session per scene would add 0.07-0.14 of power at -0.02 for ~29 B200-h more; not proposed.

**Runs.** Batch 1 (201 runs, clean): `rq3_lingbot61_held` (`full`, `host_kv` G = 28, `--mem=256G`; 40 sessions + 1 regression: `full` rq2_loop_5 seed 1, which must equal `rq3_lingbot61`'s 61 of 61); `rq3_lingbot33_held` (plain `lingbot`: 1+16+16,
1+2+30, 1+2+30 oldest-tie, `sink_window` 1+32 on the same 40 sessions, 160 runs). `full` and arms run in separate processes (`full` shards: 4 x 10, ~2.2 h each; arm shards: 8 x 20, ~2.4 h each; `--fail-on-oom`), each shard first running
`tests/test_lingbot_stream.py` (`full`) / `tests/test_lingbot_evict.py` (arms; now with the oldest-tie kept sets at 33). Arms don't need their `full` until scoring. Batch 2, if run: the same with seeds + 80 (200 runs, no regression).
Stage 20-25 runs, CSVs and figure sets stay as they are (scoring writes only the two new roots' `eval.json`).

**Scoring.** `evaluate.py runs/rq3_lingbot33_held --scorers fidelity --ref-policy lingbot=full --ref-root runs/rq3_lingbot61_held` (same session); and, new, **the exact cross-seed distance**: `evaluate.py runs/rq3_lingbot61_held --scorers
fidelity --ref-policy lingbot=full --ref-root runs/rq3_lingbot61 --ref-seed-offset -40` (each new `full` against stage 23's `full` of the same scene; `--ref-seed-offset` is new in `scripts/evaluate.py`). Every LingBot stage so far had only a
truncated stand-in for it (stage 23's 0.627-0.629 over 38-60); this replaces it for the `(no room)` check.

**Cost.** Measured in the timing job (below): a new `full` takes **730-741 s from start to DONE** (669-699 s of chunks; stage 23: 677), an arm at 33 **436 s** (399.6 s of chunks; stage 25: 400-401). Batch 1, the 198 runs left: 39 x 740 s
(8.0 h) + 159 x 436 s (19.3 h) + 12 loads and tests (~0.7 h) + scoring (~0.3 h) + the timing job (0.62 h) = **~28.9 B200-h**. Batch 2: **~28.6 B200-h** more. Cheaper variants, not proposed: without the oldest-tie arm, ~24 h a batch (no T); batch 1
only, ~29 h (the 40-session column above).

**Timing job** (before the sweep; its runs are part of the sweep, not scored or looked at beyond the gates): in one job with `--mem=256G`, `test_lingbot_stream.py` and `test_lingbot_evict.py`; one process runs the `full` regression and
rq2_loop_5's new `full` (seed 41); a second process runs rq2_loop_5's 1+2+30 oldest-tie (seed 41), the arm never run before. Pass: tests pass; regression 61 of 61 byte-identical to `rq3_lingbot61`; the arm's chunks 0-33 byte-identical
to the new `full`'s; its traced kept sets = simulated; no OOM; every session starts at ≤ 43.5 GiB; the arm's peak ≥ 8 GiB below the GPU's memory.

**Timing job** (23816565, 2026-12-02 21:48-22:25, 0.62 B200-h, udc-ba11-27, commit e7234a8, clean tree). **All pass:** `test_lingbot_stream.py` and `test_lingbot_evict.py` 12 passed (with the oldest-tie kept sets at 33); the `full` regression **61 of 61 keyframes
byte-identical to `rq3_lingbot61`'s**; the oldest-tie arm's chunks 0-33 **34 of 34 byte-identical to the new `full`'s** (seed 41); its traced kept sets = simulated, 61 of 61; no OOM. Memory: every session starts at 42.42 GiB; `full` peaks
at 146.0 GiB (32.3 GiB headroom) with 113.9 GiB of host K/V and attends to every past chunk, with host K/V from chunk 28; the arm peaks at 161.2 GiB (**17.2 GiB headroom**; reserved 173.3) with no host K/V. These 3 runs are part of the sweep.

**Decision rule (fixed before submitting).** One decision window, **W = 38-60** (as stages 23-25; stage 25's shape over time, D3 larger at 34-47 than 48-60, is not used to pick a window). Per session the mean LPIPS of the chunk's last frame
to the same-seed `full`; per scene the mean of its sessions (final) or its one batch-1 session (if stopped); t CI over the 40 scenes. Reading per row as stage 21 (p < 0.05: `shown`, its sign; else CI inside ±0.03: `equivalent`; else
|mean| ≥ 0.02 and ≥ 80% of the scenes on its side: `same direction, not shown`; else `no difference shown`). **Each decision row alone** (no family adjustment: each answers its own question; the candidate claim needs two rows, an
intersection-union test, which needs none):
- **D1 = 1+2+30 - `sink_window` 1+32** (stage 25's rule row, replicated). `rule_verdict`: shown < 0 -> "the spread rule beats sink_window at 33"; shown > 0 -> "recency wins at 33"; equivalent -> "no gain at 33"; else "not told apart".
- **H = 1+16+16 - 1+2+30** and **R = 1+16+16 - `sink_window` 1+32**. `window_verdict`, first match: H shown > 0 -> "1+2+30 beats 1+16+16: the long window costs at 33"; R shown > 0 -> "sink_window beats 1+16+16"; **H and R both shown < 0 ->
  "the longest window at no coverage cost beats 1+2+30 and sink_window at 33"**; H shown < 0 alone -> "1+16+16 beats 1+2+30; against sink_window not shown"; else H's reading ("equivalent to 1+2+30 (within ±0.03)" or "not told apart") with R's
  ("; 1+16+16 beats sink_window", "; equivalent to sink_window", "; against sink_window not shown").
- **T = 1+2+30 oldest-tie - 1+2+30**. `tie_verdict`: shown < 0 -> "ties to the oldest beat random ties: 1+2+30's recent evictions cost"; shown > 0 -> "random ties beat ties to the oldest"; equivalent -> "the tie-break doesn't matter at 33
  (within ±0.03)"; else "not told apart".
- **Interim** (`interim.csv`): batch 1's H and T over W; both means ≥ 0 -> stop, and the three verdicts are read on batch 1 with "(stopped at 40)"; otherwise "interim: continue to batch 2" and no verdict until batch 2 is scored.
- `(no room)` on a non-shown reading if the loops' 1+2+30 level over W is ≥ 0.9 of the loops' exact cross-seed distance (`ceiling.csv`). `(path-dependent)`: a decision row shown in opposite directions on the loops and the out-and-back
  scenes. A `shown` below 0.02 is written as such.
- **Gates** (`checks.csv`, any failure: no verdict), for the batches run: all `full` runs complete with 61 chunks, no OOM; the regression `full` 61 of 61 keyframes byte-identical to `rq3_lingbot61`'s; `full` attends to every past chunk and
  has K/V in host memory from chunk 28; every session (`full` and arms) starts at ≤ 43.5 GiB allocated; all arm runs complete with 61 chunks, no OOM; **chunks 0-33 of every arm byte-identical to its session's new `full`** (5440 keyframes a
  batch), LPIPS 0 at chunks ≤ 33 and > 0 at 34; traced kept sets = simulated; no arm K/V in host memory; every arm's peak ≥ 8 GiB below the GPU's memory; every scene has all four arms in W; `test_lingbot_stream.py` /
  `test_lingbot_evict.py` pass in every shard (logs); stage 20-25 CSVs and figure sets unchanged (`git status`).
- **Reported, not part of the rule:** 34-60, 34-53, 34-47, 48-60, 38-48, 49-60; loops and out-and-back; each batch alone; 1+2+30 oldest-tie - 1+16+16 and - `sink_window`; D1, H, R with stage 25's sessions added (`with_stage25`, three
  sessions a scene; descriptive, since stage 25 suggested H); levels; the exact cross-seed distance; cost.

**Prediction (mine, before the runs).** I expect stage 25's H to shrink on new sessions: it was selected, Matrix-Game went the other way at 33 (1+16+16 +0.028 on the loops, 20/20), and LingBot's equal-coverage splits at 17 were ±0.01.
- **H -0.010** (-0.030 to +0.010); shown < 0 25%, `equivalent` 40%. **T -0.010** (-0.030 to +0.010), about H's (the two keep the same mean recent run; T's arm has more recent chunks early, fewer late); shown < 0 20%, `equivalent` 40%.
- **R -0.035** (-0.055 to -0.015), shown < 0 90%. **D1 -0.025** (-0.050 to 0.000), shown < 0 55%.
- Interim stop 15%. `window_verdict`: "beats 1+2+30 and sink_window" 25%; "equivalent to 1+2+30; beats sink_window" 30%; "not told apart; beats sink_window" 25%; stopped at 40 12%; else 8%. `tie_verdict`: shown < 0 20%, `equivalent` 35%,
  not told apart 40%, shown > 0 5%. `rule_verdict`: "beats sink_window at 33" 55%, "not told apart" 35%, else 10%.
- Levels over W: `sink_window` 0.41, 1+2+30 0.385, 1+16+16 and oldest-tie 0.375. Exact cross-seed distance over W (loops) 0.64 (0.61-0.68), a little above the stand-ins; `(no room)` doesn't apply. Session SDs: rows with 1+2+30 0.06-0.075,
  R 0.05.

Caveats: the scenes are stage 25's (only seeds, tie-breaks and references are new); one budget; 61 chunks are 1.85 times the cache (27 evictions at most); fidelity to the same-seed `full`, not quality; commanded cameras; the oldest-tie arm is
one schedule for all scenes.

**Ran (batch 1).** Timing job 23816565 (commit e7234a8, clean tree); sweep at commit d8cc576 (clean tree): `full` shards 23818923-26 (1.93-2.40 h each, `--mem=256G`), arm shards 23818927-34 (2.40-2.50 h each), 2026-12-02 22:35 to 2026-12-03 04:48,
`--fail-on-oom`; scoring 23818935 (9 min, `afterok`: 160 arms against their session's new `full`, 40 new `full`s against stage 23's of the same scene). All 13 jobs exited 0, no OOM; `test_lingbot_stream.py` (10 passed) in all 4 `full` shards,
`test_lingbot_evict.py` (2 passed) in all 8 arm shards. **29.25 B200-h** with the timing job and scoring (estimate 28.9).

**Gates: all 24 pass** (`checks.csv`), read before any outcome, plus the shard tests (logs) and `git status` (only new files in `figures/rq3_lingbot33_held/`; its pre-run CSVs and the stage 20-25 sets unchanged).
- 41 of 41 `full` runs complete with 61 chunks; the regression **61 of 61 keyframes byte-identical to `rq3_lingbot61`'s**; `full` attends to every past chunk and has host K/V at all 1320 chunks ≥ 28; every session starts at ≤ 43.5 GiB.
- 160 of 160 arm runs complete; **chunks 0-33 of every arm byte-identical to its session's new `full`** (5440 of 5440 keyframes); LPIPS 0 at chunks ≤ 33 and > 0 at 34 in all 160; traced kept sets = simulated (4 x 40 sessions); no arm K/V in host
  memory (9760 chunks); every arm peaks at 161.7 GiB (16.6 GiB headroom); all 40 scenes have all four arms in W.

**Interim** (`interim.csv`): batch 1 over W, **H +0.009, T +0.002: both ≥ 0, so the stage stops at 40 sessions** by the pre-set rule. Batch 2 is not run (28.6 B200-h not spent; its seeds were never added to the configs), and the verdicts are read on
the 40 batch-1 sessions with "(stopped at 40)".

**Results** (`figures/rq3_lingbot33_held/`; LPIPS to the same-seed new 61-chunk `full`, per session the mean over the window, t 95% CI, 40 held-out sessions, one per scene).

| arm | 1+2+30 | 1+2+30 oldest-tie | 1+16+16 | `sink_window` 1+32 |
|---|---|---|---|---|
| W (38-60) | **0.363** | 0.365 | 0.372 | 0.401 |

| row | contrast | first closer | SD | p | reading |
|---|---|---|---|---|---|
| **D1: 1+2+30 - `sink_window` 33** (decides) | **-0.039 [-0.064, -0.013]** | 27/40 | 0.078 | 0.0035 | shown < 0 |
| **H: 1+16+16 - 1+2+30** (decides) | **+0.009 [-0.022, +0.040]** | 17/40 | 0.097 | 0.55 | no difference shown |
| **R: 1+16+16 - `sink_window` 33** (decides) | **-0.029 [-0.051, -0.007]** | 27/40 | 0.070 | 0.012 | shown < 0 |
| **T: 1+2+30 oldest-tie - 1+2+30** (decides) | **+0.002 [-0.022, +0.026]** | 20/40 | 0.074 | 0.86 | equivalent |
| 1+2+30 oldest-tie - 1+16+16 | -0.007 [-0.030, +0.016] | 23/40 | 0.071 | 0.52 | reported only |
| 1+2+30 oldest-tie - `sink_window` 33 | -0.036 [-0.056, -0.017] | 29/40 | 0.061 | 0.0005 | reported only |

Reported windows, paths and the pool with stage 25 (not part of the rule; first closer after the CI):

| | 34-47 | 38-48 | 48-60 | W loops | W out-and-back | W with stage 25 (2 sessions a scene) |
|---|---|---|---|---|---|---|
| D1 | -0.027 [-0.048, -0.007] 26 | -0.041 [-0.067, -0.014] 27 | -0.038 [-0.067, -0.009] 30 | -0.034 [-0.064, -0.003] 15/20 | -0.043 [-0.086, -0.001] 12/20 | **-0.031 [-0.048, -0.013]** 25 |
| H | -0.012 [-0.040, +0.017] 24 | -0.009 [-0.044, +0.026] 24 | +0.025 [-0.006, +0.056] 14 | -0.016 [-0.058, +0.026] 11/20 | +0.035 [-0.012, +0.082] 6/20 | **-0.007 [-0.026, +0.013]** 21, equivalent |
| R | -0.039 [-0.063, -0.015] 30 | -0.050 [-0.080, -0.019] 27 | -0.013 [-0.032, +0.006] 24 | -0.050 [-0.085, -0.015] 15/20 | -0.009 [-0.036, +0.019] 12/20 | -0.037 [-0.052, -0.023] 32 |
| T | -0.003 [-0.023, +0.017] 22 | -0.001 [-0.025, +0.023] 20 | +0.005 [-0.021, +0.030] 19 | -0.013 [-0.048, +0.022] 10/20 | +0.017 [-0.017, +0.051] 10/20 | - |

**Decision** (`verdict.csv`): rule **"the spread rule beats sink_window at 33 (stopped at 40)"**; window **"1+16+16 and 1+2+30 not told apart; 1+16+16 beats sink_window (stopped at 40)"**; tie-break **"the tie-break doesn't matter at 33 (within ±0.03)
(stopped at 40)"**. No qualifier.
- `(no room)` doesn't apply: the loops' 1+2+30 is at 0.60 of the exact cross-seed distance (0.359 against 0.599). `(path-dependent)` doesn't apply: no decision row is shown in opposite directions on the two paths (H is +0.035 on out-and-back,
  -0.016 on the loops, neither shown).
- **Stage 25's candidate doesn't hold up on new sessions.** H, -0.023 in stage 25, is +0.009 here (17 of 40 scenes closer with 1+16+16). The window question is not answered at 40 sessions: H's CI reaches +0.040, so it isn't `equivalent`. Not planned:
  pooled with stage 25's sessions (two a scene) H is -0.007 [-0.026, +0.013], inside ±0.03; descriptive only, since stage 25 is where H was picked.
- **The tie-break doesn't matter** (T `equivalent`, +0.002, CI within ±0.022). Ties to the oldest keep a recent run of 25.5 chunks over 34-47 and 12 over 48-60 against 1+2+30's 8.0 and 3.5, and the two stay within 0.005 in every reported window. So
  stage 25's post-hoc reason (random ties evict recent chunks and that costs) is not supported: at equal coverage, which recent chunks survive doesn't matter at 33.
- **D1 is now shown** (-0.039, p 0.004): on held-out sessions the 1+2+30 rule beats `sink_window` 33, as at 9 and 17. With stage 25's sessions pooled (not planned) it is -0.031 [-0.048, -0.013]. Stage 25's "not told apart" (-0.023, p 0.050) was at the
  edge, not a contrary result.
- **Over time** (left panel of `lingbot33_held.png`, not planned). All three spread arms leave `sink_window` together until about chunk 47 (-0.05 to -0.06 at 43-47). 1+16+16 is ahead early (34-41), then from chunk 50 it falls back towards `sink_window`
  (R -0.013 over 48-60, not shown), while 1+2+30 and the oldest-tie arm stay at -0.03 to -0.04 to chunk 60 (D1 -0.038 over 48-60). Post hoc: late in the session 1+16+16 reaches history with 16 slots, the other two with 30, at almost the same
  distance to the kept set (1.023x over 48-60). This fits stage 17's reading on Matrix-Game (late fidelity follows the spread-slot count), but this design wasn't built to test it.
- **Session SDs are larger than planned**: H 0.097 (0.072 assumed), R 0.070 (0.051), D1 0.078, T 0.074. Per scene, H, T and D1 correlate (H-T +0.68, H-D1 -0.70, T-D1 -0.68): 1+2+30 is still the noisy arm, as in stage 25. Without the 3 most extreme
  scenes on each side: H +0.007, T +0.004, D1 -0.032, R -0.022 (not planned); the largest |H| are rq3_oab_158 (+0.356), rq2_loop_102 (-0.244), rq3_oab_71 (+0.181).
- **The exact cross-seed distance** (`ceiling.csv`; new `full` against stage 23's `full` of the same scene, W): **0.589 over all 40 scenes, 0.599 over the loops**. That is below stage 23's truncated stand-ins (0.627-0.629), so they were not the floor
  stage 23 called them; the `(no room)` readings of stages 23-25 used the stand-ins and none changes with 0.599 (the closest, stage 24's L, was at 0.95 against them and would be 0.99-1.00 here; it qualified nothing there).
- **Cost** (`cost.csv`): the four arms are identical (KV 117.4 GiB, peak 161.7 GiB, 400.3-401.5 s of chunks, 8.33-8.37 s median chunk over 38-60); the oldest-tie arm costs the same as the others. `full`: 675.6 s of chunks, 146.5 GiB peak, 113.9 GiB host.

**Prediction check (mine, before the runs).**
- H -0.010 (-0.030 to +0.010): **inside the range at its edge**, +0.009; not shown (I gave shown < 0 25%), not `equivalent` (40%). T -0.010 (-0.030 to +0.010): **right**, +0.002, `equivalent` (35%).
- R -0.035 (-0.055 to -0.015), shown at 90%: **right**, -0.029, shown. D1 -0.025 (-0.050 to 0.000), shown at 55%: **right**, -0.039, shown.
- Interim stop at 15%: **it stopped**; I underrated how likely the null was for H and T together. Window verdict: the stopped outcome had 12%. Tie verdict `equivalent` 35%: **right**. Rule verdict "beats sink_window" 55%: **right**.
- Levels: `sink_window` 0.41: **right** (0.401); 1+2+30 0.385: **too high** (0.363, the closest arm); 1+16+16 and oldest-tie 0.375: close (0.372 / 0.365).
- Exact cross-seed distance 0.64 (0.61-0.68): **wrong, lower**, 0.599 (I took the stand-ins for a floor). Session SDs: right for T and D1 (0.074, 0.078 against 0.06-0.075), too low for H (0.097) and R (0.070 against 0.05).

**What it means / next.**
- **RQ3 on LingBot, 9 to 33:** sink + 2 recent chunks + smallest-gap spread (1+2+k) beats `sink_window` at 9, 17 and, on held-out sessions, 33 (-0.039 over 38-60). At 33, neither a longer window at equal coverage (1+16+16) nor a
  tie-break that keeps more recent chunks beats it: the window at no coverage cost buys nothing shown (+0.009), and the tie-break doesn't matter (equivalent). **The 1+2+k recommendation stands, and stage 25's "doesn't carry to 33" is withdrawn:**
  that stage's D1 was at the edge (p 0.050), and new sessions show it. The candidate rule is dropped.
- Caveats: stopped at 40 sessions, one per scene (H isn't bounded: its CI reaches +0.040); the scenes are stage 25's; 61 chunks are 1.85 times the cache (27 evictions); fidelity to the same-seed `full`, not quality; commanded cameras; the late
  fall-back of 1+16+16 is post hoc.
- Next candidates: (a) quality metrics for the recommended rule on both models (WBench); (b) a test of the cuDNN hypothesis behind the near-OOM pitfall; (c) longer sessions at 33 (more evictions than 27, where 1+16+16's late fall-back and
  the slot-count reading could be tested), which needs `full` references past chunk 60 (host K/V grows ~3.45 GiB a chunk: ~230 GiB at 100 chunks, so `--mem` ≥ 320G and ~40 min a session; not costed).

## After stage 26: what the three next candidates need and cost (2026-12-03, plan, not run)

Stage 26's candidates: (a) WBench quality metrics for the 1+2+k rule on LingBot and Matrix-Game, (b) a test of the cuDNN hypothesis behind the near-OOM pitfall, (c) longer sessions at 33. Costed before any runs; nothing here is fixed yet.

**What each needs** (checked 2026-12-03):
- **(a) Quality.** No new generation: every arm's `video.mp4` exists (LingBot stages 20-26, 61 chunks, 729 frames at 16 fps; Matrix-Game `rq3_retention*` and `rq2_sweep`, 729 frames on the loops and 2889 on out-and-back, 12 fps).
  `wmh/eval/wbench_metrics.py` is a stub; WBench (`third_party/WBench` @ 01cd5fc) has the metric code, but its nested submodules (AMT, RAFT, SAM2, MegaSAM, DA3, HPSv3, TransNetV2) aren't initialised, there are no weights, and `wm-eval` has only
  torch + lpips. Three tiers by what they need:
  - tier 1, small weights (~3 GB) and pip installs only: `subject_consistency` (DINOv2-B adjacent + CLIP-B/16 to the first frame; without SAM2 masks it uses whole frames), `background_consistency` (CLIP-B/32), `imaging_quality` (MUSIQ, pyiqa),
    `aesthetic_quality` (CLIP-L/14 + LAION head), `temporal_flickering` (none), `motion_smoothness` (AMT-S), `dynamic_degree` (RAFT). AMT and RAFT need only their two nested submodules initialised (WBench's own pins, no edits).
  - tier 2, heavy installs: `spatial_consistency` (MegaSAM poses: lietorch, torch-scatter, compiled extensions; + DreamSim), `reconstruction_consistency` / geometric (Depth-Anything-3). They overlap with what revisit LPIPS and the camera scorer
    already measure; not proposed now.
  - tier 3, VLM metrics: need an external API key (Doubao) and would send our frames to a third-party service. Not proposed.
  WBench scores whole videos; here arms share their frames up to the first eviction, so a whole-video score dilutes the difference. Scores have to be per chunk, read over the stages' windows (LingBot W = 38-60; Matrix-Game as its stages).
- **(b) cuDNN.** Nothing in `wmh/` or upstream sets cuDNN flags, so PyTorch's defaults apply: heuristic algorithm choice (no benchmark), and when the first choice's workspace can't be allocated, the next one is tried and the plan is cached for the
  process. That fits stage 23 (a near-OOM process differs from chunk 0 onwards in every later session, also after memory was freed). It can be tested on the VAE alone, without the 14B DiT, in one short job.
- **(c) Longer sessions at 33.** Only the 20 out-and-back scenes are longer than 61 chunks (241); the loops are 61, and a longer loop workload would change the noise from chunk 0, so the loops can't be extended. The noise is drawn for the
  whole workload and `max_chunks` truncates, so an out-and-back run to N > 61 must reproduce stages 23/26's 61-chunk `full`s and arms byte for byte up to 60 (a free gate). The path: out 41-140, return 141-240, so chunks 61-140 are more
  outbound (more evictions only) and only N = 241 reaches the return leg, where Matrix-Game's gain was largest (stage 14: -0.237 at 33). Costs, from the stage 26 `full` trace (chunk time 0.539 n - 6.32 s past chunk 30, G = 28) and the arm at
  33 (8.35 s a chunk):

| N | evictions at 33 | `full` per session | host K/V (`--mem`) | `full` GPU peak | arm per session | 20 sessions, `full` + 3 arms |
|---|---|---|---|---|---|---|
| 61 (now) | 27 | 0.21 h | 114 GiB (256G) | 146 GiB | 0.12 h | - |
| 121 | 87 | 0.92 h | 321 GiB (~390G) | 152 GiB | 0.26 h | ~36 B200-h |
| 181 | 147 | 2.2 h | 528 GiB (~630G) | 157 GiB | 0.40 h | ~70 B200-h |
| 241 | 207 | 4.0 h | 735 GiB (~870G) | 163 GiB | 0.54 h | ~113 B200-h |

  B200 nodes have 2 TB for 8 GPUs, so at 241 at most two `full` jobs fit on a node. 20 scenes is half of stages 23-26's 40; a second seed per scene (stage 23's and stage 26's seeds both have 61-chunk prefixes to check against) doubles the cost.
  Risk: with 3-8x the evictions, every arm may approach the cross-seed distance (0.59-0.60 over 38-60), leaving `(no room)`.

**Comparison.**

| | question | B200-h | other cost | value |
|---|---|---|---|---|
| (a) quality, tier 1 | does the rule's fidelity gain come with a quality cost or gain over `sink_window`, and how far are both from `full`? | 0 | ~1 day of setup; scoring ~3-10 GPU-h on A100/A40 (to be measured) | lifts the caveat every stage carries ("fidelity, not quality"); the proposal's WBench metrics |
| (b) cuDNN | is the near-OOM non-reproduction a cached cuDNN fallback, and does warming the plans at load fix it? | ~0.5 (+1 end to end) | a GPU test, ~half a day | turns a pitfall into a known cause with a guard; de-risks (c), which runs closer to memory limits |
| (c) at 121 / 241 | does 1+2+30 hold with 3-8x the evictions / on LingBot's return leg? | ~36 / ~113 (20 sessions) | large `--mem`; days of queue | the only one that adds an RQ3 fidelity result; 20 scenes, risk of `(no room)` |

**Recommended order: (a) first, (b) alongside it, (c) decided after (a).** (a) answers the open caveat of all 26 stages at no B200 cost; (b) is cheap and independent; whether (c) is worth 36-113 B200-h depends on whether the rule changes anything but
fidelity. If (c) is run, 241 (the return leg) is the version that asks a new question; 121 only adds evictions.

**Plan for (a)** (rule and margins fixed after A1, before the main set is scored):
- **A0, setup (no GPU).** A separate env `wm-wbench` (`envs/wbench.yml`: `wm-eval`'s torch + WBench's tier-1 requirements, `transformers<4.52`), so `wm-eval`, which produced every fidelity number, stays as it is. Initialise only `third_party/WBench/third_party/{amt,RAFT}`;
  weights to `data/checkpoints/wbench/` (`WBENCH_WEIGHTS_DIR`), downloaded on the login node. `wbench_metrics.score_run`: decode `video.mp4` and call WBench's metric classes per chunk (per-frame metrics on the chunk's frames; first-frame similarity
  per chunk; adjacent-frame terms within and across chunks), plus WBench's whole-video score for comparison with its leaderboard; results under `eval.json["wbench"]`. `evaluate.py --scorers wbench`, a plumbing test with no GPU, and
  `analysis/rq3_quality.py` with a `configs/figures.yaml` entry.
- **A1, one GPU job (A100/A40, ~1 h).** Timing for the cost of A2; determinism (one video scored twice gives identical values); identical prefixes (two arms of one session give equal per-chunk values up to the first eviction; Matrix-Game within decode noise);
  and **a sensitivity gate on data outside the decision set**: LingBot `rq2_sweep` `sink_window` 1+4 vs 1+32 (seed 0, 20 loops) and Matrix-Game `rq2_sweep` `native` vs `full`. A metric that doesn't separate those beyond session noise is reported but takes no part in the decisions.
  The equivalence margins come from those ranges.
- **A2, the main set (~600 videos).** LingBot: stage 23/24 sessions (`full`, 1+2+6, `sink_window` 9, 1+2+14, `sink_window` 17: 200) and stage 26's (`full`, 1+2+30, `sink_window` 33: 120). Matrix-Game seed 0: loops and out-and-back x (`full`, 1+2+6 / 14 / 30,
  `sink_window` 9 / 17 / 33): 280. Rows per model and budget: rule - `sink_window` and each - `full`, per metric over the stage's window, paired by session. Proposed primary rows: first-frame CLIP similarity (scene drift) and `background_consistency`;
  `imaging_quality` / `aesthetic_quality` as non-inferiority guards; `dynamic_degree` as a check, since a video that moves less looks more consistent (the pitfall from RQ2).

**Plan for (b)** (`tests/test_lingbot_cudnn.py`, GPU, `wm-lingbot-b200`; VAE only):
- One process: encode rq2_loop_5's conditioning and decode a fixed latent (reference hashes). Then for free memory F in {16, 8, 4, 2, 1, 0.5} GiB (a filler tensor), encode/decode again, free the filler, `empty_cache()`, and encode/decode once more;
  cuDNN's chosen engines logged (`CUDNN_LOGLEVEL_DBG=3`). A fresh process with the same filler as a control.
- The hypothesis predicts: below some F the output changes; it **stays** changed after the filler is freed; a fresh process without pressure is back to the reference. If no F changes it, the VAE isn't the cause (next: the DiT's own convolutions or the text encoder).
- If confirmed, the guard: run each conv shape once at `load()` (plans cached before memory fills), then repeat the sequence: the output should be unchanged, or fail with a clean OOM, never silently differ. End to end (+~1 B200-h): replay stage 23's
  failing sequence (`full` rq2_loop_5, a forced near-OOM, then rq2_loop_72's 1+2+14) with the guard, against stage 20's keyframes.

## A0 done: WBench tier-1 scorer and the cuDNN test (2026-12-03)

Step A0 of plan (a), and `tests/test_lingbot_cudnn.py` for (b). No B200 time; ~0.4 A100-h of checks (jobs 23882737, 23883026, 23883730). `analysis/rq3_quality.py` is not written yet:
it is easier to write once A1 has fixed the metrics and margins.

**Setup** ([setup](../setup.md#wbench-tier-1-metrics-2026-12-03)): `wm-wbench` (`envs/wbench.yml`, a superset of `wm-eval`; pyiqa 0.1.15 is the newest that allows WBench's transformers < 4.52),
the 7 tier-1 weight folders (2.4 GB of the 110 GB repo, pinned @ 1c5fde9) in `data/checkpoints/wbench/`, and only WBench's `amt` / `RAFT` submodules. Two changes from WBench's own install, both outside `third_party/`:
AMT-S's checkpoint needs `typing.OrderedDict` allow-listed under torch ≥ 2.6's `weights_only` loading, and a RAFT that fails to load raises instead of WBench's silent fall-back to Farneback flow. Loads offline.

**How the per-chunk scores are defined** (`wmh/eval/wbench_metrics.py`; this refines "per chunk" in the plan):
- Each metric is a mean of per-frame / per-pair / per-triple terms, computed **densely at WBench's own time step**: every frame i is an anchor, paired with i - s (triple: i - 2s, i - s, i),
  where s is WBench's sampling rate for that metric in frames (LingBot 16 fps: 8 for the consistency / per-frame-quality metrics, 2 for flickering, motion smoothness and dynamic degree;
  Matrix-Game 12 fps: 6 / 1 / 1 / 2). First-frame terms compare with frame 0 of the session.
- A term counts in the chunk of its **latest** frame, so chunk c's value depends only on frames up to the end of c: arms with identical frames up to their first eviction get identical values there.
- **Built-in check:** restricted to anchors at multiples of s, the terms are exactly WBench's whole-video formula on its sampled frames. Each run stores WBench's own score (`video`, its code and
  sampling) and the rebuilt one (`video_from_terms`). On the smoke videos they agree to ≤ 1.6e-7 for all six metrics that can be rebuilt (dynamic degree is a thresholded count with an early stop).
- Components are kept apart: `bg_clip_first` (CLIP-B/32 to the first frame, the proposed primary "scene drift" row), `bg_clip_adj`, `sc_dinov2_adj`, `sc_clip_first`, and the WBench
  combinations `background_consistency` / `subject_consistency` (no SAM2 masks: whole frames, so not comparable with the leaderboard's subject score).
  `dynamic_degree` per chunk is the fraction of pairs over WBench's flow threshold; `flow_top5` is the flow itself.
- Output: `eval.json["wbench"] = {chunks: {metric: {"<c>": v}}, video, video_from_terms, meta}`; `analysis.load.load_wbench` gives one row per (run, chunk).
  `evaluate.py --scorers wbench [--wbench-chunks A-B] [--wbench-stride N]`.

**Smoke, A100** (one LingBot session, one Matrix-Game out-and-back `full`; output in `/scratch/fjy3ws/wbench_smoke/`, not in the runs' `eval.json`):

| video | frames | scoring | of which RAFT / AMT / MUSIQ+CLIP-L / whole-video | `bg_clip_first` chunk 0 / 20 / last | mean `dynamic_degree` |
|---|---|---|---|---|---|
| LingBot rq2_loop_102, 1+16+16 seed 58 | 729 | 142 s (+16 s model load, once per process) | 59 / 23 / 23 / 18 s | 0.958 / 0.834 / 0.690 | 0.87 |
| Matrix-Game rq3_oab_101 `full` | 2889 | 548 s | 205 / 73 / 89 / 140 s | 0.996 / 0.838 / 0.605 | 0.003 |

- **A2 cost is higher than the plan's 3-10 GPU-h:** ~0.19 A100-s per frame, ~740k frames in the A2 set → ~39 A100-h if every chunk is scored. Restricted to the stages' windows
  (`--wbench-chunks`; earlier frames that pairs reach back to are decoded too) ~15 A100-h; with `--wbench-stride 2` on the heavy metrics ~10. A1 should fix the windows and the stride (does stride 2 change the rows?).
- Matrix-Game's chunks are almost never "dynamic" by WBench's threshold (top-5% flow under its 8.25 px threshold at 352 px short side), so for Matrix-Game the RQ2-pitfall check has to use `flow_top5`, not `dynamic_degree`.
- **For A1's identical-prefix check:** the videos are x264 with look-ahead (rate control / B-frames see up to ~40 frames ahead), so two arms' *decoded* frames may differ a few chunks *before*
  their first eviction even when the generated frames are identical. Compare up to ~4 chunks before the first eviction, or check how far back the difference reaches.

**(b) `tests/test_lingbot_cudnn.py`**: VAE only, through the adapter's own `_encode_condition` / `_decode` (rq2_loop_5, first 4 chunks: every conv shape of a session). Reference probe; then for each free-memory level
(the plan's 16..0.5 GiB plus a finer grid around the probe's peak) a filler, probe (`under`), free + `empty_cache`, probe again (`after`); CUDA kernel names per probe via the profiler; fresh-process controls.
Asserted: under pressure the reference or a clean OOM, after release the reference. Report in `logs/lingbot_cudnn_<job>.json`. Changed from the plan: no warm-up guard is built in (see below), and
kernel names replace `CUDNN_LOGLEVEL_DBG` as the engine evidence (the cuDNN log can still be switched on in the job's environment).

Checked on two A100s (40 and 80 GB; LingBot env, the test's bugs shaken out), **not the B200 experiment**, though the result is already informative:
- Levels 16 down to 7.15 GiB (the probe's peak is 7.65): same output, same kernels. 4 GiB: other kernels (a TF32 implicit GEMM), same output, and the kernels stay after release (plans are cached per process).
- **2 / 1 / 0.5 GiB: the probe OOMs, and afterwards the same process gives another output for good:** max 1 grey level on 0.87% of the pixels, conditioning latents off by up to 2.8e-3, new kernels
  (cuDNN fp32 Winograd, FFT). That is stage 23's signature (≤ 1 grey level on 0.9%).
- **Fresh-process controls: the same pressure in a cold process also OOMs, but afterwards it gives the reference** (and with no filler a fresh process reproduces it). So the switch needs
  plans that were already cached: when a cached plan's workspace can't be allocated, another plan runs and is cached in its place.
- Consequence for the plan's guard: warming the plans at `load()` is the precondition, not a guard. Candidates instead: keep `--fail-on-oom` and one OOM-free process per shard (current
  practice), plus a cheap canary (re-run a fixed VAE probe after any near-OOM chunk or at each `reset()`, compare with the hash taken at load, fail loudly). Disabling cuDNN for the VAE would break
  byte identity with every existing run.
- To do on B200 (~0.2 B200-h at this size): the same test in `wm-lingbot-b200`; B200 has its own engine set, so the A100 result is the mechanism, not yet the cause of stage 23.

## Step A1: scorer checks and the sensitivity gate (2026-12-04)

Everything from here to **Ran** was written before the A1 jobs were submitted. A1 fixes how A2 is scored (windows, stride, GPUs) and which metrics, with which margins, take part in A2's decisions.
No LingBot video scored here is in the A2 set (A2's LingBot sessions are stages 23-26's own seeds). **Matrix-Game has no sessions outside A2** (A2 uses its seed-0 sessions, which are `rq2_sweep`'s), so its gate
videos `sink_window` 1+32 and `full` on the loops are also A2's comparators at 33 (the plan's own `native` vs `full` gate had the same overlap). The gate reads only differences between budgets, never an A2 rule arm, so it can't
show an A2 contrast; but `gate.csv`'s `large` column is the level of an A2 comparator. The A2 rule is set from the gate's differences, margins and the checks, not from those levels (added after submitting, before any result).

**Changed from the plan.**
- **Per-anchor terms are saved** (`wbench_terms.npz` next to `eval.json`; `wbench_metrics.load_terms` / `terms_to_chunks`). Any window or a coarser stride can be read from one stride-1 scoring without rescoring, and
  prefixes can be compared term by term. C2 checks that the offline derivation equals a real windowed / stride-2 scoring.
- **`evaluate.py --select GLOB --shard I/N`**: a shard holds whole sessions (model, workload, seed), so the two arms of a paired row are always scored in one process on one GPU.
- **The gate gets a Matrix-Game row with LingBot's yardstick**: `sink_window` 1+4 vs 1+32 on both models (the same 8x budget step), because the margins are taken from it. The plan's Matrix-Game `native` vs `full` is kept, reported.
  The gate set is scored on every chunk at stride 1, so its windows and stride-2 values come from the terms.

**Checks.**
- **C1 determinism.** One LingBot video (the A0 smoke video, stage 26's 1+16+16 rq2_loop_102 seed 58) scored twice in one process: per-chunk values, terms and whole-video scores bitwise equal. Against the A0 smoke job (another
  process, A100-80GB): reported. On an A40: max |difference| of the W means, reported against the margins; A2 pools GPU types only if every decision metric's difference is < margin / 10, else A2 runs on A100s only.
- **C2 derivation.** The windowed and stride-2 / 4 scorings (LingBot W 38-60 and E 10-29; Matrix-Game out-and-back return 141-239, loop 45-60) equal the stride-1 whole-run terms regrouped (max |difference| ≤ 1e-6;
  the consistency features are batched, so the batch composition may differ).
- **C3 identical prefixes**, all 20 loops: LingBot 1+4 vs 1+32 and `full` (38-39 chunks, OOM) vs 1+32; Matrix-Game `native` vs `full`, 1+4 vs 1+32, 1+32 vs `full`. Pass (LingBot): every term whose frames all precede the
  first differing *decoded* frame is bitwise equal; reported: how many frames before the first eviction the decoded videos start to differ (x264 look-ahead), and the largest per-chunk difference before the first eviction.
  Matrix-Game: generated frames differ by decode noise between processes, so only the per-chunk difference before the eviction is reported, against the margins.
- **C4 timing**, A100: LingBot 729 frames (whole, W stride 1 / 2 / 4, E stride 2), Matrix-Game out-and-back `native` 2889 frames (whole, return stride 1 / 2), a Matrix-Game loop (whole, 45-60 stride 1 / 2). Gives A2's cost per
  configuration.

**Sensitivity gate** (`analysis/rq3_quality.py`, `figures/rq3_quality_gate/`). Data: `rq2_sweep`, seed 0, the 20 loops (no LingBot A2 session; Matrix-Game's, see above).
- Per session, the mean of a metric's per-chunk values over the decision window: **LingBot 38-60** (A2's W), **Matrix-Game 45-60** (its loop stages' window). Rows, paired over the 20 scenes:
  **G = `sink_window` 1+4 - 1+32** (decides, each model); N = Matrix-Game `native` - `full` (reported). Other windows reported: `all` 1-60; LingBot E 10-29 (1+32 evicts nothing before 34, so E is 1+4 against full history).
- Metrics (11): `bg_clip_first`, `bg_clip_adj`, `background_consistency`, `sc_clip_first`, `sc_dinov2_adj`, `subject_consistency`, `imaging_quality`, `aesthetic_quality`, `temporal_flickering`, `motion_smoothness`, `flow_top5`.
  `dynamic_degree` is reported only (a thresholded count; Matrix-Game is never "dynamic").
- **A metric passes for a model if G's two-sided paired t-test p, Holm-adjusted over the 11, is < 0.05.** A metric that fails is reported for that model but takes no part in its A2 decisions.
- **Margin for A2** (per metric and model): **|mean G| / log2(33 / 5)**, the change of one budget doubling if the metric is linear in log2(budget) between 5 and 33 past chunks. A2's `equivalent` will mean "the rule and
  `sink_window` differ by less than one budget doubling's worth of quality". If C1 shows a cross-GPU or C3 a decode-noise difference above a margin / 10, that is reported with the A2 rule.
- Reported, not gating: `motion_r`, the per-scene correlation of G on each metric with G on `flow_top5` (a video that moves less looks more consistent; RQ2's pitfall).

**Jobs.** Gate scoring: 10 A100 shards of `evaluate.py runs/rq2_sweep --scorers wbench --select ... --shard i/10` (140 videos: LingBot 1+4, 1+32, `full`; Matrix-Game `native`, 1+4, 1+32, `full`; ~6 A100-h).
Timing / C1 / C2: `scripts/rq3/wbench_a1.py timing logs/wbench_a1/a100` (A100), `... logs/wbench_a1/a40 --variants L-all` (A40). Then `wbench_a1.py check logs/wbench_a1` (CPU) and the gate analysis.

**After A1:** the A2 rule (rows, primary metrics, multiplicity, readings) is fixed from the passing metrics and their margins, before any A2 video is scored.

**Ran** (2026-12-04, commit 3c334fa + this step's uncommitted changes; ~6.5 A100-h + 0.05 A40-h). Gate array 23926630 (10 A100 shards, 140 videos, 29-52 min each, all `wbench` scores and terms written), timing 23926631 (A100),
cross-GPU 23926632 (A40); checks `wbench_a1.py check logs/wbench_a1` (`logs/wbench_a1/checks.json`) and `analysis/rq3_quality.py` (`figures/rq3_quality_gate/`) on the login node.

**Checks.**
- **C1 passes.** Same process: per-chunk values, terms and whole-video scores bitwise equal. Against the A0 smoke job (another process and node, A100-80GB): bitwise equal. A40 vs A100: terms differ (RAFT flow up to 47 px on single pairs,
  CLIP / MUSIQ / LAION terms up to 1.4e-3), but W means by ≤ 9.3e-5 (`flow_top5` 0.008 px), < 1/100 of every margin below, so **A2 may use A100s and A40s** (shards keep sessions whole anyway).
- **C2: equal to the regrouped terms within 1.3e-7 (LingBot) and 1.8e-5 (Matrix-Game)**, not the 1e-6 I wrote: the consistency features are extracted in batches, and Matrix-Game's batches change more when the window changes. 1.8e-5 is < 1/1000
  of every margin, so A2 reads windows and stride from the terms (`rq3_quality._chunk_values`).
- **C3 passes, 100 of 100 pairs.** LingBot (1+4 vs 1+32, `full` vs 1+32; 20 sessions each): every term before the first differing decoded frame equal (to 1e-16: `*_first` terms of a 38-chunk and a 61-chunk video sum in another order;
  tolerance 1e-12). **The x264 look-ahead reaches 15-39 frames (≤ 3.3 chunks) before the first eviction**; every chunk before that is identical (chunks 1-30 of `full` vs 1+32: ≤ 1e-16). Matrix-Game: decoded frames differ from frame 0-400 on (decode noise
  between processes; their eviction is at chunk 2 / 6 / 34); `sink_window` 1+32 vs `full` over chunks 1-30, the noise in a session's window mean is ≤ 0.28 of the margin for the first-frame metrics (`bg_clip_first` max 8.8e-3, mean 7e-4),
  ≤ 0.03 for imaging / aesthetic, and zero-mean: it widens Matrix-Game's CIs a little, it doesn't shift them.
- **C4 timing.** The A100 timing job shared node udc-an36-7 with two gate shards (CPU-bound preprocessing), so its absolute times are 2-4x inflated (the same video took 646 s, then 319 s; on the A40 alone 169 s; A0's A100 142 s).
  Usable: the gate shards' throughput, **0.18 A100-s per frame at stride 1** (A0: 0.19), and the anchor counts: stride 2 halves the four heavy metrics (85% of the time). Per video at stride 2: LingBot whole ~87 s, Matrix-Game loop whole ~75 s,
  Matrix-Game out-and-back return leg (141-239) ~100 s.
- **Stride 2 doesn't change the gate.** From the terms, the G rows of the four thinned metrics move by ≤ 0.0015 at stride 2 (≤ 1/10 of a margin; same CIs and p); stride 4 moves Matrix-Game imaging by 0.005. A2 uses stride 2.

**Gate** (`gate.csv`; G = `sink_window` 1+4 - 1+32 per scene over W, 20 loops; `small` / `large` = the arms' means; p Holm-adjusted over the 11):

| model | metric | 1+4 | 1+32 | G [95% CI] | dz | p (Holm) | motion_r | passes | margin |
|---|---|---|---|---|---|---|---|---|---|
| LingBot | `bg_clip_first` | 0.791 | 0.743 | +0.048 [+0.026, +0.069] | 1.04 | 0.002 | 0.21 | yes | 0.0175 |
| LingBot | `sc_clip_first` | 0.799 | 0.766 | +0.033 [+0.014, +0.053] | 0.80 | 0.016 | 0.21 | yes | 0.0122 |
| LingBot | `background_consistency` | 0.875 | 0.850 | +0.025 [+0.012, +0.038] | 0.92 | 0.006 | 0.15 | yes | 0.0091 |
| LingBot | `subject_consistency` | 0.857 | 0.831 | +0.026 [+0.011, +0.040] | 0.83 | 0.013 | -0.05 | yes | 0.0095 |
| LingBot | `imaging_quality` | 0.616 | 0.581 | +0.035 [+0.012, +0.059] | 0.70 | 0.038 | -0.13 | yes | 0.0130 |
| LingBot | `aesthetic_quality` | 0.550 | 0.534 | +0.016 [-0.009, +0.040] | 0.30 | 0.79 | 0.11 | no | - |
| LingBot | `temporal_flickering` | 0.914 | 0.927 | -0.013 [-0.023, -0.003] | -0.60 | 0.087 | 0.16 | no | - |
| LingBot | `bg_clip_adj`, `sc_dinov2_adj`, `motion_smoothness`, `flow_top5` | | | +0.002, +0.019, -0.003, +3.6 px | ≤ 0.54 | ≥ 0.13 | | no | - |
| Matrix-Game | `bg_clip_first` | 0.692 | 0.605 | +0.087 [+0.048, +0.126] | 1.05 | 6e-4 | -0.28 | yes | 0.0320 |
| Matrix-Game | `sc_clip_first` | 0.694 | 0.608 | +0.086 [+0.050, +0.123] | 1.10 | 5e-4 | -0.36 | yes | 0.0318 |
| Matrix-Game | `imaging_quality` | 0.542 | 0.476 | +0.065 [+0.027, +0.104] | 0.79 | 0.007 | 0.15 | yes | 0.0241 |
| Matrix-Game | `aesthetic_quality` | 0.402 | 0.280 | +0.123 [+0.087, +0.158] | 1.62 | 6e-6 | -0.44 | yes | 0.0450 |
| Matrix-Game | `bg_clip_adj` / `sc_dinov2_adj` | 0.945 / 0.846 | 0.986 / 0.950 | -0.041 / -0.104 | -2.2 / -1.8 | < 2e-6 | -0.57 / -0.71 | yes (motion) | 0.015 / 0.038 |
| Matrix-Game | `temporal_flickering` / `motion_smoothness` | 0.942 / 0.958 | 0.982 / 0.985 | -0.040 / -0.028 | -1.6 / -1.3 | < 7e-5 | -0.69 / -0.69 | yes (motion) | 0.015 / 0.010 |
| Matrix-Game | `flow_top5` | 18.2 px | 1.4 px | +16.8 [+12.6, +21.0] | 1.86 | 9e-7 | - | yes | 6.2 |
| Matrix-Game | `background_consistency` / `subject_consistency` | | | +0.023 / -0.009 | 0.52 / -0.14 | 0.06 / 0.53 | | no | - |

- **The metrics see the budget, in the same direction in both models: with 8x more cache, the late video drifts further from the opening view (`*_clip_first` -0.03 to -0.09) and scores lower on per-frame quality (MUSIQ -0.035 / -0.065).**
  LingBot: 5 of 11 pass, all first-frame similarities and their composites plus `imaging_quality`; nothing frame-to-frame (adjacent terms, flicker, smoothness, flow) moves, and no passing metric tracks motion (|motion_r| ≤ 0.21).
  In LingBot the two arms coincide up to chunk ~33 and part when 1+32 starts evicting (E = 10-29, 1+4 against full history: every |G| ≤ 0.009, none shown; `gate_curves.png`), so this is a late-session effect of the larger cache, not of evicting early.
- **Matrix-Game with a large cache goes still.** `flow_top5` 1.4 px at 1+32 against 18 px at 1+4 (and `full` 2.7 vs `native` 21), the RQ2 finding ("more cache, the video changes less"), here with WBench's own flow. Its adjacent-frame metrics follow the stillness
  (motion_r -0.57 to -0.71): they pass, but they measure motion, not quality. Its first-frame and per-frame metrics don't track motion (|motion_r| ≤ 0.44) and fall with the cache all the same: the still frames are drifted and degraded.
- N (`native` - `full`, Matrix-Game, reported): imaging +0.112, aesthetic +0.123, flow +18.7 px, all shown; first-frame similarity -0.027 (not shown) and adjacent terms negative: `native` drifts as far but stays sharp and moving.
- RQ2 tie-in: in both models the larger cache is the lower-quality video late in the session; for LingBot this sits beside RQ2's "more cache, worse camera following" (a loop that follows its commands returns to the opening view, so part of `*_first` is camera following).

## A2 rule (2026-12-04, fixed after A1, before any A2 video is scored)

**Question.** At equal KV budget, does the 1+2+k spread rule (stages 14-26) cost or gain WBench quality against `sink_window`, and where are both against `full`? Fidelity said the rule is closer to `full`; the gate says, in both models, that
more cache is *lower* late-session quality. So the answer could go either way: the rule keeps older context (like a larger cache) but also sits closer to `full`, the lowest-quality video of the gate.

**Set** (`analysis/rq3_quality.py`, `A2_ARMS`; existing videos only, 0 B200-h):
- LingBot, W = 38-60, unit = scene: **9** = stage 24's 40 sessions (1+2+6 vs `sink_window` 1+8); **17** = stage 23's 40 (1+2+14 vs 1+16); **33** = stage 25's 40 + stage 26's batch-1 40 (1+2+30 vs 1+32; **added**: stage 25's sessions have their 61-chunk
  `full`, so 33 gets two sessions per scene for 80 more videos, as stage 26's design). `full` of the same session (`rq3_lingbot61` / `rq3_lingbot61_held`). 400 videos.
- Matrix-Game, seed 0, unit = scene: the 20 loops over **45-60** and the 20 out-and-back scenes over the return leg **141-239**; **9** = 1+2+6, **17** = 1+4+12 on the loops (**changed**: 1+2+14 was never run on the loops; stage 13's 1+4+12 is the loops'
  closest split at 17) and 1+2+14 on the out-and-back scenes, **33** = 1+2+30; against `sink_window` 1+8 / 1+16 / 1+32 and `full`. 280 videos, of which the 40 loop `sink_window` 1+32 / `full` were scored by the gate.
- Every value is read from the saved terms at stride 2 (`A2_STRIDE`), whatever stride a run was scored at.

**Metrics** (from the gate; margins = `gate.csv`):
- **Primary, both models: `bg_clip_first`** (drift from the opening view; LingBot margin 0.0175, Matrix-Game 0.0320) **and `imaging_quality`** (per-frame MUSIQ; 0.0130 / 0.0241). Both pass in both models, neither tracks motion, and using the same two
  keeps the models comparable (Matrix-Game's `sc_clip_first` and `aesthetic_quality` have larger dz but are secondary).
- Secondary (gate-passing, |motion_r| < 0.5; unadjusted p, reported): LingBot `sc_clip_first`, `background_consistency`, `subject_consistency`; Matrix-Game `sc_clip_first`, `aesthetic_quality`. Not used: everything that failed the gate, and
  Matrix-Game's adjacent-frame metrics (motion proxies there). Check: `flow_top5`.

**Rows and readings.** Per model and budget, paired over scenes: **R = rule - `sink_window`** (decides, primary metrics), F_rule = rule - `full`, F_sw = `sink_window` - `full` (reported; Matrix-Game also per shape). **Holm over a model's 6 R rows**
(2 metrics x 3 budgets). Reading: Holm p < 0.05 -> `shown` and its sign; else CI inside ±margin -> `equivalent`; else |mean| ≥ margin and ≥ 80% of scenes on its side -> `same direction, not shown`; else `no difference shown`.
Verdicts per model and budget: `quality_verdict` from `imaging_quality` ("the rule has higher frame quality" / "the rule costs frame quality" / "no frame-quality difference (within one budget doubling)" / "not told apart"), `drift_verdict`
from `bg_clip_first` ("stays closer to" / "drifts further from the opening view" / "no drift difference" / "not told apart"); a shown verdict gets "(motion differs)" if R on `flow_top5` has p < 0.05.

**Gates** (before reading): every row has 40 units; LingBot `wbench_a1.py prefix` passes on every rule / `sink_window` / `full` pair of a session (terms equal before the first differing decoded frame); all of A2 scored with stride ≤ 2 on A100 / A40.

**Sensitivity** (approximate: G's scene SDs, which include an 8x budget step, so likely an overestimate for R). n = 40: CI half-width LingBot 0.015 (`bg_clip_first`) / 0.016 (imaging) against margins 0.0175 / 0.0130, Matrix-Game 0.027 / 0.027
against 0.032 / 0.024: `equivalent` is reachable for drift in both and borderline for imaging. Shown at Holm-6 with 80%: ~0.028 / 0.030 (LingBot), ~0.049 (Matrix-Game), i.e. 1.6-2 margins.

**Scoring** (not run; ~16 A100-h, ~2-4x that on a CPU-contended node; 20 shards, ~1-2 h wall). In `wm-wbench`, `scripts/slurm/gpu_cmd.sbatch` with `--gres=gpu:a100:1` (or a40), one array per root, `--shard $SLURM_ARRAY_TASK_ID/N`, all with
`--scorers wbench --wbench-stride 2` (one `--select` per policy tag: Python's glob has no braces, the braces below are shorthand):
- LingBot, whole videos: `rq3_lingbot9` (`--select 'lingbot/*/coverage-k6-per_sceneTrue-sink1-spreadgap-window2/clean-seed*' --select 'lingbot/*/sink_window-sink1-window8/clean-seed*'`), `rq3_lingbot61` (`full`, `coverage-k14-...-window2`,
  `sink_window-sink1-window16`), `rq3_lingbot33` and `rq3_lingbot33_held` (`coverage-k30-per_sceneTrue-...-window2`, `sink_window-sink1-window32`), `rq3_lingbot61_held` (`full`).
- Matrix-Game loops, whole: `rq3_retention` (`matrixgame/rq2_loop_*/coverage-k{6,30}-...-window2/clean-seed0`, `coverage-k12-...-window4`), `rq2_sweep` (`matrixgame/rq2_loop_*/sink_window-sink1-window{8,16}/clean-seed0`).
- Matrix-Game out-and-back, `--wbench-chunks 141-239`: `rq3_retention_oab` (`matrixgame/*/coverage-k{6,14,30}-...-window2/clean-seed0`, `sink_window-sink1-window{8,16,32}`, `full`), `rq2_sweep` (`matrixgame/rq2_oab_*/{full,sink_window-sink1-window{8,16,32}}/clean-seed0`).
Then the LingBot prefix gates, `make_figures.py --only rq3_quality_a2`.
