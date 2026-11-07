# RQ1 results and run log

How KV bytes, memory, attention time and FPS grow with session length. Short conclusions live in
`docs/design.md` Status; this file holds the numbers, job IDs and caveats. Newest entries last.

## Parity and upstream demo (LingBot, B200, 2026-10-24)

- Upstream demo (ex03, 81 frames, seed 42, 1 GPU): 33 s generation,
  `runs/upstream/lingbot/demo_ex03_81f_seed42_b200.mp4` (81×464×832, 16 fps).
- `tests/test_parity.py` passes bit-exact (latent and pixel max|diff| = 0) for full cache
  and sink1_window2. Full cache: 7 chunks, 1.67 → 3.31 s/chunk, KV 3.5 → 24.2 GiB
  (+3.46 GiB/chunk); window: flat at 2.31 s/chunk, 13.8 GiB after chunk 3.
- Still bit-exact after the `_wmh_attention` change (2026-10-25).

## Parity (Matrix-Game 2.0, B200, 2026-10-29)

- `tests/test_parity_matrixgame.py` passes bit-exact (latent and pixel max|diff| = 0), job 22179407,
  6.6 min: upstream inference.py's `generate_videos` (universal demo image 0000, seed 42, its seeded
  random benchmark actions, 150 latent frames = 50 chunks, 597 frames) vs the adapter replaying those
  actions, for `native` and for `sink_window` sink 0 / window 2 vs upstream widened to 9 latent frames.
  Videos in `runs/parity/matrixgame/`.
- Adapter timings from that test (not a `clean` run, so indicative only): ~310 ms/chunk of 12 frames
  (~39 fps), of which denoise (3 forwards) ~183 ms, cache update ~61 ms, VAE decode ~64 ms. Chunk 0
  excludes the decoder's max-autotune compile, which ran during the upstream run first.
- KV: 619 MiB/chunk (self-attn 464, mouse 155, keyboard 0.2). Native is flat at 1238 MiB (2 chunks)
  from chunk 1, window 2 is flat at 1857 MiB from chunk 2. Compared with LingBot's 3.46 GiB/chunk,
  Matrix-Game's per-chunk KV is ~5.7x smaller.

## Smoke run (B200, 2026-10-24)

`configs/experiments/smoke.yaml` (`run.py`, canonical actions, 100 chunks, clean):
`full` OOMs at chunk 38 (KV 131.2 GiB before it; non-KV peak a constant ~43.9 GiB), recorded
in `status.json` as designed; `sink_window` (sink 1, window 8) then runs all 100 chunks in the
same process, flat at 3.53 s/chunk (3.4 fps), KV 34.5 GiB, peak 78.4 GiB. `full` time grows
~0.2 s/chunk to chunk 30, then jumps (10.5 s at 35, 13.0 s at 37) as reserved memory nears
capacity: treat the last few chunks before an OOM as allocator effects, not attention cost.

Recorded with `move_step` 0.05; it is now 0.3 for LingBot, so canonical workloads move 6x faster
than in these results.

## RQ1 scaling, LingBot, clean + instrumented (B200)

`rq1_case_a_x300` = WBench case 72 repeated to 300 chunks. `native` and `full` both OOM at
chunk 38 (LingBot's native cache is unbounded, so they are the same run).

Instrumented `native` (2026-10-25, job 21929666): also OOMs at chunk 38; per-chunk time
matches the clean run to ~1%. Attention kernel time grows linearly, ~200 ms per cached chunk
(4:1 denoise:cache_update), and is >50% of chunk time from chunk 7, peaking at 79% at chunk 29.
The share drops after chunk 32 because `kv_alloc` jumps (0.7 → 3.4 s) as memory nears capacity,
not because attention slows. Instrumented `full` (index 3) not run: same run as `native` for LingBot.

## Figures

- `figures/rq1/` (LingBot, B200, 2026-10-24). `native` and `full` overlap, so timing repeats to
  within a few percent across two identical runs.
- `figures/rq1/<model>_<gpu>_attention.png` (2026-10-25) from instrumented runs, one row per
  policy: stacked chunk time (attention kernel / `kv_alloc` / everything else) and attention share.
  `summary.csv` gains `attn_ms_per_chunk`, `attn_share_first/peak/peak_chunk`,
  `attn_over_half_from_chunk`, `attn_cache_update_frac` (blank for clean runs). `load_traces`
  flattens `extra.attn_phase_ms` into `t_attn_<phase>_ms`.
- 2026-11-07: the stacked chunk-time plot adds whichever of `kv_alloc` / `retrieve` a model records as its own
  layer, the x label takes frames per chunk from the data, and `summary.csv` gains `retrieve_ms_per_chunk`,
  `retrieve_ms_last` (HY-World).

## RQ1 scaling, Matrix-Game 2.0, clean + instrumented (B200, 2026-10-30)

`rq1_case_a_x300`, seed 0, 12 frames per chunk, 12 fps output. `native`: job 22179818 (indices 0-1, 2026-10-29).
`full`: job 22199364 (indices 2-3, node udc-ba11-7), rerun with `--force` after the adapter fix below; parity still
bit-exact (`tests/test_parity_matrixgame.py`, same job, 2 passed). `figures/rq1/matrixgame_NVIDIA_B200*.png`,
rows in `figures/rq1/summary.csv`.

| Policy | Chunks | KV | Peak mem | Clean time per chunk | Attention kernel share |
|--------|--------|----|----------|----------------------|------------------------|
| `native` | 300 (complete) | flat 1.21 GiB | 12.7-13.7 GiB | flat, median 311 ms (38.6 fps) | flat ~15.5% |
| `full` | OOM at chunk 273 | 0.604 GiB/chunk, 165.0 GiB before OOM | 176.5 GiB at chunk 272 | +15.6 ms per cached chunk (chunks 10-229) | >50% from chunk 15, peak 87% at chunk 235 |

- `full` throughput (clean): 31.4 fps at chunk 2, 11.8 at 50 (first below the 12 fps output rate), 6.5 at
  100, 3.6 at 200. Attention grows ~14.3 ms per cached chunk, 3:1 denoise:cache_update.
- The attention share covers self-attention only (`_wmh_attention`), not the action module, so it
  understates total attention.
- **Near capacity (from about chunk 237):** chunk time runs >20% above the linear fit and `kv_alloc` jumps
  (~70 ms at chunk 220, 0.9 s at 240, 2-3 s by 270), so attention share falls to 50%. Allocator effects, as with
  LingBot. `latency_ms_per_chunk` in `summary.csv` (19.8) includes these chunks: `NEAR_OOM` only drops the last
  5, too few for this run. Use 15.6.
- Against LingBot on `native`/`full` (same GPU, same workload): OOM at 273 vs 38 chunks; KV per chunk
  5.7x smaller; attention per cached chunk ~14x smaller (14.3 vs ~200 ms). LingBot's native cache is
  unbounded, Matrix-Game's is not.
- **Adapter fix: the first `full` runs (job 22179818, indices 2-3) OOMed at chunk 224; those results were
  overwritten.** `_KVCache.reserve()` replaced the stream buffers while the action module's dicts still referenced
  the old ones until `_point_action_caches`, so an old copy of the mouse/keyboard cache was alive during each grow:
  peak minus KV grew ~155 MiB per cached chunk (= the mouse K/V per chunk) to 40.7 GiB. `step()` now clears
  those references first, and peak minus KV is flat at 11.49 GiB through chunk 272, within 2 chunks of the 275 estimated
  from (178.3 - 11.5) / 0.604. `native` wasn't rerun: its buffers stop growing after the first chunks.
  Diagnosed by probe job 22198539 (100 `full` chunks, no runs written).
- Early `full` chunks are ~75 ms slower than in the first runs, in both modes (median of chunks 2-6: 383 clean, 403
  instrumented vs ~310-320), and match again by chunk 50 (~1015 ms). Different node; cause not checked.
- Clean vs instrumented: `full` differs by a median 0.7% per chunk; `native` medians are 311 vs 321 ms (3%).
- **Cold-compile outliers in `native` clean.** It ran first with no VAE autotune cache: chunks 0-1 took
  159 s and 102 s (the other runs: 4.5-5.9 s and ~2.4 s). The `rq1` figure entry now sets `warmup: 2`, so
  `figures/rq1/` and `summary.csv` leave out chunks 0-1 for all models (LingBot's slopes and first-chunk
  latency shift slightly). Chunk 239 of the same run is a one-off 976 ms, at the same chunk its allocated
  memory drops by ~1 GiB; cause not checked.

## Parity (HY-World 1.5, B200, 2026-11-07)

- `tests/test_parity_hyworld.py` passes bit-exact (latent and pixel max|diff| = 0), job 22631155,
  9 min: upstream `hyvideo/generate.py` `generate_video` with run.sh's distilled settings (ar, 4
  steps, 480x832, `assets/img/test.png` + run.sh prompt, seed 1) on the pose string
  `w-15, right-16, left-16, s-16, a-16, d-16, up-8, down-8, left-16` (128 latents = 32 chunks, 509
  frames) vs the adapter replaying it via `meta.pose`. Videos in `runs/parity/hyworld/`. Also passes:
  canonical actions -> poses equal WBench's `navigation_to_poses` (4 latents per action).
  (Job 22568687 failed on a test bug: wrong `video_length`, so upstream rejected it before generating.)
- Retrieval is exercised: e.g. chunk 12 attends to chunks [0, 3, 9, 10, 11], chunk 28 to [0, 17, 25, 26, 27].
- Adapter timings from that test (instrumented-style phase timing, so indicative only): chunk 0 1.8 s
  (no context); from chunk 5 on ~7.9-8.0 s per 16-frame chunk (~2 fps): context rebuild (`cache_update`,
  one forward over 20 latent frames) ~3.28 s, denoise (4 forwards over 4 frames attending to text + 20
  context frames) ~3.98 s, VAE decode ~0.57 s, retrieval 29 ms at chunk 8 -> 171 ms at chunk 28
  (~7 ms per chunk of history). Upstream's real-time claims use sequence parallelism over 8 GPUs,
  SageAttention and fp8 GEMMs, all off here (run.sh defaults on one GPU).
- KV: 5.14 GiB per chunk (1.29 GiB per latent frame: RoPE + ProPE copies of K and V, 54 layers);
  grows 5.14 -> 20.6 GiB over chunks 1-4, then flat at 25.7 GiB (5 chunks = 20 latent frames).
  Text K/V (computed once per session, excluded from `kv_bytes`): 360 MiB.

## RQ1 scaling, HY-World 1.5, clean + instrumented (B200, 2026-11-07)

`rq1_case_a_x300`, seed 0, `native` only (retrieval memory), 16 frames per chunk (13 for chunk 0), 24 fps output.
Job 22632248 (index 0 clean, 1 instrumented; node udc-ba11-27, ~46 min each). Both complete, 300 chunks.
`figures/rq1/hyworld_NVIDIA_B200*.png`, rows in `figures/rq1/summary.csv`.

| Policy | Chunks | KV | Peak mem | Clean time per chunk | Attention kernel share |
|--------|--------|----|----------|----------------------|------------------------|
| `native` | 300 (complete) | 5.14 GiB/chunk to chunk 5, then flat 25.7 GiB | flat 81.2 GiB from chunk 6 | 8.01 s at chunks 5-15 (2.0 fps), +7.5 ms per chunk to 10.08 s at chunk 299 (1.59 fps) | peak 55% at chunk 7, >50% from chunk 4, falls to 43% at chunk 299 |

- **Memory is bounded; time is not.** The context is always chunk 0 + 3 most recent + 1 retrieved (20 latent frames),
  so KV, peak memory and attention time (4.37 s per chunk, flat) stop growing at chunk 5. Chunk time still grows
  linearly, and all of the growth is context retrieval: `retrieve` grows 7.6 ms per chunk (53 ms at chunk 10, 0.71 s at
  100, 2.24 s at 299 = 22% of the chunk), and chunk time minus `retrieve` is flat (7.85 s, slope -0.05 ms/chunk).
  Upstream's `select_aligned_memory_frames` scores every past chunk (2 frames x 4 query frames FOV overlaps over 50k
  Monte-Carlo points each), so its cost is linear in session length, with no cap. Extrapolated, retrieval would equal
  the 7.85 s of model work at ~1,030 chunks (~11.5 min of 24 fps video).
- Phase medians, chunks 10-299 (instrumented): context rebuild (`cache_update`, one forward over the 20 context frames)
  3.29 s, denoise (4 steps over 4 frames) 3.99 s, VAE decode 0.57 s. Attention is 2.18 s in each of `cache_update`
  and `denoise` (`attn_cache_update_frac` 0.50). Without retrieval, attention is 56% of the remaining time.
- Peak minus KV is 55.5 GiB: 26.5 GiB resident (DiT weights, text K/V, VAE, conditioning) + 25.7 GiB because the old
  cache stays referenced while the new one is rebuilt (as upstream) + ~3 GiB activations. So the rebuild doubles the
  KV footprint at peak.
- Clean vs instrumented: median per-chunk difference 0.4%. Clean runs don't record phases, so the retrieval slope
  comes from the instrumented run; the clean chunk-time slope (7.5 ms/chunk) matches it.
- Against the other models (same GPU, workload): HY-World never OOMs, like Matrix-Game `native`, but runs at ~19x lower fps
  (2.0 vs 38.6 fps at the start), its KV is 21x larger (25.7 vs 1.21 GiB), and it is the only one whose time grows
  under its native policy. LingBot `native` OOMs at chunk 38.
