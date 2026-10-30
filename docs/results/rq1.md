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
