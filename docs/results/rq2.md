# RQ2 results and run log

Cache budget vs memory/FPS vs revisit consistency. Short conclusions live in `docs/design.md`
Status; this file holds methods, numbers, job IDs and caveats. Newest entries last.

## Workloads (2026-10-25)

- Builders `loop` and `out_and_back` (`wmh/workloads/builders.py`), revisit pairs from poses.
  `configs/workloads/rq2_revisit.yaml`: 5 first-person cases that turn while moving
  (83, 103, 141, 151, 168), out-and-back legs of 20 then 100 chunks = 241 chunks, gaps 2..240,
  ~200-375 pairs each. `rq2_loops.yaml`: 20 closed-path first-person cases (4 each: turn,
  forward/back, strafe, pitch; plus squares 72, 179), cycled to 61 chunks (3 laps), gaps 2..60.
  A workload config with `base_cases: [..]` and `{case}` in its name expands to one workload per
  case (`config.expand_workload_config`); experiments name the expanded workloads.
- Third-person cases are excluded from RQ2 until orbit camera paths exist.

## LingBot sweep (B200)

- `rq2_sweep.yaml` lists the 25 workloads: 175 LingBot runs (7 policies x 25), estimated at ~18
  B200 GPU-hours (`window: 32` holds ~33 chunks ≈ 114 GiB KV, just under where `full` OOMs).
  For LingBot, `native` = `full`; both OOM at chunk 38.
- End-to-end check (job 21933280): `rq2_loop_5`, window 8 ran all 61 chunks at 3.53 s/chunk,
  KV 34.5 GiB, peak 78.3 GiB (same as the smoke run), 61 keyframes. Each chunk's last latent
  is conditioned on exactly its end pose (frame 12c+8), so pairs compare the intended frames.
- Sweep done (array job 21936572, 2026-10-25 01:33-05:05): all 175 runs DONE, 21.8 B200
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
  whole session.

## Scorers

- Revisit LPIPS (`eval/revisit.py`): AlexNet LPIPS per pair on the saved last frames, skipping
  pairs past an OOM. All 175 runs took 7 min on a B200 (job 21954250); the login-node CPU is
  ~2.5 s/pair, so score on a GPU.
- Camera scorer (`wmh/eval/camera.py`, `evaluate.py --scorers camera`, rotation-only runs only).
  For a camera that only rotates, consecutive frames are related by H = K R K^-1, so each frame
  step's rotation comes from SIFT matches + RANSAC with the commanded intrinsics (f = 416,
  90 deg HFOV), chained to every frame's orientation relative to frame 0. `eval.json["camera"]`
  stores per-frame measured yaw/pitch, the commanded camera at each chunk end, and each revisit
  pair's actual angular offset; `load_camera()` in `analysis/load.py` reads it.
  Validation (`tests/test_camera_track.py`; one-off scripts in `/scratch/fjy3ws/wmh-camtrack/`):
  synthetic renders with known rotation within 0.3 deg/frame; a replayed 453-frame LingBot path
  (150 deg of yaw swing) max error 0.08 deg; focal length 20% off -> angles ~1.5% off.
  Scored: the 63 rotation-only `rq2_sweep` runs (9 turn/pitch loops x 7 policies; job 21957552).
  Translation loops still need a pose estimator.

## Results, LingBot, B200 (2026-10-25; `figures/rq2/`, `summary.csv`)

- `analysis/rq2_pareto.py`: `<model>_<gpu>_gap.png` (LPIPS vs revisit gap per policy, loop and
  out-and-back panels, dot at gap = window), `_pareto.png` (LPIPS vs peak memory and vs fps) and
  `_camera.png`. LPIPS there is over *matched* pairs (those every policy reached; `full` stops at
  chunk 38), averaged per scene then across scenes. `load_revisit()` gives one row per pair.
- **Revisit LPIPS does not see the cache.** On matched pairs every window is within 0.017 (loops,
  1020 pairs) / 0.010 (out-and-back, 141 pairs) of `full`, at a level of ~0.57-0.60. All policies
  rise together with gap (~0.38 at gap 2 -> ~0.68 at gap 60), including gaps still inside the
  window. Systems side spans 58 -> 154 GiB peak and 5.2 -> 1.5 fps for the same LPIPS.
- Camera following (63 rotation-only runs):
  - LingBot doesn't follow the commanded camera. Yaw: right turns run at ~1.3x the command, left
    at ~0.85x, in whichever order (case 88 starts right), so heading drifts right every lap. Pitch:
    the first leg runs at 0.3-0.6x. Not our conversion: the conditioning is framewise relative
    poses, mirror-symmetric for left/right, and the first leg turns the right way.
  - More cache, worse following: median camera error 25 deg with window 2 vs 40-50 deg with
    window 4-32; `full` 32 deg, but only up to its OOM at chunk 38.
  - Only 4-8% of nominal revisit pairs are actually aligned (views within 5 deg, `ALIGNED_DEG`).
    On aligned pairs LPIPS is ~0.42-0.49 with no cache benefit (window 2: 0.44, `full`: 0.45),
    and it still climbs with gap while feature matching drops to 0% by gap 20: the model redraws
    the place differently even when the camera does come back. The `_camera.png` panels and
    `summary.csv` columns `camera_err_*`, `aligned_frac`, `pairs_aligned`, `lpips_aligned` give this.
  - Angles scale with the assumed focal length (asymmetry and policy ordering don't).
  - Don't claim "small history recovers full-history consistency" from nominal-pose LPIPS.

## Left/right bias: model or scene? (2026-10-25)

`configs/experiments/cam_bias.yaml`, job 21957434, camera-scored by job 21963642;
`figures/cam_bias/`. New `turn_swing` builder (turn 72 deg one way over 10 chunks, then back,
2 laps = 41 chunks), a `mirror: true` workload option (flip the start image, mirror the actions;
`mirror_action`), and `grid:` expansion in workload configs (`configs/workloads/cam_swing.yaml`).
16 runs: scenes 5, 88 x left/right first x original/mirrored x seeds 0, 1, window 8.
`analysis/camera_bias.py` splits each run into constant-direction legs; gain = generated /
commanded yaw change. Mean gain (8 legs each):

| scene | image | left | right |
|-------|-------|------|-------|
| 5 | original | 0.86 | 1.34 |
| 5 | mirrored | 0.79 | 1.34 |
| 88 | original | 0.88 | 1.31 |
| 88 | mirrored | 0.91 | 1.26 |

Right stays above left after mirroring, so **the bias is in LingBot, not in the scene layout**.
Not yet checked on upstream's own example (`lingbot-world` demo poses).
