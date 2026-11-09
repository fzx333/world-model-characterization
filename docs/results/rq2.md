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
  Since 2026-11-04 the same scorer also writes `revisit_control` and `frame_change`. Since 2026-11-05
  the control is phase-matched: for each pair (a, b), the 4 same-gap pairs (c, c + b - a) nearest in
  time (|c - a| <= 8 chunks, earlier first on ties) that are neither revisits nor near the same place
  (end poses < 1 unit and < 10 deg apart); none where no candidate exists (lap-multiple gaps in the
  loops, 46% of loop pairs; 10% of oab pairs). From 2026-11-04 to 11-05 it was 4 random same-gap
  non-revisit pairs from anywhere in the run (see the two sections at the end). The scorer also writes `frame_change`
  (LPIPS and mean |pixel difference| 0-255 between consecutive chunk-end frames). That is ~5x the
  LPIPS calls: both models' 350 runs took ~3.5 B200-hours with `--jobs 6-8` (CPU-bound on PNG
  decoding), so give the job 4 h. `load_revisit()` has `lpips_control`; `load_frame_change()`
  gives one row per chunk.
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

By leg (2026-10-28, from `figures/cam_bias/legs.csv`; 8 legs per cell, both scenes and images):
the first turn is followed symmetrically and close to as commanded; the bias appears after it.

| leg | left | right |
|-----|------|-------|
| 1 | 1.05 | 1.10 |
| 2 | 0.79 | 1.29 |
| 3 | 0.78 | 1.43 |
| 4 | 0.82 | 1.43 |

Checked on upstream's own camera paths below, and against the cache budget in
[Left/right bias vs KV cache budget](#leftright-bias-vs-kv-cache-budget-2026-10-28).

## Left/right bias on upstream's own camera paths (2026-10-28)

Question: is the bias an artifact of our side (canonical actions -> c2w in
`wmh/workloads/camera.py`, our intrinsics in `configs/models/lingbot.yaml`)? These runs skip
both: the adapter's `meta.camera_dir` path feeds the example's per-frame `poses.npy` and
`intrinsics.npy` to the model as upstream does, with the example's image and prompt.

Setup: `configs/workloads/upstream_cam.yaml` (`upstream_camera` builder, `base_example:`),
`configs/experiments/cam_bias_upstream.yaml`; `figures/cam_bias_upstream/`.
- Examples 03, 04 (the ones upstream's `run_fast.sh` runs with the Fast checkpoint; 22 and
  44 chunks) and 01 (base-model example, 47 chunks), each original + mirrored, seeds 0, 1,
  `sink_window` sink 1 window 8 (as `cam_bias`). 12 runs.
- **Rotation-only**: translation is dropped (`camera_rotation_only`), because the camera
  scorer recovers rotation from homographies and the examples translate a lot. So this
  tests upstream's rotations, intrinsics, image and prompt, not its full trajectory; the
  03/04 prompts describe forward motion the camera no longer makes.
- Mirror: poses conjugated by diag(-1, 1, 1) (`camera_mirror`) with the flipped image.
- Commanded camera per chunk = the example's pose at the chunk's last frame (`workload.poses`,
  frames 8, 20, 32, ...), not integrated from actions.
- Legs under 10 deg of commanded yaw are dropped (`MIN_LEG_DEG`); `summary.csv` also has a
  pooled gain (total generated / total commanded yaw per direction).
- Commanded yaw, right / left (deg): 01 73 / 350, 03 286 / 113, 04 107 / 138 (swapped when mirrored).
- Caveats: 01's fx zooms ~6% over the session, scorer uses the mean K (~1.5% gain error per
  20% focal error, see `wmh/eval/camera.py`). Skipped 00/05 (pitch to +-88 deg) and 02 (23 deg roll).

Jobs: parity re-check 22107660 (passed: adapter now loads `camera_dir` via `load_camera_dir`),
runs 22107661 (array 0-11), camera-scored on the login node (`evaluate.py --scorers camera`).

**Result: the cam_swing bias does not reproduce. On upstream's paths LingBot under-turns in
both directions, and which direction looks stronger flips with the mirror, so it follows the
path, not left vs right.**

Tracking quality decides what can be read (failed frame steps count as no rotation, so they
bias gains down):

| example | failed steps | median inliers | usable? |
|---------|--------------|----------------|---------|
| 01 | 87-145 / 560 (16-26%) | 126-229 | no |
| 03 | 76-105 / 260 (29-40%) | 98-229 | no |
| 04 | 41-54 / 524 (8-10%) | 1157-1648 | yes, with care |

(cam_swing: 0 failed steps, ~520-560 inliers.) In 01 and 03 the model does not hold a fixed
viewpoint: 01 drifts around Stonehenge as its prompt says ("a slow panoramic sweep around"),
03 morphs (mountains and a rocky foreground appear) and moves toward the tree, so the
rotation-only homography fails. Visually, 03 hardly turns: ~90 deg commanded by frame 80,
the tree is still centred. Its gains (0.1-0.2) are qualitatively right, numerically unreliable.

Example 04, pooled gain (generated / commanded yaw) by leg position, 2 seeds:

| legs | image | direction | commanded | gain |
|------|-------|-----------|-----------|------|
| first | original | left | -135 deg | 0.72 |
| first | mirrored | right | 135 deg | 0.65 |
| later | original | right | 196 deg | 0.20 |
| later | original | left | -79 deg | 0.03 |
| later | mirrored | left | -196 deg | 0.21 |
| later | mirrored | right | 79 deg | 0.05 |

The first big turn (~68 deg over 8 chunks) is followed at ~0.7x either way; later turns
barely register, and some legs turn the wrong way (gains down to -0.47). Mirroring swaps the
directions and the gains go with the leg, not the direction. Full per-leg table:
`figures/cam_bias_upstream/legs.csv`, `summary.csv`.

Reading: cam_swing (right 1.3x, left 0.85x, model-side per the mirror test) is a regime where
LingBot follows turns at all; on upstream's own rotations it mostly doesn't, so there is no
left/right signal to confirm or refute. Common to both: the first turn of a session is
followed about symmetrically (cam_swing 1.05 / 1.10, upstream 04 0.72 / 0.65); what comes
after goes wrong, asymmetric in cam_swing, ignored on upstream's paths. Whether that depends
on the KV cache contents (window 8 here) is untested. Caveats: rotation-only replay is off-distribution for
these prompts (03/04 describe forward motion); one usable example; the scorer cannot measure
sessions where the model translates. Testing upstream's full paths (with translation) needs a
general pose estimator (MegaSAM, already a TODO).

## Left/right bias vs KV cache budget (2026-10-28)

Question: the cam_swing bias starts at leg 2 (above). Does it depend on what the cache holds?
`configs/experiments/cam_bias_window.yaml`: the 8 `cam_bias` workloads x seeds 0, 1 x
`sink_window` sink 1, window 0/1/2/4/8/16/32 and `full` = 128 runs. Jobs 22118437-22118443,
22118449 (one per policy, B200, 26 min (window 0) to 76 min (`full`)); camera-scored by
22118450 (CPU). `figures/cam_bias_window/` (`_window.png`, `by_window.csv`, `legs.csv`).
- Legs are 10 chunks, so windows >= 16 hold the whole previous leg; window 0 keeps only the
  conditioning frames + chunk 0 (the still opening view).
- `full` OOMs as expected (13 runs after 39 chunks, 3 after 38): legs 1-3 whole, leg 4 cut to
  7-8 of 10 chunks (hollow markers in the figure).
- Window 8 reproduces `cam_bias` exactly (same gains to 2 decimals): runs are deterministic.

Mean gain (8 legs per cell: 2 scenes x 2 images x 2 seeds; at a given leg position each
direction comes only from the runs that started that way):

| window | leg 1 L / R | leg 2 L / R | leg 3 L / R | leg 4 L / R |
|--------|-------------|-------------|-------------|-------------|
| 0 † | 0.61 / 0.84 | 0.46 / 0.75 | 0.34 / 0.73 | 0.25 / 0.75 |
| 1 | 1.14 / 1.11 | 1.09 / 1.17 | 0.99 / 1.12 | 0.97 / 1.18 |
| 2 | 1.14 / 1.09 | 1.00 / 1.17 | 0.97 / 1.25 | 0.93 / 1.27 |
| 4 | 1.08 / 1.12 | 1.00 / 1.28 | 0.88 / 1.30 | 0.90 / 1.38 |
| 8 | 1.05 / 1.10 | 0.79 / 1.29 | 0.78 / 1.43 | 0.82 / 1.43 |
| 16 | 1.05 / 1.10 | 0.78 / 1.42 | 0.76 / 1.53 | 0.69 / 1.61 |
| 32 | 1.05 / 1.10 | 0.78 / 1.44 | 0.72 / 1.40 | 0.64 / 1.45 |
| full | 1.04 / 1.10 | 0.80 / 1.40 | 0.72 / 1.38 | 0.62 / 1.43 (short) |

**Result: the bias depends on the cache.** With 1-2 chunks of history LingBot follows every
leg within ~0.2 of the command, nearly symmetric; the right-minus-left gap grows with the window
and saturates once the window holds a whole leg (legs 2-4 mean gap: w1 0.14, w2 0.26, w4 0.39,
w8 0.59, w16 0.78, w32 0.71, full 0.69). It grows on both sides: right overshoots more and left
undershoots more. Leg 1 stays symmetric at every window >= 1 (gap <= 0.06). The trend holds in
each scene x image cell (gap at w1 0.05-0.24 vs w16 0.70-0.85, right > left in mirrored images
too) and in both seeds. So the asymmetry grows with the cache budget and is not a fixed
left/right miscalibration; but it does not need the previous turn in cache (still pauses
longer than the window don't reset it, [below](#does-a-still-pause-reset-the-bias-2026-10-28)),
so the cached turns are not the whole mechanism. Less cache also means better
camera following here, consistent with the rq2_sweep camera error (window 2 best).

† Window 0 is not comparable: with only the sink in cache, LingBot cuts the picture at almost
every chunk boundary (35-45 failed frame steps per run vs 0-1 at other windows; 581 of 647
failures are the first step of a chunk), and failed steps count as zero rotation. Gains from
within-chunk steps only (vs 11/12 of the command) run 0-0.07 above the table at windows >= 1,
same pattern. Within chunks, window 0 still under-turns (left 0.30-0.67, right 0.80-0.91), left
below right in both images. Since its cache never changes, window 0's drift from leg to leg can't come from cache
contents; a candidate is the growing positional distance to the sink chunk (original positions
are kept), untested.

Caveats: rotation-only in-place turns on two scenes; gains scale with the assumed focal length
(asymmetry and ordering don't). Did not test whether it is *which* turns are in the cache (e.g.
a cache holding only right turns) or simply how many chunks of history, nor sink 0.

## Does a still pause reset the bias? (2026-10-28)

Question: the right-left gap grows with how much of the previous leg the cache holds (above).
If LingBot's bias comes from the turns in its cache, a pause of still chunks longer than the
window between legs should evict the previous turn and bring legs 2-4 back to leg 1's symmetry.
`turn_swing(pause=N)` puts N still chunks between consecutive legs (`configs/workloads/cam_pause.yaml`,
41 + 3N chunks). `configs/experiments/cam_bias_pause.yaml`: the 8 cam_swing scene x first x
mirror combinations at pause 0 / 6 / 12 x `sink_window` sink 1, window 4 / 8 / 32 x seeds 0, 1
= 144 runs.
- Window 4: both pauses evict the previous turn. Window 8: pause 12 does, pause 6 doesn't.
  Window 32 (control): the previous turn stays in cache across either pause, so a reset there
  would point at time/position since the turn, not cache contents.
- Pause 0 repeats `cam_bias_window`: all 192 legs match it within 0.0015 gain (deterministic).
- `full` left out: it OOMs at chunk ~38, before leg 3 with any pause.

Jobs 22164851-22164856 (B200, one per window x seed), camera scoring 22164857 and figures
22164858 chained after them. (First submission 22127134-22127139 ran only the pause-0 runs:
the cam_pause workloads hadn't been built, `scripts/build_workloads.py cam_pause`.) Output: `figures/cam_bias_pause/` (`_pause.png`: right-left gap
by leg, one line per pause, one panel per window; `by_pause.csv`).

All 144 runs completed (window 4: 56 min, 8: 69 min, 32: 130 min per 16-run job); every leg
whole (10 chunks). One run tracks badly (cam_pause12_5_right_m1, window 32, seed 1: 80 failed
steps, leg 4 gain 0.16); dropping it moves no cell below by more than 0.01. During pauses the
generated camera drifts 1-2 deg per still chunk; leg gains don't include pause chunks.

Right-minus-left mean gain (8 legs per direction per cell; legs 2-4 pooled):

| window | leg 1, pause 0 / 6 / 12 | legs 2-4, pause 0 / 6 / 12 |
|--------|-------------------------|----------------------------|
| 4 | 0.04 / -0.06 / 0.13 | 0.39 / 0.29 / **0.48** |
| 8 | 0.05 / -0.02 / 0.15 | 0.59 / 0.48 / **0.35** |
| 32 | 0.06 / -0.02 / 0.15 | 0.71 / 0.46 / 0.39 |

Bold: pause longer than the window (the previous turn is evicted before the next leg starts).

**Result: a pause longer than the window does not reset the bias.** At window 4 a 12-chunk
pause (3x the window) leaves legs 2-4 at a 0.48 gap, no smaller than without a pause (0.39),
and far above leg 1. By leg (`_pause.png`), window 4 pauses do lower leg 2 (0.28 -> 0.10 / 0.18,
within the leg-1 noise below), but legs 3-4 climb back to or past no-pause (pause 12: 0.46,
0.80). Pauses do shrink the gap at windows 8 and 32, but as much at window 32,
where the previous turn stays in cache (0.71 -> 0.39), as at window 8 where pause 12 evicts it
(0.59 -> 0.35). So whatever shrinks it is time since the turn, not eviction. The same pattern
holds in both seeds and in 3 of the 4 scene x image cells at window 4 (scene 88 original:
0.29 / 0.53 / 0.72; scene 5 mirrored 0.48 / 0.42 / 0.49; scene 88 mirrored 0.40 / -0.01 /
0.36). Reading, with the window sweep above: the turns held in the cache are not the
whole story. Leg 2 differs from leg 1 even when the cache holds only still chunks, so the
bias also follows something that persists outside the cache window: the scene the camera now
looks at (model-generated, after a 72 deg turn), or the chunk's position (original RoPE
indices are kept, so the distance to the sink keeps growing; cf. the window-0 drift above).
Neither is tested yet.

Caveat: **sessions of different length get different noise at the same seed.** The adapter
draws the whole session's noise at once (`randn(16, lat_f, h, w)`, as upstream), so every
channel but the first shifts with the chunk count. Leg 1 has identical commands in every
pause variant yet its gap moves -0.06 to 0.15 and its frames differ from chunk 1 on. Read
differences across pause lengths of ~0.15 as noise; pause 0 vs pause 0 (same length) is
exact. This also applies to any earlier comparison across session lengths.

## Matrix-Game 2.0 sweep (B200, 2026-11-03)

`rq2_sweep.yaml --filter model=matrixgame`: 175 runs (7 policies x 25 workloads), array job 22423240
(2026-11-03 17:24-19:14, at most 16 tasks at once, ~4 got B200s; 5.6 GPU-hours, longest task 11 min,
17 GB), revisit LPIPS by 22423241, figures by 22423242. `figures/rq2/matrixgame_NVIDIA_B200_{gap,pareto}.png`,
rows in `summary.csv`. No `_camera.png`: the camera scorer needs `intrinsics` in the model config and
Matrix-Game's commanded rotation isn't in degrees (sign-based mouse, `cam_value` 0.1), so it was not run.

- **All 175 runs complete, no OOM.** `full` on the 241-chunk out-and-back ends at KV 145.7 GiB, peak
  157.1 GiB, 4.6 s for the last chunk (RQ1 OOMs at 273). So unlike LingBot, every policy reaches every
  pair: 2824 loop and 1488 out-and-back pairs, all matched.
- `native` = sink 0 + 1 previous chunk (KV 1.21 GiB). Window 32 and `full` have the same medians on loops:
  61 chunks, so `full`'s median chunk also holds ~32 chunks.

Medians, chunks >= 2; LPIPS over matched pairs, mean per scene then across scenes:

| policy | s/chunk | fps | KV GiB | peak GiB | LPIPS loops | LPIPS out-and-back |
|--------|---------|-----|--------|----------|-------------|--------------------|
| native | 0.31 | 38.6 | 1.2 | 12.5-13.7 | 0.626 | 0.600 |
| window 2 | 0.31 | 38.6 | 2.4 | 13.7-13.9 | 0.584 | 0.622 |
| window 4 | 0.32 | 37.0 | 3.6 | 15.0-15.1 | 0.557 | 0.573 |
| window 8 | 0.38 | 31.6 | 6.0 | 17.4-17.5 | 0.517 | 0.421 |
| window 16 | 0.51 | 23.7 | 10.9 | 22.2-22.3 | 0.527 | 0.408 |
| window 32 | 0.71-0.76 | 15.8-17.0 | 19.3-20.6 | 30.7-32.0 | 0.445 | 0.434 |
| full | 0.71 (loops) / 2.11 (oab) | 17.0 / 5.7 | 19.3 / 73.7 | 30.7 / 85.2 | 0.409 | 0.397 |

- **Unlike LingBot, revisit LPIPS falls with the cache budget**: by 0.22 from `native` to `full` on loops,
  0.20 on out-and-back, which levels off from window 8 (0.42) at 1/5 of `full`'s peak memory and 5.6x its
  fps. Pairs whose first chunk is still in cache score much lower than evicted ones (`lpips_first_cached`
  vs `_evicted` in `summary.csv`, e.g. window 8 oab 0.24 vs 0.46). Loops: window 16 is no better than
  window 8 (worse in 11 of 20 scenes); strafe and squares gain most (`full` 0.30 / 0.37 vs `native`
  0.67 / 0.73), turns least (0.51 vs 0.62).
- Out-and-back dip at gaps ~44-70 (`_gap.png`): 70 of that bin's 112 pairs are mirrored around the second
  turnaround (first + revisit = 280), which windows >= 8 keep low (all such pairs: 0.26-0.35; windows 2/4/native
  0.57-0.66), while the neighbouring 33-43 bin is mostly pairs across legs (`full` 0.53). A change in which
  pairs fall in the bin, not a property of the gap.
- **But a still video scores well too, and Matrix-Game nearly stops changing with more cache.** Mean
  |frame difference| between consecutive chunk-end frames (0-255), out-and-back chunks 41-240: `native`
  7-51, window 8 3-14, `full` 2-18; `full` after chunk 100: 2-7 in four scenes, 7-13 in scene 141. Control: each revisit pair against a same-gap pair from the same run that is not a revisit
  (pixel MAE on the 160x88 keyframes, ~11k loop + ~10k oab pairs, one random control each; script
  not committed). Revisit / control MAE:

  | | native | w2 | w4 | w8 | w16 | w32 | full |
  |---|---|---|---|---|---|---|---|
  | loops | 0.92 | 0.92 | 0.93 | 0.98 | 0.99 | 0.96 | 0.96 |
  | out-and-back | 0.93 | 0.92 | 0.93 | 1.00 | 1.02 | 1.02 | 1.03 |

  Revisits are no closer than any two frames the same distance apart, at every budget. **So the LPIPS
  gain from more cache is the video changing less, not the model recognising places it has seen;** if
  anything the small windows show the small revisit-specific advantage (0.92). This is pixel MAE, not
  LPIPS; the LPIPS version (2026-11-04, below) agrees.
- Caveats: revisit pairs come from nominal canonical poses; Matrix-Game turns at a fixed rate per frame
  whatever the commanded magnitude, so turn and square paths may not close where the poses say
  (strafe/forward and straight out-and-back legs are unaffected by magnitude). Camera following not
  measured. One seed.

## Same-gap revisit control, LingBot + Matrix-Game (B200, 2026-11-04)

Rescored all 350 `rq2_sweep` runs with the `revisit` scorer's same-gap control and frame change
(job 22458849 hit its 3 h limit after 327 runs, 22473174 did the last 23; figures by 22473175. A duplicate
pair, 22473154 + 22473155, rescored the same 23 runs in parallel with identical, seeded results; the committed
figures are from 22473155.)
`summary.csv` columns: `revisit_minus_control` (mean per scene, then across scenes, over every pair
of the run with a control; < 0 = revisits closer than other frame pairs that far apart),
`lpips_controlled` / `lpips_control` (the two terms), `pairs_controlled`, and `frame_change_lpips` /
`_mae` (over chunks every policy reached, like `lpips_matched`; for LingBot that is chunks < 38).
`_gap.png` draws each policy's control as a dotted line, with revisit minus control in a second row.

Revisit minus control is taken over all pairs with a control, not matched pairs: a run's controls
come from its own chunks, so LingBot `full` (OOM at 38) has only early-session controls. Restricting
window 32's revisits to `full`'s horizon while its controls span 241 chunks gave 0.559 vs `full`'s
0.605 for identical frames, an artefact of where the controls came from.

| | native | w2 | w4 | w8 | w16 | w32 | full |
|---|---|---|---|---|---|---|---|
| LingBot loops: revisit - control | -0.043 | -0.030 | -0.028 | -0.025 | -0.035 | -0.036 | -0.042 |
| LingBot oab | -0.037 | -0.016 | -0.019 | -0.019 | -0.012 | -0.008 | -0.037 |
| LingBot loops: frame change LPIPS / MAE | 0.45 / 41 | 0.45 / 44 | 0.46 / 44 | 0.46 / 43 | 0.46 / 42 | 0.45 / 41 | 0.45 / 41 |
| LingBot oab | 0.42 / 32 | 0.44 / 35 | 0.45 / 34 | 0.44 / 34 | 0.43 / 32 | 0.42 / 32 | 0.42 / 32 |
| Matrix-Game loops: revisit - control | -0.041 | -0.039 | -0.022 | -0.006 | +0.001 | -0.002 | 0.000 |
| Matrix-Game oab | -0.034 | -0.036 | -0.018 | +0.026 | +0.022 | +0.007 | +0.031 |
| Matrix-Game loops: frame change LPIPS / MAE | 0.36 / 30 | 0.38 / 32 | 0.34 / 31 | 0.21 / 18 | 0.18 / 15 | 0.19 / 16 | 0.20 / 16 |
| Matrix-Game oab | 0.39 / 29 | 0.40 / 29 | 0.34 / 26 | 0.10 / 9.5 | 0.05 / 8.2 | 0.05 / 8.1 | 0.06 / 8.1 |

- **The LPIPS control agrees with the pixel-MAE one (previous section).** Matrix-Game loops: revisit /
  control LPIPS 0.94 (native, w2) -> 1.00 (w16, w32, full), MAE gave 0.92 -> 0.96-0.99; with windows >= 8
  revisits are no closer than any same-gap pair (12 of 20 scenes below zero for w8, 5 for `full`).
  Matrix-Game's revisit LPIPS gain from cache (0.63 -> 0.41 matched, loops) matches its frame change
  falling from 0.36-0.38 to 0.18-0.21 LPIPS per chunk (oab: 0.39 -> 0.05-0.10): the video changes
  less, it doesn't recognise places.
- **Both models show a small revisit advantage, and it is a short-gap effect that doesn't depend on
  the cache.** On the gap plot, revisit minus control is about -0.10 to -0.15 at gaps 2-4 and reaches
  0 by gap ~16, for every LingBot policy alike and for Matrix-Game's small windows (native, 2, 4).
  For LingBot window 2 it is the same at gap 8 (first view evicted) as for `full` (cached); per pair,
  it is -0.15 / -0.11 where the first view is cached (window 2 / 4, loops; these are gaps <= window)
  and -0.02 where evicted. Coming back to the same pose a few chunks later gives a closer frame than
  moving on, cache or not. LingBot's -0.03 is below zero in 18-20 of 20 loop scenes for every policy,
  its frame change doesn't move with the budget (0.42-0.46), and neither does its matched LPIPS.
- **Matrix-Game oab with windows >= 8 is a session-phase artefact, not revisits being worse.**
  Controls are drawn from anywhere in the run; Matrix-Game changes fast early (the 20-chunk legs) and
  is nearly still after chunk ~100, and oab revisit pairs sit at fixed places in the session. Mean
  frame change over the revisit's own chunk span vs over its controls' spans (windows >= 8): gaps
  8-47 0.115 vs 0.059 (revisit - control +0.19), gaps >= 48 0.047 vs 0.058 (-0.09). Keeping only pairs
  whose controls change about as fast (|difference| < 0.02 LPIPS/chunk, 3578 pairs) gives -0.028,
  vs +0.024 over all; small windows -0.021 (all: -0.035). Elsewhere the same filter moves the
  pooled number by <= 0.015 (LingBot -0.014 to -0.021; Matrix-Game loops windows >= 8 -0.001).
  Analysis script not committed (`frame_change` + `revisit_control` keys are enough to redo it).
- So on revisits, neither model gains anything from more cache beyond what the change rate
  explains. The remaining revisit-specific advantage (~-0.02 to -0.03 phase-matched) is the same
  for small and large budgets.
- Caveats: one random draw of 4 controls per pair, so the per-gap-bin lines are noisy for small
  bins; ~43% of loop pairs (lap-multiple gaps) have no control, so the loop numbers are over gaps
  that aren't lap multiples. Phase is not matched in the scorer; a control drawn from chunks near the
  revisit (but not near the place) would remove the oab artefact without the post-hoc filter. (Done 2026-11-05, next section: it does.)

## Phase-matched revisit control (B200, 2026-11-05)

The random same-gap control (previous section) mixed session phases where the change rate drifts.
The `revisit` scorer now draws each pair's controls from near the revisit in time but not near the
same place (`wmh/eval/revisit.py` `control_pairs`): the 4 same-gap pairs (c, c + gap) with the
smallest |c - a| (<= 8 chunks), skipping revisit pairs and pairs whose two end poses are < 1 unit
(one chunk of forward travel) and < 10 deg apart. The nearest-in-time candidates are often
near-revisits themselves (61% in the pitch loops, where shift-1 pairs are 7.2 deg apart; 9-38% in oab),
so a time-only rule would bias the control low. Controls sit 1.7 chunks from their revisit on average in
the loops (max 4) and 2.7 in oab (max 8). Pairs with a control: loops 1523 of 2824 (random: 1595), oab
1343 of 1488 (1483). The cap matters only for oab: 4 -> 79%, 8 -> 90%, 16 -> 96% of pairs.

Rescored all 350 `rq2_sweep` runs, `evaluate.py --scorers revisit --force`, one job per model (22519773
LingBot 1:38 h, 22519774 Matrix-Game 2:08 h, 16 CPUs, `--jobs 8`); figures rebuilt on the login node.
Revisit LPIPS and frame change are unchanged (max difference 1.2e-7); every run's controls are exactly
what `control_pairs` gives for its keyframes. The random-control eval.json files and summary.csv are kept
in `/scratch/fjy3ws/wmh-evalbackup/`.

Phase matching works: mean |frame change over the revisit's span - over its controls' spans| drops from
0.017-0.064 LPIPS/chunk (random) to 0.003-0.013, below the 0.02 cut the post-hoc filter used
(Matrix-Game oab windows >= 8: 0.034-0.056 -> 0.003-0.007).

Revisit - control (`summary.csv` `revisit_minus_control`, mean per scene then across scenes):

| | native | w2 | w4 | w8 | w16 | w32 | full |
|---|---|---|---|---|---|---|---|
| LingBot loops, phase-matched | -0.037 | -0.025 | -0.022 | -0.020 | -0.029 | -0.029 | -0.036 |
| LingBot loops, random | -0.043 | -0.030 | -0.028 | -0.025 | -0.035 | -0.036 | -0.042 |
| LingBot oab, phase-matched | -0.021 | -0.016 | -0.016 | -0.021 | -0.015 | -0.014 | -0.021 |
| LingBot oab, random | -0.037 | -0.016 | -0.019 | -0.019 | -0.012 | -0.008 | -0.037 |
| Matrix-Game loops, phase-matched | -0.032 | -0.026 | -0.018 | -0.004 | +0.001 | -0.002 | -0.002 |
| Matrix-Game loops, random | -0.040 | -0.039 | -0.022 | -0.006 | 0.000 | -0.002 | 0.000 |
| Matrix-Game oab, phase-matched | -0.048 | -0.036 | -0.020 | -0.000 | -0.001 | -0.000 | +0.001 |
| Matrix-Game oab, random | -0.034 | -0.036 | -0.018 | +0.026 | +0.022 | +0.007 | +0.031 |

Matrix-Game oab, windows >= 8 pooled over pairs, by gap (revisit - control):

| | n | gaps 2-7 | 8-47 | >= 48 | all |
|---|---|---|---|---|---|
| random | 5932 | +0.022 | +0.191 | -0.094 | +0.024 |
| random, post-hoc filter (\|dFC\| < 0.02) | 3582 | +0.001 | +0.132 | -0.093 | -0.028 |
| phase-matched | 5372 | -0.003 | +0.006 | -0.002 | +0.000 |

- **The Matrix-Game oab artefact goes away without the filter.** Windows >= 8 go from +0.007..+0.031 to
  -0.001..+0.001, and every gap bin is within 0.01 of zero. The filter's -0.028 was not right either: it
  still left gaps 8-47 at +0.13 and gaps >= 48 at -0.09, and averaged them. Matching the mean change rate
  over the span doesn't make two pairs from different parts of the session comparable; drawing the
  control from (almost) the same span does.
- **So Matrix-Game with windows >= 8 has no revisit advantage at all, at any gap** (loops -0.004..+0.001,
  oab -0.001..+0.001), not the ~-0.03 the filter suggested. Its LPIPS gain from cache is all the video
  changing less (frame change 0.05-0.21 vs 0.34-0.40 LPIPS/chunk for windows <= 4, previous section).
- **The short-gap advantage survives where it was before, so the control is not blind.** Revisit -
  control at gaps 2-4: LingBot -0.11..-0.13 at every budget; Matrix-Game native/w2/w4 -0.10 (loops),
  -0.21 (oab); it reaches ~0 by gap 16. Matrix-Game windows >= 8: -0.004..-0.006 at gaps 2-4. The
  overall per-policy number for small windows barely changes (Matrix-Game -0.018..-0.048, LingBot
  -0.014..-0.037).
- LingBot moves by <= 0.016 (oab native/full -0.037 -> -0.021, 141 pairs each since both OOM at 38).
  Still no budget dependence: loops -0.020..-0.037, oab -0.014..-0.021.
- Caveat: a phase-matched control is a few chunks from its revisit, so its two frames are typically
  1-6 units or 10-30 deg apart (straight oab legs: 2s units at shift s), not across the scene as the
  random ones were. It asks "is the revisit closer than a pair a few chunks off the same place, at
  the same point in the session", which is the stricter question. A model with weak place memory
  would show a smaller negative number than with random controls; LingBot and small-window
  Matrix-Game show the short-gap effect is still visible at -0.1 to -0.2.

## HY-World 1.5 sweep: does retrieval memory give a revisit advantage? (B200, 2026-11-07)

`rq2_sweep.yaml --filter model=hyworld`: 25 runs (`native` only, retrieval memory), array job 22635221
(2026-11-07 16:29-19:32, at most 7 B200s at once; 5.8 GPU-hours, out-and-back 37 min, loops 9 min), revisit
scoring (phase-matched control + frame change) by 22635222 (16 min), figures by 22635223 and rebuilt on the
login node after adding `models_gap.png`. `figures/rq2/hyworld_NVIDIA_B200_{gap,pareto}.png`,
`figures/rq2/models_gap.png`, rows in `summary.csv`. (A first submission, 22635194, was cancelled after 13 s to
add the retrieved chunks to the trace, below.)

- **Trace now records what retrieval picked.** The runner writes `extra.ctx_chunks` (chunk indices the chunk
  attended to) when the adapter chooses its context in `step()`; `load_traces` exposes it as `ctx_chunks`, and
  `rq2_pareto` uses it for `first_cached` (first view in the revisit chunk's context) and `place_in_ctx` (any
  earlier view of the revisit's place, i.e. any first of a pair with that revisit, other than chunk 0). New
  `summary.csv` columns for all models: `pairs_first_cached`, `rmc_first_cached` / `rmc_first_evicted`
  (revisit minus control by whether the first view was in context, pooled over pairs).
- All 25 runs complete, every pair scored (2824 loop, 1488 oab). Systems as in RQ1: 8.1 s/chunk on loops, 8.8 s
  on oab (1.97 / 1.81 fps; retrieval time grows with session length), KV 25.7 GiB, peak 81.0-81.2 GiB.
- Every workload pair is still a revisit on HY-World's own commanded path (sign-based ±3°/latent frame = 12°
  per chunk vs the canonical 7.2°, 0.32 units per chunk): 4311 of 4312 pairs within 5% of a chunk and 2°.

Revisit minus phase-matched control by gap (mean per scene, then across scenes; `models_gap.png`):

| | gaps 2-4 | 5-15 | >= 16 | pairs >= 16 |
|---|---|---|---|---|
| HY-World loops | -0.212 | -0.237 | **-0.160** | 857 |
| LingBot loops, window 2 / 32 / full | -0.120 / -0.128 / -0.133 | -0.027 / -0.035 / -0.028 | -0.003 / -0.005 / -0.002 | 857 / 857 / 239 |
| Matrix-Game loops, native / window 8 / full | -0.128 / -0.016 / +0.001 | -0.050 / -0.009 / -0.002 | -0.004 / 0.000 / -0.003 | 857 |
| HY-World oab | -0.137 | -0.125 | **-0.038** | 1024 |
| LingBot oab, window 2 / 32 / full | -0.089 / -0.085 / -0.088 | -0.028 / -0.014 / -0.003 | -0.004 / -0.007 / -0.011 | 1024 / 1024 / 60 |
| Matrix-Game oab, native / window 8 / full | -0.226 / -0.020 / +0.001 | -0.079 / 0.000 / -0.003 | -0.027 / +0.001 / +0.002 | 1024 |

Per run (`summary.csv`): HY-World revisit - control -0.191 loops, -0.057 oab; revisit LPIPS 0.358 loops
(LingBot 0.586-0.602, Matrix-Game 0.409-0.626), 0.581 oab (LingBot 0.561-0.571, Matrix-Game 0.397-0.622);
frame change 0.41 / 0.47 LPIPS per chunk (40.6 / 43.7 MAE), as high as LingBot's (0.42-0.46).

- **Yes, HY-World has a long-gap revisit advantage the other two lack.** At gaps >= 16 its revisits are
  0.16 LPIPS closer than nearby same-gap pairs on loops (below zero in all 20 scenes) and 0.04 on out-and-back
  (5 of 5 scenes); LingBot at every budget and Matrix-Game at every budget are within 0.01 of zero there, except
  Matrix-Game `native` on oab (-0.027). By loop type, gaps >= 16: pitch -0.23, strafe -0.19, turn -0.17,
  forward/back -0.12, squares -0.05. It is not a static-video effect (Matrix-Game's case): HY-World changes
  as fast per chunk as LingBot.
- **But it is mostly not the retrieved view.** Split by whether any earlier view of the revisit's place (other
  than chunk 0) was in the revisit chunk's context, gaps > 3: loops -0.185 (538 pairs) vs -0.193 (907) without
  it; oab -0.088 (427) vs -0.049 (863). Whether the pair's own first view was retrieved: loops -0.238 (20) vs
  -0.190 (1425), oab -0.089 (140) vs -0.058 (1150). Retrieval brings back an exact earlier view of the place for
  43% of loop revisit chunks (415 of 975) and 27% of oab ones (201 of 758; gap > 3), since each step adds only one retrieved chunk on top of
  chunk 0 and the 3 most recent. So retrieval adds ~0.04 on oab and nothing measurable on loops; most of the
  advantage holds without the place's view in context.
- It fades with distance from the start: oab revisits whose end pose is > 20 units (60+ chunks of travel) from
  the start -0.031, 5-20 units -0.053, 0.5-5 units -0.092. Loops never leave the neighbourhood of the start
  (-0.16 to -0.23 at every distance). Consistent with the scene being anchored on chunk 0 (always in HY-World's
  context) plus the recent chunks, which retrieval picks by view overlap, not exact pose. LingBot (sink 1) and
  Matrix-Game (`full`) also keep chunk 0 and show nothing at long gaps.
- **HY-World follows camera commands; LingBot doesn't.** Camera scorer (one-off; script
  `/scratch/fjy3ws/wmh-hycam/hy_cam.py`, output in `out/`, job 22655064; not in eval.json, since `evaluate.py`
  would take the canonical 7.2°/chunk poses as the command) on the 9 rotation-only loops with upstream's default
  intrinsics (fx = fy = 969.7 at 1920x1080) and HY-World's own commanded poses. HY-World under-rotates (gain 0.81
  turn, 0.52 pitch; median error 19° at chunk ends) but symmetrically, so its revisits line up: 83-86% of
  pairs within 5° (median offset 2.5°), vs 3-8% for LingBot (median offset 19-51°). Revisit - control,
  HY-World: aligned pairs -0.27 (gaps < 16) / -0.24 (>= 16), non-aligned -0.08 / -0.12. LingBot has at most 10
  aligned pairs at gaps >= 16 for any budget (0-2 with a control), so **for LingBot the long-gap question can't
  be answered from these runs**: its long-gap revisits are not the same view. Matrix-Game's camera is not
  measured (no intrinsics; sign-based mouse).
- Short gaps: HY-World's 2-4 advantage (-0.21 loops) is larger than LingBot's (-0.12..-0.13) and
  Matrix-Game small windows' (-0.13); its 3 recent chunks are always in context.
- Cost: HY-World pays 81 GiB peak and ~1.9 fps for this (LingBot window 2: 58 GiB, 5.2 fps; Matrix-Game
  `full` on loops: 31 GiB, 17 fps), and retrieval time grows linearly with session length (RQ1).
- Caveats: (1) HY-World turns 12° per chunk vs the canonical 7.2°, so in turn/pitch loops its phase-matched
  controls are ~1.7x further apart in angle than LingBot's, which inflates its number there; translation
  loops (strafe -0.19, forward/back -0.12 at gaps >= 16) don't have this. (2) `place_in_ctx` counts exact-pose
  views only; retrieval picks by view overlap, so a retrieved chunk can show the place from elsewhere and
  count as "not in context". Separating chunk 0 / recent / retrieved needs an ablation (e.g. retrieval off),
  which `native`-only doesn't allow. (3) One seed; one native policy, so no budget axis for HY-World.

## HY-World context ablation: which source gives the long-gap advantage? (B200, 2026-11-07)

The previous section left open where HY-World's long-gap revisit advantage comes from: it holds without an
earlier view of the place in context, and `native` is the only HY-World policy. Each chunk's context (from
chunk 6 on) is chunk 0, the 3 most recent chunks and one older chunk retrieved by view overlap; the SigLIP
embedding of the start image also sits in the text K/V for the whole session (not ablated).

**Design.** Policy `ctx_sources` (`wmh/policies/ctx_sources.py`, adapter section "Context ablation") with
`sink`, `recent`, `retrieved` in {0, 1}: the full 2^3 factorial (`configs/experiments/rq2_hy_ablation.yaml`,
same 25 workloads, seed 0, clean; 200 runs).
- Each variant's context is a subset of what upstream would select: the adapter tags each chunk of upstream's
  selection by role (chunk 0 = `sink`; chunks c-3..c-1 = `recent`; anything else = `retrieved`, including
  chunk 1 at c = 5, the only retrieval candidate there) and keeps a chunk if any of its roles is on. So
  chunk 0 is dropped by `sink: 0` only from chunk 4 on (before that it is a recent chunk), and the recent
  window is identical in every variant that keeps it. Retrieval depends only on the camera path, so the
  retrieved chunk is the same in every variant that keeps it.
- With `retrieved: 0` retrieval is not run, so systems numbers are each variant's own.
- Kept frames go through upstream's cache rebuild unchanged, positions reassigned 0..n-1 as upstream
  always does; a short context is the same situation as upstream's own first chunks. An empty context
  (e.g. `none`, or `retrieved` alone before chunk 5) generates from text + SigLIP K/V, like chunk 0.
- What each comparison answers: `sink`+`recent` vs native = retrieval's contribution; `recent`+`retrieved`
  vs native = chunk 0's; `recent` alone = neither long-range source (any long-gap advantage left is the
  model + camera conditioning + SigLIP image); `retrieved` / `sink` alone, with and without `recent` = can a
  long-range source alone produce consistent revisits; `none` = the prior. Plus a sharper retrieval
  test: split pairs by `place_retrieved` (the chunk retrieval picks for the revisit chunk, read from the
  all-on run, is an earlier view of the place) and compare retrieval on vs off on each subset.
- Analysis: `analysis/hy_ablation.py` (`figures/rq2_hy_ablation/`): gap curves, `ablation_summary.csv`
  (revisit minus phase-matched control at gaps 2-4 / 5-15 / >= 16, LPIPS, frame change, systems),
  `ablation_effects.csv` (main effects, mean over the 4 variants with a source minus the 4 without,
  per scene then across scenes; retrieval effect by `place_retrieved`).

**Parity** (job 22660340, 20 min, `tests/test_parity_hyworld.py`, 10 passed): `native` still matches upstream
`generate_video` bit-for-bit (32 chunks, latent and pixel max |diff| 0); `ctx_sources` all on equals `native`
bit-for-bit (latents, frames, KV bytes, context); each of the 7 other variants attends to exactly native's
context minus the dropped roles for 12 chunks, and is bit-identical to native up to the first chunk whose
context differs (chunk 5 for no-retrieval, 4 for no-sink and recent-only, 2 for variants without recent).

**Runs.** Array 22660341 (2026-11-07 21:59 - 11-08 02:02, `%8`, 29.4 GPU-hours), all 200 runs complete (no
OOM); revisit scoring 22660342 (`--scorers revisit --jobs 8`, 2:05 h); figures on the login node
(`figures/rq2_hy_ablation/`: `ablation_gap.png`, `ablation_dots.png`, `ablation_summary.csv`,
`ablation_effects.csv`). The all-on cell reproduces `rq2_sweep` `hyworld/native` exactly at full scale: 2422 of
2422 keyframes byte-identical, identical `ctx_chunks` in every trace, max |LPIPS difference| 0.

Revisit minus phase-matched control (mean per scene, then across scenes), frame change and systems (medians,
chunks >= 2):

| variant | loops 2-4 | loops >= 16 | oab 2-4 | oab >= 16 | frame change loops / oab | peak GiB | fps loops / oab |
|---|---|---|---|---|---|---|---|
| chunk 0 + recent + retrieved (native) | -0.212 | **-0.160** | -0.137 | **-0.038** | 0.41 / 0.48 | 81.0 | 1.99 / 1.84 |
| chunk 0 + recent (no retrieval) | -0.222 | -0.079 | -0.149 | -0.017 | 0.41 / 0.44 | 70.0 | 2.52 / 2.52 |
| recent + retrieved (no chunk 0) | -0.214 | **-0.165** | -0.128 | **-0.060** | 0.42 / 0.48 | 70.0 | 2.43 / 2.20 |
| recent only | -0.206 | -0.042 | -0.156 | -0.018 | 0.38 / 0.40 | 59.1 | 3.20 / 3.18 |
| chunk 0 + retrieved | +0.008 | -0.021 | -0.023 | -0.065 | 0.26 / 0.41 | 48.1 | 3.98 / 3.40 |
| chunk 0 only | +0.083 | +0.046 | +0.046 | -0.049 | 0.21 / 0.32 | 38.0 | 5.72 / 5.72 |
| retrieved only | +0.016 | +0.005 | -0.015 | -0.074 | 0.58 / 0.54 | 38.0 | 5.35 / 4.37 |
| none (text + SigLIP only) | +0.001 | -0.004 | -0.000 | -0.001 | 0.62 / 0.62 | 32.8 | 8.40 / 8.40 |

Main effects at gaps >= 16 (mean over the 4 variants with the source minus the 4 without): loops recent -0.118,
retrieved -0.066, chunk 0 -0.002; oab recent +0.014, retrieved -0.038, chunk 0 -0.004. At gaps 2-4 only recent
matters (-0.24 loops, -0.15 oab; the others within 0.015).

Per scene, gaps >= 16: no retrieval is worse than native in 17 of 20 loop scenes and 5 of 5 oab; adding retrieval to
recent-only helps in 20 of 20 and 5 of 5 (-0.123 / -0.042); dropping chunk 0 is better than native in 10 of 20
loops and 4 of 5 oab; recent-only is below 0 in 20 of 20 and 5 of 5, and below `none` in 19 of 20 and 5 of 5.

- **Chunk 0 contributes nothing to the long-gap advantage.** With the recent chunks kept, dropping chunk 0 leaves
  loops unchanged (-0.165 vs -0.160, 10 of 20 scenes either way) and improves oab (-0.060 vs -0.038). The
  previous section's reading (oab fades with distance from the start, so the scene is anchored on chunk 0) is
  not supported: removing the anchor doesn't hurt. Dropping it also saves 11 GiB peak and 0.4 fps, so
  `recent + retrieved` is at least as consistent as native for less.
- **Retrieval carries about half of the loop advantage, but not by bringing back the place.** Without it, loops
  go from -0.160 to -0.079 (oab -0.038 to -0.017). Its effect is as large or larger when the chunk it retrieves is
  *not* an earlier view of the revisit's place (`place_retrieved`; loops -0.073 vs -0.047 where it is, oab -0.043
  vs -0.028). This is consistent with the previous section's split ("mostly not the retrieved view"). It also
  corrects that section's conclusion that retrieval adds little: an older chunk chosen by view overlap helps
  whether or not it is the same view. One possible mechanism, not tested here: it slows the scene's drift.
- **Part of the advantage needs no long-range source.** Recent chunks alone leave -0.042 on loops and -0.018 on oab
  at gaps >= 16 (below 0 in every scene), while `none` is ~0 at every gap. So the camera conditioning, text and
  SigLIP image alone don't make revisits match (the control isn't biased), but a 3-chunk window plus a camera
  the model actually follows does a little. LingBot's windows show ~0 here, but its revisits aren't the same
  view (previous section), so this doesn't contradict it. Read the memory signal as native minus recent-only:
  -0.118 loops, -0.020 oab.
- **Long-range sources alone don't produce a usable revisit advantage.** Without the recent chunks the short-gap
  advantage disappears (gaps 2-4: -0.023..+0.083), and frame change moves far from native's (chunk 0 only 0.21
  on loops: the video sticks near the first view; retrieved only 0.58, close to `none`'s 0.62). The negative
  long-gap numbers of the no-recent variants on oab (retrieved only -0.074, chunk 0 only -0.049) come with that
  broken continuity, so don't read them as better memory. On loops they are ~0 or positive. Retrieval only
  helps on top of the recent chunks.
- Caveats: one seed. Revisit LPIPS only: whether chunk 0 matters for image quality or for staying faithful to
  the start image (WBench metrics) is not measured. The SigLIP image embedding is never ablated. `place_retrieved`
  counts exact-pose views of the place only. Turn/pitch loops carry the 12 deg/chunk control-spacing caveat of the
  previous section (the same for every variant, so the comparisons between variants hold).
