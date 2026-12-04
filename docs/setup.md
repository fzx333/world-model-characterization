# Site setup and data notes

Details behind the one-line entries in `docs/design.md` Status: cluster setup, data sources,
and how the figure and scoring tooling is wired.

## UVA HPC B200 (2026-10-24)

- `envs/lingbot-b200.yml` (torch 2.7.1+cu128; 2.5.1+cu124 has no sm_100 kernels),
  flash-attn 2.8.3 built from source by `scripts/slurm/build_flash_attn.sbatch` (release wheels
  need GLIBC_2.32, nodes have 2.28; flash-attn is required because `model_fast.py` cross-attn
  calls `flash_attention` directly).
- `data/` and `runs/` → `/scratch/fjy3ws/` (purged after 90 days unused).
- Submit with `--gres=gpu:b200:1 --export=ALL,ENV=wm-lingbot-b200`.

## Matrix-Game env (2026-10-29)

`wm-matrixgame` (`envs/matrixgame.yml`): same torch 2.7.1+cu128 as `wm-lingbot-b200`, so the
flash-attn 2.8.3 wheel in `/scratch/$USER/wheels/` installs as is (`--no-deps`). Only what the
inference path imports; upstream's requirements.txt adds TensorRT, ONNX, flask, wandb etc. for
training and the web demo. Submit with `--partition=gpu-b200 --gres=gpu:b200:1 --account=lavalab
--export=ALL,ENV=wm-matrixgame`. Run its parity test file on its own (`wan` package clash with LingBot).

Many short Matrix-Game runs (loops, 61 chunks): don't use one array task per run. Each new process pays a cold VAE
`max-autotune` compile (~4.7 min in chunks 0-1, vs ~25 s of generation). Run a few long processes instead:
`gpu_cmd.sbatch python scripts/run.py <exp> --filter model=matrixgame --shard I/N` for I in 0..N-1 (one model load and
one autotune per shard; DONE runs are skipped). `rq3_retention`: 80 runs in 4 shards of ~18 min (2026-11-12).
DONE runs are skipped but still count in the `I::N` split, so to shard only new runs, select them with filters: a repeated
key matches any of its values (`--filter policy=A --filter policy=B`). The split then doesn't depend on which runs are done
when each shard starts (there is no per-run lock). Stage 3: 60 runs in 6 shards of 13-17 min (2026-11-13); stage 5: 60 runs at budget 17 in 6 shards of 12-15 min (2026-11-14); stage 6: 20 runs in 2 shards of 14-15 min (2026-11-15); stage 7: 20 runs at budget 9 in 2 shards of 11.5-13.5 min (2026-11-15); stage 8: 40 runs at budgets 9 and 17 in 4 shards of 11-12.5 min (2026-11-16); stage 9: 20 runs at budget 5 in 2 shards of 11-12 min (2026-11-16); stage 10: 40 runs at budget 5 in 4 shards of 11.5-12.5 min (2026-11-16); stage 11 (`rq3_retention_oab`, 241-chunk out-and-back scenes): 10 gap runs + 5 `full` runs in 4 shards of 20-29 min (`full` ~9 min a run; 2026-11-17). Stage 12: 10 gap runs on the same scenes in 2 shards of 19 min (2026-11-18). Stage 13: 10 out-and-back runs in 2 shards of 19-20 min plus 40 loop runs in 4 shards of 12-13 min (2026-11-19). Stage 14: 10 out-and-back runs in 2 shards of 17.5 min (budget 9) and 24 min (budget 33, ~0.73 s a chunk) plus 40 loop runs in 4 shards of 11.5-17 min (2026-11-24). Stage 15: 280 runs on 20 out-and-back scenes (15 new, with their `full` / `sink_window` sessions) in 16 shards of 53-69 min, 16.7 B200-h in all; scoring 21 min (2026-11-24). Stage 16: 75 seed-1 runs at budget 9 (`--filter seed=1` + five `policy=` filters) in 8 shards of 26-29 min, 3.66 B200-h; scoring 6.3 min (2026-11-24). Stage 17: 120 runs at budget 33 (`--filter policy=<3 tags>`): 60 out-and-back runs in 8 shards of 29-34 min (~3.6 min a run) and 60 loop runs in 4 shards of 17-18 min, 5.38 B200-h; scoring 6.4 min (2026-11-27). Stage 19: 110 runs at budget 25 (`--filter policy=<2 tags>`): 70 out-and-back runs (30 of them seed 1) in 8 shards of 30-34 min (~3.5 min a run) and 40 loop runs in 4 shards of 12-13 min, 5.17 B200-h; scoring 6.7 min (2026-11-28).

## HY-World env (2026-11-07)

`wm-hyworld` (`envs/hyworld.yml`): torch 2.7.1+cu128 like the other model envs (upstream's
torchvision 0.21 pin has no sm_100 build), diffusers 0.35, transformers 4.56. No flash-attn: the
AR path uses SDPA. Checkpoints (~90 GB) in `data/checkpoints/hy-world-1.5/` (`third_party/README.md`);
the SigLIP image encoder comes from the gated `black-forest-labs/FLUX.1-Redux-dev`, so its download
needs an HF token with the license accepted (`$HF_HOME/token`, HF_HOME = `/scratch/fjy3ws/huggingface_cache`).
Downloads on the login node were killed twice (Qwen2.5-VL, byt5-small); rerun with `--max-workers 2`.
Submit with `--partition=gpu-b200 --gres=gpu:b200:1 --account=lavalab --mem=192G
--export=ALL,ENV=wm-hyworld` (load holds the 34 GB fp32 DiT state dict and the offloaded Qwen2.5-VL
on the CPU). Load takes ~30 s on B200 nodes.

## Eval env

`wm-eval` (`envs/eval.yml`) holds only torch 2.7.1+cu128 + lpips + imageio + headless OpenCV; it produced every
revisit / camera / fidelity number and stays as it is (WBench's metrics live in `wm-wbench`, below). AlexNet weights are
cached in `~/.cache/torch` (compute nodes may lack internet). `evaluate.py --scorers revisit|camera|wbench|fidelity`
keeps scores already in `eval.json`; `--force` re-scores only the selected scorers; `--jobs N`
scores runs in parallel.

## WBench tier-1 metrics (2026-12-03)

- `wm-wbench` (`envs/wbench.yml`): a superset of `wm-eval` (same torch 2.7.1+cu128, lpips, imageio, OpenCV) plus
  pyiqa 0.1.15, transformers 4.51.3, omegaconf, easydict. pyiqa 0.1.15 is the newest that allows transformers 4.x
  (0.1.16+ needs >= 5; WBench asks < 4.52); it brings `openai-clip` 1.0.1 (OpenAI's CLIP on PyPI, the `clip` module
  WBench imports), so CLIP isn't installed again from git. `setuptools<81`: openai-clip imports `pkg_resources`. A
  dependency also pulls full `opencv-python` at the same version as the headless one (harmless). `pip check` clean.
- Weights: only the 7 tier-1 folders of `meituan-longcat/WBench-weights` @ 1c5fde9 (2.4 GB of 110) in
  `data/checkpoints/wbench/` (command in `third_party/README.md`); CLIP files match OpenAI's SHA-256. Nested
  submodules: only `third_party/WBench/third_party/{amt,RAFT}`, at WBench's pins.
- Two things differ from WBench's own install (torch 2.4): from torch 2.6 `torch.load` defaults to `weights_only=True`,
  and AMT-S's checkpoint pickles a `typing.OrderedDict`; `wbench_metrics` allow-lists exactly that type (nothing else
  in the tier-1 weights needs it). And WBench's `dynamic_degree` silently falls back to Farneback flow if RAFT doesn't
  load; `wbench_metrics` raises instead.
- Works offline: the CPU test ran with every proxy pointed at a dead port and `HF_HUB_OFFLINE=1` (torch.hub finds the
  DINOv2 code in `torch_hub/`, pyiqa its MUSIQ checkpoint in `pyiqa/`).
- Tests: `tests/test_wbench_metrics.py` (plumbing with numpy stand-ins, any env; the real-model test needs a GPU, or
  `WBENCH_CPU_TEST=1`: ~7 min on the login node's CPU, 4.2 GB RSS). Run on GPU:
  `sbatch --partition=gpu --gres=gpu:a100:1 --account=lavalab --mem=64G --export=ALL,ENV=wm-wbench scripts/slurm/gpu_cmd.sbatch python scripts/evaluate.py <root> --scorers wbench`.
- Sharded scoring (2026-12-04): `--array=0-N-1 ... bash -c "python scripts/evaluate.py <root> --scorers wbench --select '<glob>' --shard \$SLURM_ARRAY_TASK_ID/N"`
  (a shard holds whole sessions). Per-anchor terms land in `wbench_terms.npz` next to `eval.json`. A40s give the same window means as A100s to
  ~1e-4 and were as fast; the scorer is partly CPU-bound (PIL preprocessing), so shards on a busy node run 2-4x slower.

## WBench (2026-10-24)

- Submodule `third_party/WBench` @ 01cd5fc; case data from HF `meituan-longcat/WBench` @ bb6dee5
  in `data/wbench/` (289 cases, 149 navigation-only: 78 first-person, 71 third-person).
- `wbench_loader.py`: navigation prefix of a case -> Workload. Key table mirrors WBench's
  `navigation.py` (tested against it). Canonical `move` is WBench's `[forward, right]`
  vector (named moves still accepted); yaw/pitch 0.6/0.3 deg per frame and translation
  `move_step` 0.3 per frame (model config) follow WBench's LingBot adapter; one 4 s turn =
  5 chunks (3.75 s). Third-person cases get a first-person camera path for now (WBench's
  LingBot adapter orbits the subject instead) — matters for RQ2 quality, not RQ1 cost.

## Figures pipeline (2026-10-24)

`scripts/make_figures.py` + `configs/figures.yaml`: each entry runs an `analysis/<script>.py`
`make(runs, out)` on the finished runs of one experiment and writes `figures/<name>/` with a
`manifest.json` (input fingerprint, runs, git commit). Rebuilds only when finished runs or
analysis code change (so editing `analysis/style.py` rebuilds every figure); stubs report
"not implemented". `envs/analysis.yml` (CPU, `wm-analysis`), `scripts/slurm/figures.sbatch` to
chain after GPU jobs.

## Attention timing (2026-10-25)

`core/attn_hooks.py`: `t_attn_ms` + `extra.attn_phase_ms` per chunk in instrumented runs.
LingBot's self-attn forward calls the kernel through `self._wmh_attention` so only the kernel
is timed. `ChunkTimer.event()` / `elapsed_ms()` are public and it tracks `current_phase`.
`tests/test_attn_hooks.py` + instrumented-run tests in `tests/test_runner.py`.
`capture_attn_mass: true` raises `NotImplementedError` at hook construction (fails fast), so
`rq3_attention.yaml` can't run until mass capture is done.
