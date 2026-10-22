# third_party

Upstream repositories, added as git submodules pinned to a specific commit.
Do not edit them in place; hook from `wmh/adapters/` or keep a diff in `../patches/`.

```bash
git submodule add https://github.com/Robbyant/lingbot-world.git third_party/lingbot-world
git submodule add <matrix-game-repo-url>     third_party/Matrix-Game
git submodule add <hy-world-1.5-repo-url>    third_party/HY-World
git submodule add <wbench-repo-url>          third_party/WBench
```

| dir            | model / tool       | pinned commit | notes |
|----------------|--------------------|---------------|-------|
| lingbot-world  | LingBot-World-Fast | a43bec7 (2026-07-09) | v1 repo, now unmaintained upstream (successor: lingbot-world-v2); kept because it is the Fast model the proposal names |
| Matrix-Game    | Matrix-Game 2.0    | TODO          |       |
| HY-World       | HY-World 1.5       | TODO          |       |
| WBench         | WBench             | TODO          |       |

## LingBot-World-Fast

Checkpoints (~80 GB) under `data/checkpoints/lingbot-world-base-cam/` (the path must contain
`cam`: upstream infers camera control from it). Only T5, VAE and tokenizer are needed from
base-cam; the high/low-noise experts (~150 GB) are not:

```bash
D=data/checkpoints/lingbot-world-base-cam
hf download robbyant/lingbot-world-base-cam Wan2.1_VAE.pth models_t5_umt5-xxl-enc-bf16.pth --local-dir $D
hf download robbyant/lingbot-world-base-cam --include "google/umt5-xxl/*" --local-dir $D
hf download robbyant/lingbot-world-fast --exclude "assets/*" --local-dir $D/lingbot_world_fast
```

Upstream demo on one GPU, no harness (81 frames, example 03):

```bash
R=$PWD
sbatch --job-name=lingbot-demo --export=ALL,ENV=wm-lingbot scripts/slurm/gpu_cmd.sbatch bash -c \
  "cd third_party/lingbot-world && python generate_fast.py --task i2v-A14B --size '480*832' \
   --ckpt_dir $R/data/checkpoints/lingbot-world-base-cam --image examples/03/image.jpg \
   --action_path examples/03 --frame_num 81 --base_seed 42 \
   --save_file $R/runs/upstream/lingbot/demo_ex03_81f_seed42.mp4 --prompt '<prompt from run_fast.sh case1>'"
```

`import wan` calls `torch.cuda.current_device()` at import time, so it only imports on a GPU node.
