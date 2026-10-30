# third_party

Upstream repositories, added as git submodules pinned to a specific commit.
Do not edit them in place; hook from `wmh/adapters/` or keep a diff in `../patches/`.

```bash
git submodule add https://github.com/Robbyant/lingbot-world.git third_party/lingbot-world
git submodule add https://github.com/SkyworkAI/Matrix-Game.git third_party/Matrix-Game
git submodule add <hy-world-1.5-repo-url>    third_party/HY-World
git submodule add https://github.com/meituan-longcat/WBench.git third_party/WBench
```

| dir            | model / tool       | pinned commit | notes |
|----------------|--------------------|---------------|-------|
| lingbot-world  | LingBot-World-Fast | a43bec7 (2026-07-09) | v1 repo, now unmaintained upstream (successor: lingbot-world-v2); kept because it is the Fast model the proposal names |
| Matrix-Game    | Matrix-Game 2.0    | 51913b2 (2026-10-29) | monorepo (Matrix-Game 1-4); we use `Matrix-Game-2/`, whose code last changed 2025-08-18 (1db138f). MIT |
| HY-World       | HY-World 1.5       | TODO          |       |
| WBench         | WBench             | 01cd5fc (2026-10-21) | code for scorers (eval env) and the navigation key table `wbench_loader` mirrors; MIT. Don't init its nested submodules unless the eval env needs them |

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

## WBench data

Cases and images come from the Hugging Face dataset (not the git repo), pinned to a revision:

```bash
hf download meituan-longcat/WBench --repo-type dataset --revision bb6dee5a674cc5cb3019f9c79d4871899fd9e04c \
  --local-dir data/wbench --exclude "splits/*"      # ~270 MB: cases/, images/, masks/
```

`wmh/workloads/wbench_loader.py` reads `data/wbench/cases/case_<id>.json`.

## Matrix-Game 2.0

Checkpoints (11 GB) under `data/checkpoints/matrix-game-2.0/`, HF revision pinned. Only the
universal model is needed (`gta_drive`/`templerun` are other action spaces; `base_model/` is
the undistilled foundation model):

```bash
hf download Skywork/Matrix-Game-2.0 --revision 08c42d1a99e57e79df60a964bb815618cdf460f8 \
  --include "Wan2.1_VAE.pth" "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth" \
            "xlm-roberta-large/*" "base_distilled_model/*" --local-dir data/checkpoints/matrix-game-2.0
```

The model architecture comes from the repo's `configs/distilled_model/universal/config.json`
(it sets `local_attn_size: 6`, which the HF copy lacks), as in upstream's inference.py.

Upstream demo on one GPU, no harness (150 latent frames = 597 frames, random benchmark actions):

```bash
R=$PWD
sbatch --job-name=mg-demo --export=ALL,ENV=wm-matrixgame scripts/slurm/gpu_cmd.sbatch bash -c \
  "cd third_party/Matrix-Game/Matrix-Game-2 && python inference.py \
   --config_path configs/inference_yaml/inference_universal.yaml \
   --checkpoint_path $R/data/checkpoints/matrix-game-2.0/base_distilled_model/base_distill.safetensors \
   --pretrained_model_path $R/data/checkpoints/matrix-game-2.0 --img_path demo_images/universal/0000.png \
   --num_output_frames 150 --seed 42 --output_folder $R/runs/upstream/matrixgame"
```

Like LingBot, upstream's `wan` package calls `torch.cuda.current_device()` at import, so
`wmh.adapters.matrixgame` only imports on a GPU node. Both repos name their package `wan`:
never import both adapters in one process.
