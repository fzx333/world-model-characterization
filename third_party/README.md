# third_party

Upstream repositories, added as git submodules pinned to a specific commit.
Do not edit them in place; hook from `wmh/adapters/` or keep a diff in `../patches/`.

```bash
git submodule add https://github.com/Robbyant/lingbot-world.git third_party/lingbot-world
git submodule add https://github.com/SkyworkAI/Matrix-Game.git third_party/Matrix-Game
git submodule add https://github.com/Tencent-Hunyuan/HY-WorldPlay.git third_party/HY-World
git submodule add https://github.com/meituan-longcat/WBench.git third_party/WBench
```

| dir            | model / tool       | pinned commit | notes |
|----------------|--------------------|---------------|-------|
| lingbot-world  | LingBot-World-Fast | a43bec7 (2026-07-09) | v1 repo, now unmaintained upstream (successor: lingbot-world-v2); kept because it is the Fast model the proposal names |
| Matrix-Game    | Matrix-Game 2.0    | 51913b2 (2026-10-29) | monorepo (Matrix-Game 1-4); we use `Matrix-Game-2/`, whose code last changed 2025-08-18 (1db138f). MIT |
| HY-World       | HY-World 1.5       | 1588e13 (2026-06-10) | Tencent-Hunyuan/HY-WorldPlay (WorldPlay). We use the HunyuanVideo-1.5 AR pipeline (`hyvideo/`), not the WAN-5B one (`wan/`). Tencent Hunyuan Community License |
| WBench         | WBench             | 01cd5fc (2026-10-21) | code for scorers (eval env) and the navigation key table `wbench_loader` mirrors; MIT. Nested submodules: only `third_party/{amt,RAFT}` are initialised (tier-1 metrics, WBench's own pins 70f988f / 2888e15); leave SAM2, MegaSAM, DA3, HPSv3, TransNetV2 uninitialised |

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

## WBench tier-1 weights

Only the folders the tier-1 metrics read (~2.4 GB of the 110 GB repo), pinned, to `data/checkpoints/wbench/`
(`WBENCH_WEIGHTS_DIR`; `wmh/eval/wbench_metrics.py` sets it):

```python
from huggingface_hub import snapshot_download
snapshot_download("meituan-longcat/WBench-weights", revision="1c5fde9aed33c2659a620e244d0151b7741e237d",
                  local_dir="data/checkpoints/wbench", max_workers=2,
                  allow_patterns=[f"{d}/*" for d in ["clip", "clip-vit-base-patch16", "torch_hub", "aesthetic", "pyiqa", "raft", "amt"]]
                                 + ["LICENSE_NOTICE.md", "README.md"],
                  ignore_patterns=["*.pyc", "*/__pycache__/*", "*.ipynb", "*.png"])
```

`torch_hub/` holds the DINOv2 hub code as well as its weights, so `torch.hub.load` works offline.
Initialise the two nested submodules the metrics import: `git -C third_party/WBench submodule update --init third_party/amt third_party/RAFT`.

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

## HY-World 1.5

Checkpoints (~90 GB) under `data/checkpoints/hy-world-1.5/`, laid out as upstream's
`download_models.py` does, pinned where it isn't:

```bash
D=data/checkpoints/hy-world-1.5; B=$D/hunyuanvideo-1.5
hf download tencent/HY-WorldPlay --revision f4c29235647707b571479a69b569e4166f9f5bf8 \
  --include "ar_distilled_action_model/*" "ar_model/config.json" --local-dir $D/worldplay
hf download tencent/HunyuanVideo-1.5 --revision 9b49404b3f5df2a8f0b31df27a0c7ab872e7b038 \
  --include "vae/*" "scheduler/*" "transformer/480p_i2v/*" "config.json" --local-dir $B
hf download Qwen/Qwen2.5-VL-7B-Instruct --revision cc594898137f460bfe9f0759e9844b3ce807cfb5 --local-dir $B/text_encoder/llm
hf download google/byt5-small --revision 68377bdc18a2ffec8a0533fef03b1c513a4dd49d \
  --exclude "*.h5" "*.msgpack" --local-dir $B/text_encoder/byt5-small
python -c "from modelscope import snapshot_download as d; print(d('AI-ModelScope/Glyph-SDXL-v2'))"   # copy to $B/text_encoder/Glyph-SDXL-v2
hf download black-forest-labs/FLUX.1-Redux-dev --revision c95859fbf7703ca4d6824b4da4407d7cd0434f81 --include "image_encoder/*" "feature_extractor/*" \
  --local-dir $B/vision_encoder/siglip    # gated: accept the license, needs an HF token
```

`ar_distilled_action_model/model.safetensors` is the full distilled DiT (4 steps); upstream's
`create_pipeline` builds the HunyuanVideo-1.5 480p_i2v transformer from `transformer/480p_i2v`,
adds the action/ProPE layers and loads it with `strict=True`, so the 480p_i2v weights are read but
all overwritten (downloaded only so `create_pipeline` runs unchanged).

Upstream demo on one GPU, no harness (run.sh's distilled command and prompt; 125 frames = 8 chunks):

```bash
export B=$PWD/data/checkpoints/hy-world-1.5 OUT=$PWD/runs/upstream/hyworld
sbatch --partition=gpu-b200 --gres=gpu:b200:1 --account=lavalab --mem=192G --job-name=hy-demo \
  --export=ALL,ENV=wm-hyworld scripts/slurm/gpu_cmd.sbatch bash -c 'cd third_party/HY-World &&
  eval "$(grep ^PROMPT= run.sh)" && PYTHONPATH=. python hyvideo/generate.py --prompt "$PROMPT" \
   --image_path assets/img/test.png --resolution 480p --aspect_ratio 16:9 --video_length 125 --seed 1 \
   --rewrite false --sr false --pose w-31 --output_path $OUT --model_path $B/hunyuanvideo-1.5 \
   --action_ckpt $B/worldplay/ar_distilled_action_model/model.safetensors --few_step true \
   --num_inference_steps 4 --model_type ar --width 832 --height 480 --use_vae_parallel false \
   --use_sageattn false --use_fp8_gemm false --transformer_resident_ar_rollout true'
```

`hyvideo.generate` initializes torch.distributed (one process, NCCL) and the CUDA device at
import, so `wmh.adapters.hyworld` only imports on a GPU node.
