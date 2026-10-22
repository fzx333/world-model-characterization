#!/bin/bash
# Run one command on an H100 inside a model env (smoke tests, upstream demos, parity).
#   sbatch --export=ALL,ENV=wm-lingbot scripts/slurm/gpu_cmd.sbatch pytest -q -s tests/test_parity.py
#
#SBATCH --job-name=wmh-cmd
#SBATCH --partition=gpu
#SBATCH --gres=gpu:nvidia_h100_nvl:1   # serval06-09: 2x H100 NVL 94GB each
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ENV:-wm-lingbot}"
cd "$SLURM_SUBMIT_DIR"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"$@"
