#!/bin/bash
# Usage:
#   N=$(python scripts/run.py $EXP --filter model=$MODEL --dry-run | tail -1 | cut -d' ' -f1)
#   sbatch --array=0-$((N-1)) --export=ALL,EXP=$EXP,MODEL=$MODEL,ENV=wm-$MODEL scripts/slurm/run_array.sbatch
# Optional FILTERS: extra space-separated KEY=VALUE filters (same ones as the dry run that sized the
# array), e.g. FILTERS="policy=full" (no commas: --export splits on them).
#
#SBATCH --job-name=wmh
#SBATCH --partition=gpu
#SBATCH --gres=gpu:nvidia_h100_nvl:1   # serval06-09: 2x H100 NVL 94GB each
#   UVA HPC B200: sbatch --gres=gpu:b200:1 --export=ALL,ENV=wm-lingbot-b200 ...
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%A_%a.out

set -euo pipefail
command -v conda >/dev/null || module load miniforge   # UVA HPC: conda comes from a module
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV"
cd "$SLURM_SUBMIT_DIR"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # KV buffers grow chunk by chunk

extra=()
for f in ${FILTERS:-}; do extra+=(--filter "$f"); done
python scripts/run.py "$EXP" --filter model="$MODEL" "${extra[@]}" --index "$SLURM_ARRAY_TASK_ID"
