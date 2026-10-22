#!/bin/bash
# Usage:
#   N=$(python scripts/run.py $EXP --filter model=$MODEL --dry-run | tail -1 | cut -d' ' -f1)
#   sbatch --array=0-$((N-1)) --export=ALL,EXP=$EXP,MODEL=$MODEL,ENV=wm-$MODEL scripts/slurm/run_array.sbatch
#
#SBATCH --job-name=wmh
#SBATCH --partition=TODO
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%A_%a.out

set -euo pipefail
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV"
cd "$SLURM_SUBMIT_DIR"

python scripts/run.py "$EXP" --filter model="$MODEL" --index "$SLURM_ARRAY_TASK_ID"
