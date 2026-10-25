#!/bin/bash
# Regenerate out-of-date figures (CPU only). Chain it after a GPU job so figures
# update as soon as results land:
#   J=$(sbatch --parsable ... scripts/slurm/run_array.sbatch)
#   sbatch --dependency=afterany:$J scripts/slurm/figures.sbatch
# Extra arguments go to make_figures.py (e.g. --only rq1, --force).
#
# On the CS cluster, override the partition if `standard` doesn't exist there.
#SBATCH --job-name=wmh-figures
#SBATCH --partition=standard
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
command -v conda >/dev/null || module load miniforge   # UVA HPC: conda comes from a module
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ENV:-wm-analysis}"
cd "$SLURM_SUBMIT_DIR"

python scripts/make_figures.py "$@"
