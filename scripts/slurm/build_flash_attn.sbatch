#!/bin/bash
# UVA HPC only: build flash-attn from source for B200 (sm_100) into wm-lingbot-b200.
# The prebuilt wheels need GLIBC_2.32; the RHEL 8 nodes have 2.28. No GPU needed.
#   sbatch scripts/slurm/build_flash_attn.sbatch
#
#SBATCH --job-name=build-flash-attn
#SBATCH --partition=standard
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
module load miniforge gcc/11.4.0 cuda/12.8.0
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ENV:-wm-lingbot-b200}"
cd "$SLURM_SUBMIT_DIR"

export CUDA_HOME="$(dirname "$(dirname "$(which nvcc)")")"
export FLASH_ATTENTION_FORCE_BUILD=TRUE   # don't fetch the (glibc 2.32) prebuilt wheel
export FLASH_ATTN_CUDA_ARCHS=100          # B200 only; keeps the build short
export MAX_JOBS=16                        # each nvcc job can take several GB
WHEELS="${WHEELS:-/scratch/$USER/wheels}"
mkdir -p "$WHEELS"

pip wheel --no-build-isolation --no-deps -w "$WHEELS" flash-attn==2.8.3
pip install --force-reinstall --no-deps "$WHEELS"/flash_attn-2.8.3-*.whl
python -c "import torch, flash_attn_2_cuda, flash_attn; print('flash_attn', flash_attn.__version__)"   # torch first: it loads libc10.so
