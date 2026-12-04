#!/bin/bash
#SBATCH --job-name=vertical_tomography
#SBATCH --partition=gpuq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source ~/.bashrc
conda activate "${RAYDEN_GPU_ENV:-jax-gpu}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
# Keep CUDA as the default and enable CPU for JAX host callbacks.
export JAX_PLATFORMS=cuda,cpu
exec python -u scripts/vertical_tomography.py "$@"
