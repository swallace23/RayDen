#!/bin/bash
#SBATCH --job-name=chapman_tomo_sweep
#SBATCH --partition=gpuq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --array=0-15%2

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

shot_counts=(100 200 500 1000 2000 5000 10000 50000)
modes=(O X)
task_index="${SLURM_ARRAY_TASK_ID:-0}"
shots="${shot_counts[task_index % ${#shot_counts[@]}]}"
mode="${modes[task_index / ${#shot_counts[@]}]}"

source ~/.bashrc
conda activate "${RAYDEN_GPU_ENV:-jax-gpu}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
# Keep CUDA as the default and enable CPU for JAX host callbacks.
export JAX_PLATFORMS=cuda,cpu
exec python -u scripts/benchmark_vertical_chapman.py --shots "$shots" --mode "$mode" "$@"
