#!/bin/bash
#SBATCH --job-name=oblique_firic
#SBATCH --partition=gpuq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --array=0-9%2

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

shot_counts=(100 250 500 1000 5000)
modes=(O X)
task_index="${SLURM_ARRAY_TASK_ID:-0}"
shots="${shot_counts[task_index % ${#shot_counts[@]}]}"
mode="${modes[task_index / ${#shot_counts[@]}]}"

source ~/.bashrc
conda activate "${RAYDEN_GPU_ENV:-jax-gpu}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export JAX_PLATFORMS=cuda,cpu
exec python -u scripts/benchmark_oblique_firic.py --shots "$shots" --mode "$mode" --max-steps 25 \
    --output-dir "timings/oblique_firic/${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local}}" "$@"
