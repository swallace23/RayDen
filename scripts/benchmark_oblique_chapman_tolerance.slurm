#!/bin/bash
#SBATCH --job-name=oblique_chapman_tolerance
#SBATCH --partition=gpuq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --array=0-3%2

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

tolerances_m=(10 0.01)
modes=(O X)
task_index="${SLURM_ARRAY_TASK_ID:-0}"
tolerance_m="${tolerances_m[task_index / ${#modes[@]}]}"
mode="${modes[task_index % ${#modes[@]}]}"
job_id="${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local}}"

source ~/.bashrc
conda activate "${RAYDEN_GPU_ENV:-jax-gpu}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export JAX_PLATFORMS=cuda,cpu
exec python -u scripts/benchmark_oblique_chapman.py \
    --mode "$mode" --shots 100 --launch-tolerance-m "$tolerance_m" \
    --initial-launch-tolerance-m 0.01 --max-steps 25 \
    --output-dir "timings/oblique_chapman_tolerance/$job_id/${tolerance_m}m"
