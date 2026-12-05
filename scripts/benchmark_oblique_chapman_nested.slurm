#!/bin/bash
#SBATCH --job-name=oblique_chapman_nested
#SBATCH --partition=gpuq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --array=0-1

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

modes=(O X)
mode="${modes[${SLURM_ARRAY_TASK_ID:-0}]}"
job_id="${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local}}"

source ~/.bashrc
conda activate "${RAYDEN_GPU_ENV:-jax-gpu}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export JAX_PLATFORMS=cuda,cpu
exec python -u scripts/benchmark_oblique_chapman.py \
    --mode "$mode" --shots 1000 --nested-shot-counts 100 200 500 1000 \
    --launch-tolerance-m 0.01 --max-steps 25 \
    --output-dir "timings/oblique_chapman_nested/$job_id" "$@"
