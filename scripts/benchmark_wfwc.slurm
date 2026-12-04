#!/bin/bash
#SBATCH --job-name=wfwc_timing
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --array=0-7

# Submit from the RayDen checkout. Use a Conda env with RayDen and JAX.
# The CPU env also needs MPICH and mpi4py from the same environment.
# The GPU env needs CUDA JAX.
#   sbatch scripts/benchmark_wfwc.slurm cpu --output timings/cpu.json
#   sbatch --partition=gpuq --gres=gpu:1 --ntasks=1 --cpus-per-task=4 \
#       scripts/benchmark_wfwc.slurm gpu --output timings/gpu.json
# Each array task runs one shot count and adds its count to the report name
# (for example, timings/cpu-100.json). To run a single custom count, submit
# with sbatch --array=0 and pass --shots COUNT to the script.
# To benchmark Jicamarca, prepare the FIRIC profiles in an environment with
# RayDen's iri extra, then add --workload jicamarca to either submission.
#   bash scripts/jro_ionogram.slurm --prepare
# Set RAYDEN_BENCH_ENV to override the Haystack JAX env for either job.
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

backend="${1:-cpu}"
if (( $# )); then shift; fi
if [[ "$backend" != cpu && "$backend" != gpu ]]; then
    echo "Usage: $0 {cpu|gpu} [benchmark options]" >&2
    exit 2
fi

if [[ -n ${SLURM_JOB_ID:-} || -n ${RAYDEN_BENCH_ENV:-} ]]; then
    source ~/.bashrc
    conda activate "${RAYDEN_BENCH_ENV:-jax-gpu}"
fi

export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

shot_counts=(100 200 500 1000 2000 5000 10000 50000)
task_index="${SLURM_ARRAY_TASK_ID:-0}"
shots="${shot_counts[task_index]}"
benchmark_args=()
custom_shots=false
for arg in "$@"; do
    if [[ "$arg" == --shots || "$arg" == --shots=* ]]; then
        custom_shots=true
        break
    fi
done

if "$custom_shots"; then
    if (( ${SLURM_ARRAY_TASK_COUNT:-1} > 1 )); then
        echo "Use sbatch --array=0 when passing --shots explicitly" >&2
        exit 2
    fi
    benchmark_args=("$@")
else
    benchmark_args=(--shots "$shots")
    while (( $# )); do
        case "$1" in
            --output)
                if (( $# < 2 )); then
                    echo "--output requires a path" >&2
                    exit 2
                fi
                benchmark_args+=(--output="${2%.json}-$shots.json")
                shift
                ;;
            --output=*)
                output="${1#--output=}"
                benchmark_args+=(--output="${output%.json}-$shots.json")
                ;;
            *) benchmark_args+=("$1") ;;
        esac
        shift
    done
fi

if [[ "$backend" == cpu ]]; then
    export XLA_FLAGS="${XLA_FLAGS:+$XLA_FLAGS }--xla_cpu_multi_thread_eigen=false"
    export RAYDEN_BENCH_RANKS="${SLURM_NTASKS:-4}"
    exec mpiexec -launcher fork -bind-to core -n "$RAYDEN_BENCH_RANKS" \
        python -u -m mpi4py scripts/benchmark_wfwc.py cpu "${benchmark_args[@]}"
fi
exec python -u scripts/benchmark_wfwc.py gpu "${benchmark_args[@]}"
