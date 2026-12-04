#!/bin/bash
#SBATCH --job-name=jro_ionogram
#SBATCH --partition=gpuq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00

# Run from the RayDen checkout on a shared filesystem.
# In the CUDA-enabled JAX environment, install RayDen once with:
#   python -m pip install -e '.[iri]'
# With that environment active, run:
#   bash scripts/jro_ionogram.slurm --prepare
#   sbatch scripts/jro_ionogram.slurm
# Use --output-dir DIR on both commands to change the results directory.
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND=Agg

if [[ -n ${SLURM_JOB_ID:-} ]]; then
    # Match the Haystack JAX GPU jobs. Override with RAYDEN_GPU_ENV as needed.
    source ~/.bashrc
    conda activate "${RAYDEN_GPU_ENV:-jax-gpu}"
fi

python -u - "$@" <<'PY'
import argparse
import os
from pathlib import Path

parser = argparse.ArgumentParser(description="Jicamarca vertical WFWC ionograms")
parser.add_argument("--prepare", action="store_true", help="Fetch historical flux and estimate FIRIC profiles on CPU")
parser.add_argument("--output-dir", type=Path, default=Path("jro_ionogram"))
parser.add_argument("--nfreq", type=int, default=111, help="Number of frequencies from 1 to 12 MHz")
args = parser.parse_args()
if args.nfreq < 2:
    parser.error("--nfreq must be at least 2")

# Keep CUDA as the tracing default and enable CPU for JAX host callbacks.
os.environ["JAX_PLATFORMS"] = "cpu" if args.prepare else "cuda,cpu"

import jax
import jax.numpy as jnp
import numpy as np

local_hours = (12, 0)
modes = ("O", "X")
params_path = args.output_dir / "firic_params.npy"

if args.prepare:
    from RayDen.models.density import est_firic_params

    lat, lon = -11.95, -76.87
    params = np.asarray([
        est_firic_params(2015, 1, 15, hour - lon / 15, lon, lat)
        for hour in local_hours
    ])
    if not np.isfinite(params).all():
        raise ValueError("FIRIC estimator returned nonfinite parameters")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.save(params_path, params, allow_pickle=False)
    print(f"Saved {params_path}")
    raise SystemExit

if not params_path.is_file():
    parser.error(f"{params_path} is missing. Run --prepare with the same --output-dir first.")

import matplotlib.pyplot as plt

from RayDen.constants import c
from RayDen.models.collisions import coll_3d_exp
from RayDen.models.density import firic
from RayDen.models.magnetic import B_dip_3d
from RayDen.rt import make_wfwc_tracer, parameterization

try:
    devices = jax.devices()
except (AssertionError, RuntimeError) as exc:
    raise SystemExit(f"CUDA initialization failed. Check the GPU allocation and JAX environment: {exc}") from exc
print(f"JAX devices {devices}")
params = np.load(params_path, allow_pickle=False)
if params.shape != (len(local_hours), 9) or not np.isfinite(params).all():
    raise ValueError(f"Invalid profile parameters in {params_path}")

magnetic = parameterization(B_dip_3d, (jnp.array([0, 0, 1]),))
collision = parameterization(coll_3d_exp, (1e5, 90e3, 15e3, 1.))
frequencies = jnp.linspace(1e6, 12e6, args.nfreq)
frequencies_hz = np.asarray(frequencies)
heights = np.empty((len(local_hours), len(modes), args.nfreq))
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True, layout="constrained")

for day_index, (ax, hour, profile) in enumerate(zip(axes, local_hours, params)):
    density = parameterization(firic, tuple(profile))
    for mode_index, mode in enumerate(modes):
        trace = make_wfwc_tracer(
            density, magnetic, collision, N_steps=4000, use_event=False,
            mode=mode, track_polarization=False,
        )

        @jax.jit
        def virtual_height(frequency):
            ray = trace(frequency, h0=0., theta=90., T=8e-3)
            altitude = ray.ys[0][:, -1]
            crossings = (altitude[:-1] > 0) & (altitude[1:] <= 0)
            j = jnp.argmax(crossings)
            fraction = altitude[j] / (altitude[j] - altitude[j + 1])
            delay = ray.ts[j] + fraction * (ray.ts[j + 1] - ray.ts[j])
            return jnp.where(jnp.any(crossings), c * delay / 2e3, jnp.nan)

        # Pass device scalars so JAX reuses the compiled trace across frequencies.
        series = np.asarray(jnp.stack([virtual_height(f) for f in frequencies]))
        heights[day_index, mode_index] = series
        ax.plot(frequencies_hz / 1e6, series, ".", label=f"{mode} launch")
        print(f"{hour:02d}:00 LT {mode} launch: {np.isfinite(series).sum()}/{args.nfreq} ground returns")

    ax.set_title(f"{hour:02d}:00 LT")
    ax.set_xlabel("Frequency (MHz)")
    ax.grid(alpha=0.3)
    ax.legend()

axes[0].set_ylabel("Virtual height (km)")
fig.suptitle("Jicamarca vertical WFWC ionograms · January 15, 2015")
fig.savefig(args.output_dir / "ionogram.png", dpi=160)
np.savez(
    args.output_dir / "ionogram.npz", frequencies_hz=frequencies_hz,
    local_hours=local_hours, launch_modes=modes, virtual_height_km=heights,
    firic_params=params,
)
print(f"Saved plot and arrays in {args.output_dir}")
PY
