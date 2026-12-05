"""Fit a vertical WFWC profile to an observation archive."""

import argparse
import json
from pathlib import Path

import numpy as np

from RayDen.rt import CashKarpOptions
from RayDen.tomography import TomographyOptions
from RayDen.tomography.vertical import solve_vertical_tomography


def fit_observations(observation_file, initial_parameters, *, max_steps,
                     regularization_weight=1., logger=print,
                     ray_batch_size=TomographyOptions.ray_batch_size):
    """Read a vertical observation archive and return the fit data."""
    with np.load(observation_file, allow_pickle=False) as observations:
        model = str(observations["model"].item())
        frequencies = observations["frequency_hz"]
        times = observations["arrival_time_s"]
        mode = str(observations.get("mode", np.array("O")).item())
        dipole_scale = float(observations.get("dipole_scale", np.array(1.)).item())
        adaptive_options = str(observations.get("adaptive_options", np.array("null")).item())
        settings = json.loads(adaptive_options)
        adaptive = CashKarpOptions(**settings) if settings is not None else None
        options = TomographyOptions(
            n_steps=int(observations["n_steps"].item()),
            t_max_ms=float(observations["t_max_ms"].item()),
            max_steps=max_steps, regularization_weight=regularization_weight,
            wfwc_mode=mode,
            ray_batch_size=ray_batch_size,
        )
    result = solve_vertical_tomography(
        model, frequencies, times, initial_parameters, options=options,
        logger=logger, dipole_scale=dipole_scale, adaptive=adaptive,
    )
    return dict(model=model, mode=mode, dipole_scale=dipole_scale,
                adaptive_options=adaptive_options, **result.data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observations", required=True, type=Path)
    initial = parser.add_mutually_exclusive_group(required=True)
    initial.add_argument("--initial", nargs="+", type=float, metavar="VALUE")
    initial.add_argument("--initial-file", type=Path, help="NumPy .npy parameter vector")
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--regularization-weight", type=float, default=1.)
    parser.add_argument("--ray-batch-size", type=int, default=TomographyOptions.ray_batch_size)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    try:
        initial_parameters = args.initial if args.initial_file is None else np.load(args.initial_file, allow_pickle=False)
        result = fit_observations(
            args.observations, initial_parameters, max_steps=args.max_steps,
            regularization_weight=args.regularization_weight,
            ray_batch_size=args.ray_batch_size,
        )
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as output:
        np.savez(output, **result)
    print(f"Saved fit to {args.output}")
    print(result["parameters"])


if __name__ == "__main__":
    main()
