"""Generate a synthetic vertical-incidence WFWC observation archive."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from RayDen.tomography.vertical import PROFILES, VERTICAL_ADAPTIVE, vertical_observations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=PROFILES)
    profile = parser.add_mutually_exclusive_group(required=True)
    profile.add_argument("--truth", nargs="+", type=float, metavar="VALUE")
    profile.add_argument("--truth-file", type=Path, help="NumPy .npy parameter vector")
    parser.add_argument("--frequencies-mhz", nargs="+", required=True, type=float)
    parser.add_argument("--n-steps", type=int, default=4000, help="Saved trajectory samples per ray")
    parser.add_argument("--max-ray-trials", type=int, default=VERTICAL_ADAPTIVE.max_steps)
    parser.add_argument("--t-max-ms", type=float, default=8.)
    parser.add_argument("--mode", choices=("O", "X"), default="O")
    parser.add_argument("--dipole-scale", type=float, default=1.)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    try:
        adaptive = replace(VERTICAL_ADAPTIVE, max_steps=args.max_ray_trials)
        parameters = args.truth if args.truth_file is None else np.load(args.truth_file, allow_pickle=False)
        observations = vertical_observations(
            args.model, parameters, np.asarray(args.frequencies_mhz) * 1e6,
            n_steps=args.n_steps, t_max_ms=args.t_max_ms,
            mode=args.mode, dipole_scale=args.dipole_scale, adaptive=adaptive,
        )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as output:
        np.savez(output, **observations)
    print(f"Saved {len(observations['arrival_time_s'])}/{len(args.frequencies_mhz)} ground returns to {args.output}")


if __name__ == "__main__":
    main()
