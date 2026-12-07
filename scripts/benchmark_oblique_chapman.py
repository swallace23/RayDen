"""Benchmark a bistatic WFWC inversion for Chapman density and launch angles."""

from argparse import Namespace
from dataclasses import asdict, replace
from functools import partial
import json
import time

import jax
import numpy as np

from RayDen.coordinates import receiver_position
from RayDen.rt import CashKarpOptions, find_launch_solutions, make_wfwc_tracer, parameterization
from RayDen.tomography import TomographyOptions, solve_tomography
from RayDen.tomography.vertical import PROFILES, VERTICAL_ADAPTIVE, _backgrounds

from benchmark_vertical_chapman import (
    DIPOLE_SCALE, INITIAL, TRUTH, benchmark_args, benchmark_parser, run_benchmark,
)


GEOMETRY = dict(tx_lon=-71.49, tx_lat=42.62, rx_lon=-72.29, rx_lat=43.7)
LAUNCH_ALT_M = 10.
TARGET_TOLERANCE_M = 10.
FREQUENCY_RANGE_MHZ = (4., 12.)
RAY_FIELDS = ("frequency_hz", "arrival_time_s", "elevation_deg", "azimuth_deg", "total_miss_m")


def search_launch_angles(parameters, frequencies_hz, geometry, *, n_steps,
                         t_max_ms, mode, dipole_scale, adaptive,
                         target_tolerance_m=TARGET_TOLERANCE_M, reuse_range_slope=False,
                         model="chapman"):
    receiver = receiver_position(
        geometry["tx_lon"], geometry["tx_lat"], geometry["rx_lon"], geometry["rx_lat"],
    )
    tracer = make_wfwc_tracer(
        parameterization(PROFILES[model][0], np.asarray(parameters)), *_backgrounds(dipole_scale),
        N_steps=n_steps, use_event=False, mode=mode, track_polarization=False,
        adaptive=adaptive,
    )
    solutions = find_launch_solutions(
        tracer, frequencies_hz, receiver_r=receiver, launch_alt_m=LAUNCH_ALT_M,
        t_max=t_max_ms * 1e-3, target_tolerance_m=target_tolerance_m,
        elevation_tolerance_deg=min(1e-5, target_tolerance_m * 1e-6),
        reuse_range_slope=reuse_range_slope,
    )
    reached = np.asarray([solution["target_reached"] for solution in solutions])
    return {
        key: np.asarray([solution[key] for solution in solutions])[reached]
        for key in RAY_FIELDS
    }


def oblique_observations(frequencies_hz, *, n_steps, t_max_ms, mode, dipole_scale, adaptive,
                         target_tolerance_m=TARGET_TOLERANCE_M, model="chapman", truth=TRUTH):
    observations = search_launch_angles(
        truth, frequencies_hz, GEOMETRY, n_steps=n_steps, t_max_ms=t_max_ms, model=model,
        mode=mode, dipole_scale=dipole_scale, adaptive=adaptive,
        target_tolerance_m=target_tolerance_m,
    )
    return dict(
        **observations, **GEOMETRY, model=model, n_steps=n_steps, t_max_ms=t_max_ms,
        mode=mode, dipole_scale=dipole_scale, adaptive_options=json.dumps(asdict(adaptive)),
    )


def require_launch_grid(launch, frequencies, profile):
    missing = np.setdiff1d(frequencies, launch["frequency_hz"]) / 1e6
    if missing.size:
        raise ValueError(f"No {profile} launch solution for {missing.size} frequencies, "
                         f"first at {missing[0]:g} MHz")
    if not np.array_equal(launch["frequency_hz"], frequencies):
        raise ValueError(f"{profile.capitalize()} launch solutions do not match the frequency grid")


def fit_oblique_observations(observation_file, initial_parameters, *, max_steps,
                             initial_launch_tolerance_m=TARGET_TOLERANCE_M,
                             ray_batch_size=TomographyOptions.ray_batch_size):
    with np.load(observation_file, allow_pickle=False) as observations:
        model = observations["model"].item() if "model" in observations else "chapman"
        geometry = {key: float(observations[key].item()) for key in GEOMETRY}
        frequencies = observations["frequency_hz"]
        times = observations["arrival_time_s"]
        truth_elevations = observations["elevation_deg"]
        truth_azimuths = observations["azimuth_deg"]
        n_steps = int(observations["n_steps"].item())
        t_max_ms = float(observations["t_max_ms"].item())
        mode = str(observations["mode"].item())
        dipole_scale = float(observations["dipole_scale"].item())
        adaptive_options = str(observations["adaptive_options"].item())
        initial_elevations = observations.get("initial_elevation_deg")
        initial_azimuths = observations.get("initial_azimuth_deg")
    adaptive = CashKarpOptions(**json.loads(adaptive_options))
    if initial_elevations is None or initial_azimuths is None:
        print(f"Searching for launch angles in the initial {model} profile")
        started = time.perf_counter()
        initial = search_launch_angles(
            initial_parameters, frequencies, geometry, n_steps=n_steps, t_max_ms=t_max_ms,
            mode=mode, dipole_scale=dipole_scale, adaptive=adaptive, reuse_range_slope=True,
            target_tolerance_m=initial_launch_tolerance_m, model=model,
        )
        launch_search_seconds = time.perf_counter() - started
        require_launch_grid(initial, frequencies, "initial")
        initial_elevations = initial["elevation_deg"]
        initial_azimuths = initial["azimuth_deg"]
    else:
        launch_search_seconds = 0.

    # The solver samples its output density on these axes and traces the fitted profile directly.
    geometry.update(
        lon=sorted([geometry["tx_lon"], geometry["rx_lon"]]),
        lat=sorted([geometry["tx_lat"], geometry["rx_lat"]]),
        altitude_km=np.arange(0., 801.),
    )
    options = TomographyOptions(
        n_steps=n_steps, t_max_ms=t_max_ms, max_steps=max_steps, launch_alt_km=LAUNCH_ALT_M / 1e3,
        adaptive=adaptive, wfwc_mode=mode, density_mode="parameterization",
        fit_launch_angles=True, horizontal_scale_km=0.1, vertical_scale_km=0.1,
        ray_batch_size=ray_batch_size,
    )
    magnetic, collision = _backgrounds(dipole_scale)
    density_func, parameter_names = PROFILES[model]
    result = solve_tomography(
        geometry, frequencies, times, truth_elevations, truth_azimuths, initial_parameters,
        initial_elevations=initial_elevations, initial_azimuths=initial_azimuths,
        options=options, density_func=density_func, parameter_names=parameter_names,
        magnetic=magnetic, collision=collision, logger=print,
    )
    return dict(
        model=model, mode=mode, dipole_scale=dipole_scale, adaptive_options=adaptive_options,
        initial_launch_search_wall_seconds=launch_search_seconds, **result.data,
    )


def select_observations(observations, indices, _frequencies_hz, **_):
    per_ray_fields = (*RAY_FIELDS, "initial_elevation_deg", "initial_azimuth_deg")
    subset = {**observations, "master_frequency_index": indices}
    for key in per_ray_fields:
        subset[key] = observations[key][indices]
    return subset


def run_nested_sweep(args, metadata):
    min_mhz, max_mhz = FREQUENCY_RANGE_MHZ
    frequencies = np.linspace(min_mhz * 1e6, max_mhz * 1e6, args.shots)
    adaptive = replace(VERTICAL_ADAPTIVE, max_steps=args.max_ray_trials)
    trace_options = dict(n_steps=args.n_steps, t_max_ms=args.t_max_ms, mode=args.mode,
                         dipole_scale=DIPOLE_SCALE, adaptive=adaptive)
    print(f"Generating {args.shots} {args.mode}-mode truth rays "
          f"at {args.launch_tolerance_m:g} m receiver tolerance")
    started = time.perf_counter()
    observations = oblique_observations(
        frequencies, **trace_options, target_tolerance_m=args.launch_tolerance_m,
    )
    truth_search_seconds = time.perf_counter() - started
    require_launch_grid(observations, frequencies, "truth")
    print(f"Searching {args.shots} initial launch angles on the same grid")
    started = time.perf_counter()
    initial = search_launch_angles(
        INITIAL, frequencies, GEOMETRY, **trace_options, reuse_range_slope=True,
        target_tolerance_m=args.initial_launch_tolerance_m,
    )
    initial_search_seconds = time.perf_counter() - started
    require_launch_grid(initial, frequencies, "initial")
    observations.update(initial_elevation_deg=initial["elevation_deg"],
                        initial_azimuth_deg=initial["azimuth_deg"])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    master_path = args.output_dir / f"{args.mode.lower()}-master.npz"
    temporary = master_path.with_suffix(".tmp.npz")
    np.savez(temporary, **observations, requested_frequency_hz=frequencies,
             truth_parameters=TRUTH, initial_parameters=INITIAL,
             launch_tolerance_m=args.launch_tolerance_m)
    temporary.replace(master_path)
    metadata = {
        **metadata,
        "master_observation_file": master_path.name,
        "master_shots": args.shots,
        "master_truth_launch_search_seconds": truth_search_seconds,
        "master_initial_launch_search_seconds": initial_search_seconds,
    }

    # Thin each larger subset to keep both band edges and cover the full band.
    indices = np.arange(args.shots)
    subsets = {}
    for count in reversed(args.nested_shot_counts):
        indices = indices[np.rint(np.linspace(0, indices.size - 1, count)).astype(int)]
        subsets[count] = indices

    for count in args.nested_shot_counts:
        indices = subsets[count]
        run_args = Namespace(**{**vars(args), "shots": count})
        # Each fit compiles for a different Jacobian shape.
        jax.clear_caches()
        run_benchmark(
            run_args, TRUTH, INITIAL, FREQUENCY_RANGE_MHZ,
            generate=partial(select_observations, observations, indices),
            fit_worker=fit_oblique_observations, metadata=metadata,
            frequencies_hz=frequencies[indices],
        )


def main():
    parser = benchmark_parser(__doc__, "oblique_chapman", vertical=False)
    parser.add_argument("--launch-tolerance-m", type=float, default=TARGET_TOLERANCE_M,
                        help="Receiver miss tolerance for synthetic truth rays")
    parser.add_argument("--initial-launch-tolerance-m", type=float, default=TARGET_TOLERANCE_M,
                        help="Receiver miss tolerance for the initial launch-angle search")
    parser.add_argument("--nested-shot-counts", type=int, nargs="+",
                        help="Fit these increasing counts from one master grid of --shots rays")
    args = benchmark_args(parser)
    if not np.isfinite(args.launch_tolerance_m) or args.launch_tolerance_m <= 0:
        parser.error("--launch-tolerance-m must be finite and positive")
    if not np.isfinite(args.initial_launch_tolerance_m) or args.initial_launch_tolerance_m <= 0:
        parser.error("--initial-launch-tolerance-m must be finite and positive")
    metadata = {"geometry_deg": GEOMETRY, "launch_alt_m": LAUNCH_ALT_M,
                "launch_tolerance_m": args.launch_tolerance_m,
                "initial_launch_tolerance_m": args.initial_launch_tolerance_m}
    if args.nested_shot_counts:
        counts = args.nested_shot_counts
        if counts != sorted(set(counts)) or counts[0] < 2 or counts[-1] != args.shots:
            parser.error("--nested-shot-counts must be increasing from at least 2 up to --shots")
        run_nested_sweep(args, metadata)
        return

    run_benchmark(
        args, TRUTH, INITIAL, FREQUENCY_RANGE_MHZ,
        generate=partial(oblique_observations, target_tolerance_m=args.launch_tolerance_m),
        fit_worker=partial(fit_oblique_observations,
                           initial_launch_tolerance_m=args.initial_launch_tolerance_m),
        metadata=metadata,
    )


if __name__ == "__main__":
    main()
