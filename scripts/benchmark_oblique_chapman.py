"""Benchmark a bistatic WFWC inversion for Chapman density and launch angles."""

from dataclasses import asdict
import json
import time

import numpy as np

from RayDen.coordinates import receiver_position
from RayDen.models.density import chap
from RayDen.rt import CashKarpOptions, find_launch_solutions, make_wfwc_tracer, parameterization
from RayDen.tomography import TomographyOptions, solve_tomography
from RayDen.tomography.vertical import PROFILES, _backgrounds

from benchmark_vertical_chapman import INITIAL, TRUTH, benchmark_args, benchmark_parser, run_benchmark


GEOMETRY = dict(tx_lon=-71.49, tx_lat=42.62, rx_lon=-72.29, rx_lat=43.7)
LAUNCH_ALT_M = 10.
TARGET_TOLERANCE_M = 10.


def search_launch_angles(parameters, frequencies_hz, geometry, *, n_steps,
                         t_max_ms, mode, dipole_scale, adaptive):
    receiver = receiver_position(
        geometry["tx_lon"], geometry["tx_lat"], geometry["rx_lon"], geometry["rx_lat"],
    )
    tracer = make_wfwc_tracer(
        parameterization(chap, np.asarray(parameters)), *_backgrounds(dipole_scale),
        N_steps=n_steps, use_event=False, mode=mode, track_polarization=False,
        adaptive=adaptive,
    )
    solutions = find_launch_solutions(
        tracer, frequencies_hz, receiver_r=receiver, launch_alt_m=LAUNCH_ALT_M,
        t_max=t_max_ms * 1e-3, target_tolerance_m=TARGET_TOLERANCE_M,
        elevation_tolerance_deg=1e-5,
    )
    reached = np.asarray([solution["target_reached"] for solution in solutions])
    return {
        key: np.asarray([solution[key] for solution in solutions])[reached]
        for key in ("frequency_hz", "arrival_time_s", "elevation_deg", "azimuth_deg",
                    "total_miss_m")
    }


def oblique_observations(frequencies_hz, *, n_steps, t_max_ms, mode, dipole_scale, adaptive):
    observations = search_launch_angles(
        TRUTH, frequencies_hz, GEOMETRY, n_steps=n_steps, t_max_ms=t_max_ms,
        mode=mode, dipole_scale=dipole_scale, adaptive=adaptive,
    )
    return dict(
        **observations, **GEOMETRY, model="chapman", n_steps=n_steps, t_max_ms=t_max_ms,
        mode=mode, dipole_scale=dipole_scale, adaptive_options=json.dumps(asdict(adaptive)),
    )


def fit_oblique_observations(observation_file, initial_parameters, *, max_steps):
    with np.load(observation_file, allow_pickle=False) as observations:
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
    adaptive = CashKarpOptions(**json.loads(adaptive_options))
    print("Searching for launch angles in the initial Chapman profile")
    started = time.perf_counter()
    initial = search_launch_angles(
        initial_parameters, frequencies, geometry, n_steps=n_steps, t_max_ms=t_max_ms,
        mode=mode, dipole_scale=dipole_scale, adaptive=adaptive,
    )
    launch_search_seconds = time.perf_counter() - started
    if not np.array_equal(initial["frequency_hz"], frequencies):
        missing = np.setdiff1d(frequencies, initial["frequency_hz"]) / 1e6
        raise ValueError(f"No initial launch solution for {missing.size} frequencies, first at {missing[0]:g} MHz")

    # The solver samples its output density on these axes and traces using chap directly.
    geometry.update(
        lon=sorted([geometry["tx_lon"], geometry["rx_lon"]]),
        lat=sorted([geometry["tx_lat"], geometry["rx_lat"]]),
        altitude_km=np.arange(0., 801.),
    )
    options = TomographyOptions(
        n_steps=n_steps, t_max_ms=t_max_ms, max_steps=max_steps, launch_alt_km=LAUNCH_ALT_M / 1e3,
        adaptive=adaptive, wfwc_mode=mode, density_mode="parameterization",
        fit_launch_angles=True, horizontal_scale_km=0.1, vertical_scale_km=0.1,
    )
    magnetic, collision = _backgrounds(dipole_scale)
    result = solve_tomography(
        geometry, frequencies, times, truth_elevations, truth_azimuths, initial_parameters,
        initial_elevations=initial["elevation_deg"], initial_azimuths=initial["azimuth_deg"],
        options=options, density_func=chap, parameter_names=PROFILES["chapman"][1],
        magnetic=magnetic, collision=collision, logger=print,
    )
    return dict(
        model="chapman", mode=mode, dipole_scale=dipole_scale, adaptive_options=adaptive_options,
        initial_launch_search_wall_seconds=launch_search_seconds, **result.data,
    )


def main():
    args = benchmark_args(benchmark_parser(__doc__, "oblique_chapman", vertical=False))
    run_benchmark(
        args, TRUTH, INITIAL, (4., 12.), generate=oblique_observations,
        fit_worker=fit_oblique_observations,
        metadata={"geometry_deg": GEOMETRY, "launch_alt_m": LAUNCH_ALT_M,
                  "launch_tolerance_m": TARGET_TOLERANCE_M},
    )


if __name__ == "__main__":
    main()
