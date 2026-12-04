"""Benchmark one shot count and launch mode of a vertical Chapman inversion."""

import argparse
from dataclasses import asdict, replace
import json
import math
import os
from pathlib import Path
import time

import jax
import numpy as np

from RayDen.constants import B_E, R_E, e, eps0, me
from RayDen.tomography.vertical import VERTICAL_ADAPTIVE, vertical_observations
from vertical_tomography import fit_observations


TRUTH = (4e12, 250e3, 40e3)
INITIAL = (3.98e12, 249.5e3, 40.1e3)
DIPOLE_SCALE = 0.25
FREQUENCY_MIN_MHZ = 1.
FREQUENCY_MAX_MHZ = 12.


def cutoff_reference_mhz(parameters):
    """Collisionless parallel-propagation cutoff frequencies at the density peak."""
    peak_density, peak_height, _ = parameters
    plasma = math.sqrt(peak_density * e**2 / (eps0 * me)) / (2 * math.pi * 1e6)
    field = 2 * B_E * DIPOLE_SCALE * (R_E / (R_E + peak_height))**3
    gyro = e * field / (me * 2 * math.pi * 1e6)
    center = math.hypot(plasma, gyro / 2)
    return {"plasma": plasma, "lower": center - gyro / 2, "upper": center + gyro / 2}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shots", type=int, required=True)
    parser.add_argument("--mode", choices=("O", "X"), required=True)
    parser.add_argument("--n-steps", type=int, default=4000, help="Saved trajectory samples per ray")
    parser.add_argument("--max-ray-trials", type=int, default=VERTICAL_ADAPTIVE.max_steps)
    parser.add_argument("--t-max-ms", type=float, default=8.)
    parser.add_argument("--max-steps", type=int, default=5, help="Optimizer iteration limit")
    parser.add_argument("--generation-batch-size", type=int, default=32)
    job_id = os.environ.get("SLURM_ARRAY_JOB_ID") or os.environ.get("SLURM_JOB_ID") or "local"
    parser.add_argument("--output-dir", type=Path,
                        default=Path("timings/vertical_chapman") / job_id)
    args = parser.parse_args()
    if min(args.shots, args.n_steps) < 2 or min(args.max_steps, args.generation_batch_size) < 1:
        parser.error("shots and n-steps must be at least 2; max-steps and generation-batch-size must be positive")
    if args.max_ray_trials < 1:
        parser.error("max-ray-trials must be positive")
    adaptive = replace(VERTICAL_ADAPTIVE, max_steps=args.max_ray_trials)

    output = args.output_dir / f"{args.mode.lower()}-{args.shots}"
    output.mkdir(parents=True, exist_ok=True)
    report_path = output / "timing.json"
    observation_path = output / "observations.npz"
    fit_path = output / "fit.npz"
    frequencies = np.linspace(FREQUENCY_MIN_MHZ * 1e6, FREQUENCY_MAX_MHZ * 1e6, args.shots)
    timings = {}
    report = {
        "status": "running",
        "stage": "setup",
        "initial_mode": args.mode,
        "requested_shots": args.shots,
        "frequency_range_mhz": [FREQUENCY_MIN_MHZ, FREQUENCY_MAX_MHZ],
        "truth_parameters": TRUTH,
        "initial_parameters": INITIAL,
        "dipole_scale": DIPOLE_SCALE,
        "truth_reference_cutoff_mhz": cutoff_reference_mhz(TRUTH),
        "initial_reference_cutoff_mhz": cutoff_reference_mhz(INITIAL),
        "saved_samples": args.n_steps,
        "integrator": "adaptive Cash–Karp",
        "adaptive_options": asdict(adaptive),
        "trace_duration_ms": args.t_max_ms,
        "optimizer_iteration_limit": args.max_steps,
        "generation_batch_size": args.generation_batch_size,
        "jax_version": jax.__version__,
        "timings_seconds": timings,
    }
    started = time.perf_counter()
    stage_started = started

    def write_report():
        temporary = report_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        temporary.replace(report_path)

    def start_stage(name):
        nonlocal stage_started
        report["stage"] = name
        report["stage_started_unix_seconds"] = time.time()
        write_report()
        stage_started = time.perf_counter()

    try:
        write_report()
        lower_cutoff = min(report["truth_reference_cutoff_mhz"]["lower"],
                           report["initial_reference_cutoff_mhz"]["lower"])
        if lower_cutoff <= FREQUENCY_MAX_MHZ:
            raise ValueError("Both Chapman profiles must have a lower reference cutoff above 12 MHz")
        device = jax.devices()[0]
        report.update(backend=device.platform, device=device.device_kind)
        print(f"{args.mode} launch, {args.shots} shots, {device.device_kind}", flush=True)

        start_stage("observation_generation")
        observations = vertical_observations(
            "chapman", TRUTH, frequencies, n_steps=args.n_steps, t_max_ms=args.t_max_ms,
            mode=args.mode, dipole_scale=DIPOLE_SCALE, batch_size=args.generation_batch_size,
            adaptive=adaptive,
        )
        timings["observation_generation_including_compilation"] = time.perf_counter() - stage_started
        report["ground_returns"] = len(observations["arrival_time_s"])
        np.savez(observation_path, **observations, requested_frequency_hz=frequencies,
                 truth_parameters=TRUTH)
        if not np.array_equal(observations["frequency_hz"], frequencies):
            report["missing_frequencies_mhz"] = (frequencies[~np.isin(
                frequencies, observations["frequency_hz"])] / 1e6).tolist()
            raise ValueError(f"Only {report['ground_returns']}/{args.shots} frequencies returned")

        start_stage("inversion")
        fit = fit_observations(observation_path, INITIAL, max_steps=args.max_steps)
        timings["inversion_including_setup_and_diagnostics"] = time.perf_counter() - stage_started
        step_times = np.asarray(fit["optimizer_step_wall_seconds"])
        timings["optimizer_including_compilation"] = float(fit["optimizer_wall_seconds"])
        timings["optimizer_steps"] = step_times.tolist()
        if step_times.size:
            timings["first_optimizer_step_including_compilation"] = float(step_times[0])
        if step_times.size > 1:
            mean_step = float(np.mean(step_times[1:]))
            timings["mean_optimizer_step_after_first"] = mean_step
            timings["mean_optimizer_step_after_first_per_shot"] = mean_step / args.shots

        report["optimizer_status"] = fit["optimizer_result"]
        report["optimizer_iterations"] = len(step_times)
        start_stage("save_fit")
        np.savez(fit_path, **fit)
        report.update(status="complete", stage="complete")
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        timings["elapsed_in_failed_stage"] = time.perf_counter() - stage_started
        raise
    finally:
        timings["total"] = time.perf_counter() - started
        write_report()
        print(f"Timing report: {report_path}", flush=True)


if __name__ == "__main__":
    main()
