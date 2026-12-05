"""Benchmark one shot count and launch mode of a vertical Chapman inversion."""

import argparse
from dataclasses import asdict, replace
from functools import partial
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


def benchmark_parser(description, experiment, *, vertical=True):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--shots", type=int, required=True)
    parser.add_argument("--mode", choices=("O", "X"), required=True)
    parser.add_argument("--n-steps", type=int, default=4000, help="Saved trajectory samples per ray")
    parser.add_argument("--max-ray-trials", type=int, default=VERTICAL_ADAPTIVE.max_steps)
    parser.add_argument("--t-max-ms", type=float, default=8.)
    parser.add_argument("--max-steps", type=int, default=5, help="Optimizer iteration limit")
    parser.add_argument("--ray-batch-size", type=int,
                        help="Maximum rays traced together during inversion (default: 64)")
    if vertical:
        parser.add_argument("--generation-batch-size", type=int, default=32)
    job_id = os.environ.get("SLURM_ARRAY_JOB_ID") or os.environ.get("SLURM_JOB_ID") or "local"
    parser.add_argument("--output-dir", type=Path,
                        default=Path("timings") / experiment / job_id)
    return parser


def benchmark_args(parser):
    args = parser.parse_args()
    if min(args.shots, args.n_steps) < 2 or args.max_steps < 1:
        parser.error("shots and n-steps must be at least 2 and max-steps must be positive")
    if getattr(args, "generation_batch_size", 1) < 1:
        parser.error("generation-batch-size must be positive")
    if args.ray_batch_size is not None and args.ray_batch_size < 1:
        parser.error("ray-batch-size must be positive")
    if args.max_ray_trials < 1:
        parser.error("max-ray-trials must be positive")
    if not math.isfinite(args.t_max_ms) or args.t_max_ms <= 0:
        parser.error("t-max-ms must be finite and positive")
    return args


def run_benchmark(args, truth, initial, frequency_range_mhz, *, generate,
                  fit_worker=fit_observations, metadata=None, minimum_cutoff_mhz=None,
                  frequencies_hz=None):
    """Generate observations, run the inversion, and write the benchmark artifacts."""
    adaptive = replace(VERTICAL_ADAPTIVE, max_steps=args.max_ray_trials)

    min_mhz, max_mhz = frequency_range_mhz
    frequencies = (np.linspace(min_mhz * 1e6, max_mhz * 1e6, args.shots)
                   if frequencies_hz is None else np.asarray(frequencies_hz))
    if frequencies.shape != (args.shots,):
        raise ValueError("Frequency grid must have one entry per shot")

    output = args.output_dir / f"{args.mode.lower()}-{args.shots}"
    output.mkdir(parents=True, exist_ok=True)
    report_path = output / "timing.json"
    observation_path = output / "observations.npz"
    fit_path = output / "fit.npz"
    timings = {}
    report = {
        "status": "running",
        "stage": "setup",
        "initial_mode": args.mode,
        "requested_shots": args.shots,
        "frequency_range_mhz": frequency_range_mhz,
        "truth_parameters": truth,
        "initial_parameters": initial,
        "dipole_scale": DIPOLE_SCALE,
        "saved_samples": args.n_steps,
        "integrator": "adaptive Cash–Karp",
        "adaptive_options": asdict(adaptive),
        "trace_duration_ms": args.t_max_ms,
        "optimizer_iteration_limit": args.max_steps,
        "jax_version": jax.__version__,
        "timings_seconds": timings,
    }
    if hasattr(args, "generation_batch_size"):
        report["generation_batch_size"] = args.generation_batch_size
    fit_options = {"max_steps": args.max_steps}
    ray_batch_size = getattr(args, "ray_batch_size", None)
    if ray_batch_size is not None:
        fit_options["ray_batch_size"] = ray_batch_size
        report["ray_batch_size"] = ray_batch_size
    if metadata is not None:
        report.update(metadata)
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
        if minimum_cutoff_mhz is not None and minimum_cutoff_mhz <= max_mhz:
            raise ValueError(f"Both Chapman profiles must have a lower reference cutoff above {max_mhz:g} MHz")
        device = jax.devices()[0]
        report.update(backend=device.platform, device=device.device_kind)
        print(f"{args.mode} launch, {args.shots} shots, {device.device_kind}", flush=True)

        start_stage("observation_generation")
        observations = generate(
            frequencies, n_steps=args.n_steps, t_max_ms=args.t_max_ms,
            mode=args.mode, dipole_scale=DIPOLE_SCALE,
            adaptive=adaptive,
        )
        timings["observation_generation_including_compilation"] = time.perf_counter() - stage_started
        report["ground_returns"] = len(observations["arrival_time_s"])
        np.savez(observation_path, **observations, requested_frequency_hz=frequencies,
                 truth_parameters=truth)
        if not np.array_equal(observations["frequency_hz"], frequencies):
            report["missing_frequencies_mhz"] = (frequencies[~np.isin(
                frequencies, observations["frequency_hz"])] / 1e6).tolist()
            raise ValueError(f"Only {report['ground_returns']}/{args.shots} frequencies returned")

        start_stage("inversion")
        fit = fit_worker(observation_path, initial, **fit_options)
        timings["inversion_including_setup_and_diagnostics"] = time.perf_counter() - stage_started
        if "initial_launch_search_wall_seconds" in fit:
            timings["initial_launch_search_including_compilation"] = fit["initial_launch_search_wall_seconds"]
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
        for key in ("ray_batch_size", "optimizer_linear_solver"):
            if key in fit:
                report[key] = fit[key]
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


def main():
    args = benchmark_args(benchmark_parser(__doc__, "vertical_chapman"))
    cutoffs = {
        "truth_reference_cutoff_mhz": cutoff_reference_mhz(TRUTH),
        "initial_reference_cutoff_mhz": cutoff_reference_mhz(INITIAL),
    }
    run_benchmark(
        args, TRUTH, INITIAL, (FREQUENCY_MIN_MHZ, FREQUENCY_MAX_MHZ),
        generate=partial(vertical_observations, "chapman", TRUTH,
                         batch_size=args.generation_batch_size),
        metadata=cutoffs,
        minimum_cutoff_mhz=min(cutoff["lower"] for cutoff in cutoffs.values()),
    )


if __name__ == "__main__":
    main()
