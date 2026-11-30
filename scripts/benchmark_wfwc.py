"""Time identical WFWC shot batches with fixed Tsit5 and adaptive Cash–Karp."""

import argparse
import json
import os
from pathlib import Path
import platform
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("cpu", "gpu"))
    parser.add_argument("--workload", choices=("chapman", "jicamarca"), default="chapman")
    parser.add_argument("--firic-params", type=Path, default=Path("jro_ionogram/firic_params.npy"),
                        help="Jicamarca profile array from jro_ionogram.slurm --prepare")
    parser.add_argument("--shots", type=int, default=256, help="Shots per batch, per workload case")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--samples", type=int,
                        help="Fixed steps per full trace (default: 1000 for Chapman, 4000 for Jicamarca)")
    parser.add_argument("--max-trials", type=int, default=12000)
    parser.add_argument("--output", type=Path, help="Optional JSON timing report")
    args = parser.parse_args()
    jicamarca = args.workload == "jicamarca"
    samples = args.samples if args.samples is not None else (4000 if jicamarca else 1000)
    if min(args.shots, args.repeats, args.max_trials) < 1 or samples < 2:
        parser.error("shots, repeats and max-trials must be positive, and samples must be at least 2")

    if jicamarca and not args.firic_params.is_file():
        parser.error(f"{args.firic_params} is missing. Run bash scripts/jro_ionogram.slurm --prepare first.")

    os.environ["JAX_PLATFORMS"] = "cpu" if args.backend == "cpu" else "cuda"
    if args.backend == "cpu":
        from mpi4py import MPI

        comm = MPI.COMM_WORLD
        rank, ranks = comm.rank, comm.size
        mpi_library = MPI.Get_library_version().splitlines()[0].strip()
        expected_ranks = int(os.environ.get("RAYDEN_BENCH_RANKS", ranks))
        if ranks != expected_ranks:
            parser.error(f"MPI joined {ranks} of {expected_ranks} ranks. Check the MPICH launcher and mpi4py runtime.")
        if args.shots % ranks:
            parser.error("--shots must be divisible by the number of MPI ranks")
    else:
        comm = None
        rank, ranks = 0, 1
        mpi_library = None

    import jax
    import jax.numpy as jnp
    import numpy as np
    from RayDen.models.collisions import coll_3d_exp
    from diffrax import RESULTS
    from RayDen.models.density import chap, firic
    from RayDen.models.magnetic import B_dip_3d
    from RayDen.rt import CashKarpOptions, make_wfwc_tracer, parameterization

    try:
        device = jax.devices()[0]
    except (AssertionError, RuntimeError) as exc:
        parser.exit(1, f"Unable to initialize JAX {args.backend}: {exc}\n")

    shots_per_rank = args.shots // ranks
    shot_slice = slice(rank * shots_per_rank, (rank + 1) * shots_per_rank)
    adaptive = CashKarpOptions(max_steps=args.max_trials)
    magnetic = parameterization(B_dip_3d, (jnp.array([0., 0., 1.]),))
    if rank == 0:
        print(f"{args.backend} on {device.device_kind}, {ranks} rank(s), {args.shots} shots per batch", flush=True)

    def maximum(value):
        return value if comm is None else comm.allreduce(value, op=MPI.MAX)

    def total(value):
        return value if comm is None else comm.allreduce(value, op=MPI.SUM)

    def benchmark(density, collision, mode, shot_values, launch_altitude, duration, label):
        inputs = jax.device_put(shot_values[shot_slice])
        timings = {}
        endpoints = {}
        for name, options in (("fixed", None), ("adaptive", adaptive)):
            trace = make_wfwc_tracer(
                density, magnetic, collision, N_steps=samples, use_event=False,
                mode=mode, mode_switching=False, track_polarization=False, adaptive=options,
            )

            def shot(value):
                if jicamarca:
                    ray = trace.landing(value, launch_altitude, 90., 0., duration, 0.)
                    returned = ray.result == RESULTS.event_occurred
                    completed = returned | (ray.result == RESULTS.successful)
                    status = (ray.ts[-1], returned, completed)
                else:
                    ray = trace(5e6, h0=launch_altitude, theta=value, phi=0., T=duration)
                    status = ()
                return ray.ys, ray.stats["num_accepted_steps"], ray.stats["num_rejected_steps"], status

            batch = jax.jit(jax.vmap(shot))
            # Compile and synchronize before timing, keeping inputs on device.
            (position, wavevector), accepted, rejected, status = jax.device_get(batch(inputs))
            finite = np.isfinite(position).all(axis=(1, 2)) & np.isfinite(wavevector).all(axis=(1, 2))
            diagnostics = {}
            if jicamarca:
                times, returned, completed = status
                completed = completed & finite & np.isfinite(times)
                returned = returned & completed
                diagnostics["ground_returns"] = total(int(returned.sum()))
                diagnostics["solver_failures"] = total(int((~completed).sum()))
                endpoints[name] = (position[:, -1], times, returned, completed)
            else:
                if maximum(not finite.all()):
                    raise RuntimeError(f"{name} produced a nonfinite trajectory")
                endpoints[name] = position[:, -1]
            max_accepted = maximum(int(np.max(accepted)))
            max_rejected = maximum(int(np.max(rejected)))

            elapsed = []
            for _ in range(args.repeats):
                if comm is not None:
                    comm.Barrier()
                start = time.perf_counter()
                jax.block_until_ready(batch(inputs))
                elapsed.append(maximum(time.perf_counter() - start))

            timings[name] = {
                "batch_wall_seconds": elapsed,
                "mean_batch_wall_seconds": float(np.mean(elapsed)),
                "mean_wall_seconds_per_shot": float(np.mean(elapsed) / args.shots),
                "max_accepted_steps": max_accepted,
                "max_rejected_steps": max_rejected,
                **diagnostics,
            }
            if rank == 0:
                line = f"{label}{name:8} {timings[name]['mean_wall_seconds_per_shot']:.6g} s/shot"
                if diagnostics:
                    line += f", {diagnostics['ground_returns']} returns, {diagnostics['solver_failures']} failures"
                print(line, flush=True)

        if jicamarca:
            fixed_pos, fixed_t, fixed_return, fixed_ok = endpoints["fixed"]
            adaptive_pos, adaptive_t, adaptive_return, adaptive_ok = endpoints["adaptive"]
            both_ok = fixed_ok & adaptive_ok
            matched = both_ok & (fixed_return == adaptive_return)
            both_return = matched & fixed_return
            separation = np.linalg.norm(fixed_pos[matched] - adaptive_pos[matched], axis=1)
            delay_error = maximum(float(np.abs(fixed_t[both_return] - adaptive_t[both_return]).max(initial=0.)))
            comparison = {
                "matched_outcomes": total(int(matched.sum())),
                "return_classification_disagreements": total(int((both_ok & ~matched).sum())),
                "max_ground_return_delay_difference_s": delay_error if total(int(both_return.sum())) else None,
                "max_endpoint_separation_m": maximum(float(separation.max(initial=0.)))
                if total(int(matched.sum())) else None,
            }
        else:
            separation = np.linalg.norm(endpoints["fixed"] - endpoints["adaptive"], axis=1)
            comparison = {"max_endpoint_separation_m": maximum(float(separation.max()))}
        return {**comparison, "timings": timings}

    report = {
        "workload": args.workload,
        "backend": args.backend,
        "device": device.device_kind,
        "host": platform.node(),
        "jax_version": jax.__version__,
        "mpi_library": mpi_library,
        "mpi_ranks": ranks,
        "shots_per_batch": args.shots,
        "shots_per_rank": shots_per_rank,
        "adaptive_options": vars(adaptive),
    }

    if jicamarca:
        profiles = np.load(args.firic_params, allow_pickle=False)
        if profiles.shape != (2, 9) or not np.isfinite(profiles).all():
            parser.error("--firic-params must contain two finite 9-parameter FIRIC rows for noon and midnight")
        frequencies = np.linspace(1e6, 12e6, args.shots)
        collision = parameterization(coll_3d_exp, (1e5, 90e3, 15e3, 1.))
        cases = {}
        for hour, params in zip((12, 0), profiles):
            density = parameterization(firic, tuple(params))
            for mode in ("O", "X"):
                label = f"{hour:02d}:00 LT {mode} "
                cases[f"{hour:02d}_LT_{mode}"] = benchmark(density, collision, mode, frequencies, 0., 8e-3, label)
        report.update(
            firic_params=profiles.tolist(), date="2015-01-15",
            frequency_range_hz=[float(frequencies[0]), float(frequencies[-1])],
            launch_altitude_m=0., elevation_deg=90., duration_s=8e-3,
            saved_samples=1, fixed_step_s=8e-3 / samples, cases=cases,
        )
    else:
        def chapman(r, params):
            # The Haystack x-z profile, embedded in RayDen's 3D WFWC tracer.
            base, slopes = params
            return chap(r, tuple(value + slope * r[0] for value, slope in zip(base, slopes)))

        density = parameterization(chapman, ((1e11, 110e3, 7e3), (2e4, 0.005, 0.0014)))
        collision = parameterization(coll_3d_exp, (2e6, 100e3, 35e3, 10.))
        angles = np.linspace(10., 80., args.shots)
        report.update(
            saved_samples=samples, frequency_hz=5e6, launch_altitude_m=10., duration_s=5e-3,
            fixed_step_s=5e-3 / samples, **benchmark(density, collision, "O", angles, 10., 5e-3, ""),
        )

    if rank == 0:
        output = json.dumps(report, indent=2)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(output + "\n")
        print(output, flush=True)


if __name__ == "__main__":
    main()
