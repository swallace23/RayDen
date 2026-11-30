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
    parser.add_argument("--shots", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--max-trials", type=int, default=12000)
    parser.add_argument("--output", type=Path, help="Optional JSON timing report")
    args = parser.parse_args()
    if min(args.shots, args.repeats, args.max_trials) < 1 or args.samples < 2:
        parser.error("shots, repeats and max-trials must be positive, and samples must be at least 2")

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
    from RayDen.models.density import chap
    from RayDen.models.magnetic import B_dip_3d
    from RayDen.rt import CashKarpOptions, make_wfwc_tracer, parameterization

    try:
        device = jax.devices()[0]
    except (AssertionError, RuntimeError) as exc:
        parser.exit(1, f"Unable to initialize JAX {args.backend}: {exc}\n")

    def chapman(r, params):
        # The Haystack x-z profile, embedded in RayDen's 3D WFWC tracer.
        base, slopes = params
        return chap(r, tuple(value + slope * r[0] for value, slope in zip(base, slopes)))

    backgrounds = (
        parameterization(chapman, ((1e11, 110e3, 7e3), (2e4, 0.005, 0.0014))),
        parameterization(B_dip_3d, (jnp.array([0., 0., 1.]),)),
        parameterization(coll_3d_exp, (2e6, 100e3, 35e3, 10.)),
    )
    frequency, launch_altitude, duration = 5e6, 10., 5e-3
    shots_per_rank = args.shots // ranks
    angles = np.linspace(10., 80., args.shots)
    local_angles = jax.device_put(angles[rank * shots_per_rank:(rank + 1) * shots_per_rank])
    adaptive = CashKarpOptions(max_steps=args.max_trials)
    if rank == 0:
        print(f"{args.backend} on {device.device_kind}, {ranks} rank(s), {args.shots} shots per batch", flush=True)

    def maximum(value):
        return value if comm is None else comm.allreduce(value, op=MPI.MAX)

    timings = {}
    endpoints = {}
    for name, options in (("fixed", None), ("adaptive", adaptive)):
        trace = make_wfwc_tracer(
            *backgrounds, N_steps=args.samples, use_event=False, mode="O",
            mode_switching=False, track_polarization=False, adaptive=options,
        )

        def shot(theta):
            ray = trace(frequency, h0=launch_altitude, theta=theta, phi=0., T=duration)
            return ray.ys, ray.stats["num_accepted_steps"], ray.stats["num_rejected_steps"]

        batch = jax.jit(jax.vmap(shot))
        # Compile and synchronize before timing, keeping inputs on device.
        (position, wavevector), accepted, rejected = jax.device_get(batch(local_angles))
        invalid = not (np.isfinite(position).all() and np.isfinite(wavevector).all())
        if maximum(invalid):
            raise RuntimeError(f"{name} produced a nonfinite trajectory")
        endpoints[name] = position[:, -1]
        max_accepted = maximum(int(np.max(accepted)))
        max_rejected = maximum(int(np.max(rejected)))

        elapsed = []
        for _ in range(args.repeats):
            if comm is not None:
                comm.Barrier()
            start = time.perf_counter()
            jax.block_until_ready(batch(local_angles))
            elapsed.append(maximum(time.perf_counter() - start))

        timings[name] = {
            "batch_wall_seconds": elapsed,
            "mean_batch_wall_seconds": float(np.mean(elapsed)),
            "mean_wall_seconds_per_shot": float(np.mean(elapsed) / args.shots),
            "max_accepted_steps": max_accepted,
            "max_rejected_steps": max_rejected,
        }
        if rank == 0:
            print(f"{name:8} {timings[name]['mean_wall_seconds_per_shot']:.6g} s/shot", flush=True)

    separation = maximum(float(np.linalg.norm(endpoints["fixed"] - endpoints["adaptive"], axis=1).max()))
    if rank == 0:
        report = {
            "backend": args.backend,
            "device": device.device_kind,
            "host": platform.node(),
            "jax_version": jax.__version__,
            "mpi_library": mpi_library,
            "mpi_ranks": ranks,
            "shots_per_batch": args.shots,
            "shots_per_rank": shots_per_rank,
            "saved_samples": args.samples,
            "frequency_hz": frequency,
            "launch_altitude_m": launch_altitude,
            "duration_s": duration,
            "fixed_step_s": duration / args.samples,
            "adaptive_options": vars(adaptive),
            "max_endpoint_separation_m": separation,
            "timings": timings,
        }
        output = json.dumps(report, indent=2)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(output + "\n")
        print(output, flush=True)


if __name__ == "__main__":
    main()
