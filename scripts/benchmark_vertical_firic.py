"""Benchmark one shot count and launch mode of a vertical FIRIC inversion."""

from functools import partial

from RayDen.tomography.vertical import vertical_observations

from benchmark_vertical_chapman import benchmark_args, benchmark_parser, run_benchmark


# est_firic_params(2020, 6, 18, 17., -71.49, 42.62) with observed F10.7 of
# 67.9 sfu. Store the estimate so every array task uses the same offline truth.
TRUTH = (
    8.077199734858596, 15.767242360637555, 17.99025991382638,
    110.0, 144.8391460284628, 209.54041722417946,
    18.0, 36.2097865071157, 49.77020861208973,
)
INITIAL = (
    *(value * 0.995 for value in TRUTH[:3]),
    *(value * 0.998 for value in TRUTH[3:6]),
    *(value * 1.0025 for value in TRUTH[6:]),
)
TRUTH_SOURCE = {
    "model": "PyIRI FIRIC estimate",
    "time_utc": "2020-06-18T17:00:00Z",
    "latitude_deg": 42.62,
    "longitude_deg": -71.49,
    "f107_obs_sfu": 67.9,
    "daily_ap": 4,
}


def main():
    args = benchmark_args(benchmark_parser(__doc__, "vertical_firic"))
    run_benchmark(
        args, TRUTH, INITIAL, (1., 4.),
        generate=partial(vertical_observations, "firic", TRUTH,
                         batch_size=args.generation_batch_size),
        metadata={"truth_source": TRUTH_SOURCE},
    )


if __name__ == "__main__":
    main()
