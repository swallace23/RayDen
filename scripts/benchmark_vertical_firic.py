"""Benchmark one shot count and launch mode of a vertical FIRIC inversion."""

from functools import partial
import numpy as np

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

# Leave a gap around the lower-layer cutoff in each launch mode.
F2_BANDS_MHZ = {"O": (4.2, 4.5), "X": (4.6, 4.9)}


def firic_frequency_grid(shots, lower_band, f2_band):
    """Allocate roughly a quarter of the shots to the F2 band."""
    f2_shots = max(2, shots // 4)
    return 1e6 * np.concatenate((
        np.linspace(*lower_band, shots - f2_shots),
        np.linspace(*f2_band, f2_shots),
    ))


def main():
    parser = benchmark_parser(__doc__, "vertical_firic")
    parser.add_argument("--include-f2-band", action="store_true")
    parser.add_argument("--landing-tolerance-m", type=float)
    args = benchmark_args(parser)
    bands = [(1., 4.)]
    frequencies = None
    if args.include_f2_band:
        bands.append(F2_BANDS_MHZ[args.mode])
        if args.shots < 4:
            parser.error("--include-f2-band requires at least four shots")
        frequencies = firic_frequency_grid(args.shots, *bands)
    run_benchmark(
        args, TRUTH, INITIAL, (bands[0][0], bands[-1][1]),
        generate=partial(vertical_observations, "firic", TRUTH,
                         batch_size=args.generation_batch_size,
                         landing_tolerance_m=args.landing_tolerance_m),
        metadata={"truth_source": TRUTH_SOURCE, "frequency_bands_mhz": bands,
                  "launch_tolerance_m": args.landing_tolerance_m},
        frequencies_hz=frequencies,
    )


if __name__ == "__main__":
    main()
