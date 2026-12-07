"""Benchmark one shot count and launch mode of a bistatic FIRIC inversion."""

from functools import partial

from benchmark_oblique_chapman import (
    GEOMETRY, LAUNCH_ALT_M, fit_oblique_observations, oblique_observations,
)
from benchmark_vertical_chapman import benchmark_args, benchmark_parser, run_benchmark
from benchmark_vertical_firic import INITIAL, TRUTH, TRUTH_SOURCE, firic_frequency_grid


LOWER_BAND_MHZ = (1., 4.)
F2_BANDS_MHZ = {"O": (4.45, 4.7), "X": (4.65, 4.9)}
TRUTH_TOLERANCE_M = 0.01
INITIAL_TOLERANCE_M = 10.


def main():
    parser = benchmark_parser(__doc__, "oblique_firic", vertical=False)
    args = benchmark_args(parser)
    if args.shots < 4:
        parser.error("the two frequency bands need at least four shots")
    f2_band = F2_BANDS_MHZ[args.mode]
    run_benchmark(
        args, TRUTH, INITIAL, (LOWER_BAND_MHZ[0], f2_band[1]),
        frequencies_hz=firic_frequency_grid(args.shots, LOWER_BAND_MHZ, f2_band),
        generate=partial(oblique_observations, model="firic", truth=TRUTH,
                         target_tolerance_m=TRUTH_TOLERANCE_M),
        fit_worker=partial(fit_oblique_observations,
                           initial_launch_tolerance_m=INITIAL_TOLERANCE_M),
        metadata={
            "truth_source": TRUTH_SOURCE,
            "geometry_deg": GEOMETRY,
            "launch_alt_m": LAUNCH_ALT_M,
            "frequency_bands_mhz": (LOWER_BAND_MHZ, f2_band),
            "launch_tolerance_m": TRUTH_TOLERANCE_M,
            "initial_launch_tolerance_m": INITIAL_TOLERANCE_M,
        },
    )


if __name__ == "__main__":
    main()
