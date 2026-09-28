import numpy as np
def load_observations(path):
    with np.load(path, allow_pickle=False) as archive:
        def first(*names):
            for name in names:
                if name in archive.files:
                    return np.asarray(archive[name])
            raise KeyError(f"None of {names} is in {path}; keys={archive.files}")

        frequencies = first("frequency_hz", "freqs", "frequencies_hz").astype(float)
        times = first("arrival_time_s", "propagation_time_s").astype(float)
        elevations = first("elevation_deg", "elevations_deg").astype(float)
        azimuths = first("azimuth_deg", "azimuths_deg").astype(float)
        valid = np.ones(len(frequencies), dtype=bool)
        if "target_reached" in archive.files:
            valid &= np.asarray(archive["target_reached"], dtype=bool)

    if not (
        len(frequencies) == len(times) == len(elevations) == len(azimuths)
    ):
        raise ValueError("Observation arrays have different lengths")
    valid &= (
        np.isfinite(frequencies)
        & np.isfinite(times)
        & np.isfinite(elevations)
        & np.isfinite(azimuths)
    )
    if not np.any(valid):
        raise ValueError("No finite, successful ray observations were found")
    return (
        frequencies[valid],
        times[valid],
        elevations[valid],
        azimuths[valid],
        np.flatnonzero(valid),
    )
