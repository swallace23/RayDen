import time
import numpy as np


def log(message):
    print(time.strftime("[%Y-%m-%d %H:%M:%S]"), message, flush=True)

def load_initial_density(path, key, expected_shape, geometry, is_log10):
    with np.load(path, allow_pickle=False) as archive:
        if key:
            if key not in archive.files:
                raise KeyError(f"{key!r} is not in {path}; keys={archive.files}")
            value = np.asarray(archive[key], dtype=float)
        else:
            candidates = [
                name for name in ("density", "initial_density", "arr_0")
                if name in archive.files
            ]
            if len(candidates) != 1:
                raise ValueError(
                    "Specify --density-key; could not uniquely choose from "
                    f"{archive.files}"
                )
            value = np.asarray(archive[candidates[0]], dtype=float)

    nlon, nlat, nalt = expected_shape
    if value.size != nlon * nlat * nalt:
        raise ValueError(
            f"Initial guess has {value.size} values; expected "
            f"{nlon * nlat * nalt}"
        )
    if value.shape == (nalt, nlon, nlat):
        value = value.transpose(1, 2, 0)
    else:
        value = value.reshape(expected_shape)
    value = value[np.ix_(
        geometry["lon_order"],
        geometry["lat_order"],
        geometry["altitude_order"],
    )]
    log_density = value if is_log10 else np.log10(np.maximum(value, 1.0))
    if not np.all(np.isfinite(log_density)):
        raise ValueError("Initial log-density contains nonfinite values")
    return log_density


def load_initial_chapman(path, key):
    """Load a uniform (3) or horizontally linear (9) Chapman parameter vector."""
    with np.load(path, allow_pickle=False) as archive:
        if key:
            if key not in archive.files:
                raise KeyError(f"{key!r} is not in {path}; keys={archive.files}")
            value = np.asarray(archive[key], dtype=float)
        else:
            candidates = [
                name
                for name in ("chapman_parameters", "density", "initial_density", "arr_0")
                if name in archive.files
            ]
            if len(candidates) != 1:
                raise ValueError(
                    "Specify --density-key; could not uniquely choose Chapman "
                    f"parameters from {archive.files}"
                )
            value = np.asarray(archive[candidates[0]], dtype=float)
    if value.shape not in {(3,), (9,)}:
        raise ValueError(
            "Chapman mode requires an initial parameter array with exact shape "
            "(3,) for a uniform field or (9,) for a horizontally linear field; "
            f"received shape {value.shape}"
        )
    if not np.all(np.isfinite(value)):
        raise ValueError("Initial Chapman parameters contain nonfinite values")
    return value


def load_initial_angles(path, observation_indices, observation_count):
    """Load GP-predicted launch angles and align them to valid observations."""
    with np.load(path, allow_pickle=False) as archive:
        def first(*names):
            for name in names:
                if name in archive.files:
                    return np.asarray(archive[name], dtype=float)
            raise KeyError(
                f"None of {names} is in {path}; keys={archive.files}. "
                "The initial guess must include GP launch-angle predictions."
            )

        elevation = first(
            "elevation_deg",
            "predicted_elevation_deg",
            "initial_elevation_deg",
        ).reshape(-1)
        azimuth = first(
            "azimuth_deg",
            "predicted_azimuth_deg",
            "initial_azimuth_deg",
        ).reshape(-1)

    def align(values, name):
        if len(values) == observation_count:
            aligned = values
        elif len(observation_indices) and observation_indices.max() < len(values):
            aligned = values[observation_indices]
        else:
            raise ValueError(
                f"Initial {name} has length {len(values)}; expected either "
                f"{observation_count} valid observations or an array indexable "
                "by observation_indices"
            )
        if not np.all(np.isfinite(aligned)):
            raise ValueError(f"Initial {name} contains nonfinite values")
        return aligned

    return (
        align(elevation, "elevation"),
        align(azimuth, "azimuth"),
    )



