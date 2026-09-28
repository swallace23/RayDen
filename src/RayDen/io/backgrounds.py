import h5py
import numpy as np
def load_geometry(path):
    """Load grid coordinates and transmitter/receiver metadata only."""
    with h5py.File(path, "r") as h5:
        group = h5["iri_data"]
        lon_grid = np.asarray(group["lon_grid"])
        lat_grid = np.asarray(group["lat_grid"])
        altitude_km = np.asarray(group["alt"], dtype=float)
        attrs = dict(group.attrs)

    lon = np.asarray(lon_grid[:, 0], dtype=float)
    lat = np.asarray(lat_grid[0, :], dtype=float)
    lon_order = np.argsort(lon)
    lat_order = np.argsort(lat)
    altitude_order = np.argsort(altitude_km)
    geometry = {
        "lon": lon[lon_order],
        "lat": lat[lat_order],
        "altitude_km": altitude_km[altitude_order],
        "lon_order": lon_order,
        "lat_order": lat_order,
        "altitude_order": altitude_order,
        "tx_lat": float(attrs["tx_lat"]),
        "tx_lon": float(attrs["tx_lon"]),
        "rx_lat": float(attrs["rx_lat"]),
        "rx_lon": float(attrs["rx_lon"]),
    }
    return geometry

def load_true_density(path, requested_hour, geometry):
    """Load and reorder the known IRI density used for synthetic observations."""
    with h5py.File(path, "r") as h5:
        group = h5["iri_data"]
        hours = np.asarray(group["hours"], dtype=float)
        matches = np.flatnonzero(np.isclose(hours, requested_hour))
        if matches.size == 0:
            raise ValueError(
                f"Hour {requested_hour} is not in {path}; "
                f"available hours={hours.tolist()}"
            )
        edp = np.asarray(group["EDP"][int(matches[0])], dtype=float)

    unsorted_shape = (
        len(geometry["altitude_order"]),
        len(geometry["lon_order"]),
        len(geometry["lat_order"]),
    )
    density = edp.reshape(unsorted_shape).transpose(1, 2, 0)
    return density[np.ix_(
        geometry["lon_order"],
        geometry["lat_order"],
        geometry["altitude_order"],
    )]
