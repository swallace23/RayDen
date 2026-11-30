import jax.numpy as jnp
from .constants import R_E
def local_to_geodetic(r, lat0_rad, lon0_rad, alt0_m):
    east, north, up = r

    lat = lat0_rad + north / (R_E + alt0_m)
    lon = lon0_rad + east / (
        (R_E + alt0_m) * jnp.cos(lat0_rad)
    )
    alt = alt0_m + up

    return lon, lat, alt


def receiver_position(tx_lon, tx_lat, rx_lon, rx_lat,
                      tx_alt_m=0.0, rx_alt_m=0.0):
    """Convert receiver coordinates to the transmitter's local frame.

    Parameters
    ----------
    tx_lon, tx_lat : float
        Transmitter longitude and latitude in degrees.
    rx_lon, rx_lat : float
        Receiver longitude and latitude in degrees.
    tx_alt_m, rx_alt_m : float, optional
        Transmitter reference altitude and receiver altitude in meters.
        The transmitter reference altitude is distinct from ray launch height.

    Returns
    -------
    receiver_r : jax.Array, shape (3,)
        Local [east, north, up] position in meters, suitable for
        ``find_launch_solutions``. Uses the same local flat approximation
        as ``local_to_geodetic`` and the tomography solver.
    """
    radius = R_E + tx_alt_m
    return jnp.array([
        radius * jnp.cos(jnp.deg2rad(tx_lat))
        * jnp.deg2rad(rx_lon - tx_lon),
        radius * jnp.deg2rad(rx_lat - tx_lat),
        rx_alt_m - tx_alt_m,
    ])
