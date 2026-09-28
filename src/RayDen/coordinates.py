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

