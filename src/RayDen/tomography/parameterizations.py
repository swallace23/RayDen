import jax.numpy as jnp
import numpy as np
from ..constants import R_E


def make_parameterization(
    *,
    args,
    expected_shape,
    geometry,
    medium_parameter_count,
    ray_count,
):
    """Build density evaluation and state unpacking functions for a fixed geometry."""
    def density_from_medium(medium_parameters):
        if args.chapman:
            if medium_parameter_count == 3:
                log10_nm, hm_km, log_h_km = medium_parameters
                log10_nm = jnp.broadcast_to(
                    log10_nm, expected_shape[:2]
                )
                hm_km = jnp.broadcast_to(hm_km, expected_shape[:2])
                log_h_km = jnp.broadcast_to(
                    log_h_km, expected_shape[:2]
                )
            else:
                (
                    log10_nm0, log10_nm_x, log10_nm_y,
                    hm0, hm_x, hm_y,
                    log_h0, log_h_x, log_h_y,
                ) = medium_parameters
                center_lon = jnp.mean(jnp.asarray(geometry["lon"]))
                center_lat = jnp.mean(jnp.asarray(geometry["lat"]))
                x_100km = (
                    jnp.deg2rad(jnp.asarray(geometry["lon"]) - center_lon)
                    * (R_E / 1e3)
                    * jnp.cos(jnp.deg2rad(center_lat))
                    / 100.0
                )
                y_100km = (
                    jnp.deg2rad(jnp.asarray(geometry["lat"]) - center_lat)
                    * (R_E / 1e3)
                    / 100.0
                )
                x_grid, y_grid = jnp.meshgrid(
                    x_100km, y_100km, indexing="ij"
                )
                log10_nm = (
                    log10_nm0 + log10_nm_x * x_grid + log10_nm_y * y_grid
                )
                hm_km = hm0 + hm_x * x_grid + hm_y * y_grid
                log_h_km = (
                    log_h0 + log_h_x * x_grid + log_h_y * y_grid
                )
            scale_height_km = jnp.exp(log_h_km)
            z = (
                jnp.asarray(geometry["altitude_km"])[None, None, :]
                - hm_km[:, :, None]
            ) / scale_height_km[:, :, None]
            return (
                10.0**log10_nm[:, :, None]
                * jnp.exp(0.5 * (1.0 - z - jnp.exp(-z)))
            )
        return 10.0 ** medium_parameters.reshape(expected_shape)

    def split_state(state):
        medium = state[:medium_parameter_count]
        elevation = state[
            medium_parameter_count:medium_parameter_count + ray_count
        ]
        azimuth = state[
            medium_parameter_count + ray_count:
            medium_parameter_count + 2 * ray_count
        ]
        return medium, elevation, azimuth


    return density_from_medium, split_state
