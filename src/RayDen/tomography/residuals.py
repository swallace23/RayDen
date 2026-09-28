import jax
import jax.numpy as jnp
import numpy as np


def make_residual(
    *,
    args,
    expected_shape,
    forward_residual,
    initial_azimuths_jax,
    initial_elevations_jax,
    initial_medium_jax,
    lat_spacing_jax,
    lon_spacing_jax,
    medium_parameter_count,
    split_state,
):
    """Combine the forward misfit with density, angle, and smoothness priors."""
    def residual(state, unused):
        medium_parameters, optimized_elevation, optimized_azimuth = split_state(
            state
        )
        ray_residual = forward_residual(state)
        residual_parts = [ray_residual]
        if args.regularization_weight > 0.0:
            if args.chapman:
                if medium_parameter_count == 3:
                    medium_scales = jnp.asarray([
                        args.chapman_log10_nm_sigma,
                        args.chapman_hm_sigma_km,
                        args.chapman_log_h_sigma,
                    ])
                else:
                    medium_scales = jnp.asarray([
                        args.chapman_log10_nm_sigma, 0.1, 0.1,
                        args.chapman_hm_sigma_km, 20.0, 20.0,
                        args.chapman_log_h_sigma, 0.1, 0.1,
                    ])
            else:
                medium_scales = jnp.full(
                    (medium_parameter_count,),
                    args.prior_sigma_dex,
                )
            residual_parts.append(
                args.regularization_weight
                * (medium_parameters - initial_medium_jax)
                / medium_scales
            )
        residual_parts.extend([
            (optimized_elevation - initial_elevations_jax)
            / args.elevation_prior_sigma_deg,
            (optimized_azimuth - initial_azimuths_jax)
            / args.azimuth_prior_sigma_deg,
        ])
        if args.horizontal_gradient_weight > 0.0:
            log_density_grid = medium_parameters.reshape(expected_shape)
            lon_change_per_100_km = (
                jnp.diff(log_density_grid, axis=0)
                / lon_spacing_jax[:, None, None]
                * 100.0
            )
            lat_change_per_100_km = (
                jnp.diff(log_density_grid, axis=1)
                / lat_spacing_jax[None, :, None]
                * 100.0
            )
            gradient_scale = (
                args.horizontal_gradient_sigma_dex_per_100_km
            )
            residual_parts.extend([
                (
                    args.horizontal_gradient_weight
                    * lon_change_per_100_km.ravel()
                    / gradient_scale
                ),
                (
                    args.horizontal_gradient_weight
                    * lat_change_per_100_km.ravel()
                    / gradient_scale
                ),
            ])
        return jnp.concatenate(residual_parts)


    return residual
