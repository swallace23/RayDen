import jax
import jax.numpy as jnp
import numpy as np
import equinox as eqx


def make_movie_frames(
    *,
    args,
    azimuths,
    chapman_names,
    density_from_medium,
    elevations,
    expected_shape,
    fit,
    frequencies,
    frequencies_jax,
    geometry,
    initial_azimuths,
    initial_elevations,
    initial_medium_jax,
    iterate_history,
    lat_spacing_km,
    log,
    lon_spacing_km,
    make_model,
    make_model_from_density,
    medium_parameter_count,
    observed_azimuths_jax,
    observed_elevations_jax,
    observed_times,
    position_scales,
    receiver_r,
    split_state,
    tracer,
    true_density,
):
    """Generate optional density and ray trajectory frames without file I/O."""
    distinct_history = []
    for value in iterate_history:
        value = np.asarray(value)
        if (
            not distinct_history
            or not np.array_equal(value, distinct_history[-1])
        ):
            distinct_history.append(value.copy())
    if not np.array_equal(distinct_history[-1], np.asarray(fit.value)):
        distinct_history.append(np.asarray(fit.value).copy())

    selected = list(range(0, len(distinct_history), args.movie_frame_stride))
    if selected[-1] != len(distinct_history) - 1:
        selected.append(len(distinct_history) - 1)
    frame_states = np.stack([
        distinct_history[index] for index in selected
    ])

    def ray_trajectory(model, frequency, elevation, azimuth):
        solution = tracer(
            model,
            frequency,
            args.launch_alt_km * 1e3,
            elevation,
            azimuth,
            args.t_max_ms * 1e-3,
        )
        return solution.ts, solution.ys[0]

    # The model PyTree contains both array parameters and Python callables.
    # filter_jit keeps the callables static while sending only array leaves
    # through JAX; plain jax.jit attempts to interpret model["H"] as an array.
    ray_trajectories = eqx.filter_jit(jax.vmap(
        ray_trajectory,
        in_axes=(None, 0, 0, 0),
    ))
    true_ray_data = {}
    if args.include_true_rays:
        true_model = make_model_from_density(jnp.asarray(true_density))
        log("Tracing fixed reference rays through the true IRI background")
        true_times_jax, true_positions_jax = ray_trajectories(
            true_model,
            frequencies_jax,
            observed_elevations_jax,
            observed_azimuths_jax,
        )
        true_ray_data = {
            "true_density": true_density,
            "true_ray_time_s": np.asarray(true_times_jax),
            "true_ray_position_m": np.asarray(true_positions_jax),
        }

    trajectory_times = []
    trajectory_positions = []
    frame_costs = []
    frame_receiver_misses = []
    frame_densities = []
    frame_medium_parameters = []
    frame_elevations = []
    frame_azimuths = []
    log(
        f"Generating {len(frame_states)} movie frames from "
        f"{len(distinct_history)} distinct optimizer iterates"
    )
    for frame_number, frame_state in enumerate(frame_states):
        frame_state_jax = jnp.asarray(frame_state)
        frame_medium, frame_elevation, frame_azimuth = split_state(
            frame_state_jax
        )
        frame_density = np.asarray(
            density_from_medium(frame_medium)
        )
        model = make_model(frame_medium)
        times_jax, positions_jax = ray_trajectories(
            model,
            frequencies_jax,
            frame_elevation,
            frame_azimuth,
        )
        times = np.asarray(times_jax)
        positions = np.asarray(positions_jax)
        trajectory_times.append(times)
        trajectory_positions.append(positions)
        frame_densities.append(frame_density)
        frame_medium_parameters.append(np.asarray(frame_medium))
        frame_elevations.append(np.asarray(frame_elevation))
        frame_azimuths.append(np.asarray(frame_azimuth))
        arrival_position_values = np.stack([
            np.array([
                np.interp(
                    observed_times[ray_index],
                    times[ray_index],
                    positions[ray_index, :, component],
                )
                for component in range(3)
            ])
            for ray_index in range(len(frequencies))
        ])
        misses = arrival_position_values - np.asarray(receiver_r)
        ray_residual_values = (
            misses / np.asarray(position_scales)
        ).ravel()
        residual_values = [ray_residual_values]
        if args.regularization_weight > 0.0:
            if args.chapman:
                if medium_parameter_count == 3:
                    medium_scales = np.asarray([
                        args.chapman_log10_nm_sigma,
                        args.chapman_hm_sigma_km,
                        args.chapman_log_h_sigma,
                    ])
                else:
                    medium_scales = np.asarray([
                        args.chapman_log10_nm_sigma, 0.1, 0.1,
                        args.chapman_hm_sigma_km, 20.0, 20.0,
                        args.chapman_log_h_sigma, 0.1, 0.1,
                    ])
            else:
                medium_scales = args.prior_sigma_dex
            prior_residual_values = (
                args.regularization_weight
                * (
                    np.asarray(frame_medium)
                    - np.asarray(initial_medium_jax)
                )
                / medium_scales
            )
            residual_values.append(prior_residual_values)
        residual_values.extend([
            (
                np.asarray(frame_elevation) - initial_elevations
            ) / args.elevation_prior_sigma_deg,
            (
                np.asarray(frame_azimuth) - initial_azimuths
            ) / args.azimuth_prior_sigma_deg,
        ])
        if args.horizontal_gradient_weight > 0.0:
            frame_log_density = np.asarray(frame_medium).reshape(
                expected_shape
            )
            lon_change_per_100_km = (
                np.diff(frame_log_density, axis=0)
                / lon_spacing_km[:, None, None]
                * 100.0
            )
            lat_change_per_100_km = (
                np.diff(frame_log_density, axis=1)
                / lat_spacing_km[None, :, None]
                * 100.0
            )
            gradient_scale = (
                args.horizontal_gradient_sigma_dex_per_100_km
            )
            residual_values.extend([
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
        frame_residual = np.concatenate(residual_values)
        frame_costs.append(0.5 * np.dot(frame_residual, frame_residual))
        frame_receiver_misses.append(np.linalg.norm(misses, axis=1))
        log(
            f"Movie frame {frame_number + 1}/{len(frame_states)} "
            f"cost={frame_costs[-1]:.6g}"
        )

    frame_output = dict(
        density=np.stack(frame_densities),
        log10_density=np.log10(np.maximum(
            np.stack(frame_densities), 1.0
        )),
        solver_step=np.asarray(selected),
        cost=np.asarray(frame_costs),
        receiver_miss_m=np.stack(frame_receiver_misses),
        ray_time_s=np.stack(trajectory_times),
        ray_position_m=np.stack(trajectory_positions),
        frequency_hz=frequencies,
        arrival_time_s=observed_times,
        elevation_deg=np.stack(frame_elevations),
        azimuth_deg=np.stack(frame_azimuths),
        initial_elevation_deg=initial_elevations,
        initial_azimuth_deg=initial_azimuths,
        observed_elevation_deg=elevations,
        observed_azimuth_deg=azimuths,
        receiver_position_m=np.asarray(receiver_r),
        lon=geometry["lon"],
        lat=geometry["lat"],
        alt_km=geometry["altitude_km"],
        reconstruction=(
            "chapman_parameters" if args.chapman else "full_density_grid"
        ),
        **true_ray_data,
    )
    if args.chapman:
        frame_output["chapman_parameters"] = np.stack(
            frame_medium_parameters
        )
        frame_output["chapman_parameter_names"] = np.asarray(
            chapman_names
        )

    return frame_output
