import jax
import jax.numpy as jnp
import numpy as np
import equinox as eqx


def make_movie_frames(
    *,
    args,
    azimuths,
    parameter_names,
    residual,
    density_from_medium,
    elevations,
    fit,
    frequencies,
    frequencies_jax,
    geometry,
    initial_azimuths,
    initial_elevations,
    iterate_history,
    log,
    make_model,
    make_model_from_density,
    observed_azimuths_jax,
    observed_elevations_jax,
    observed_times,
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
        positions = solution.ys[0]
        if args.ray_dim == 2:
            bearing = receiver_r[:2] / jnp.linalg.norm(receiver_r[:2])
            positions = jnp.stack((positions[..., 0]*bearing[0],
                                  positions[..., 0]*bearing[1], positions[..., 1]), axis=-1)
        return solution.ts, positions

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
        frame_residual = np.asarray(residual(frame_state_jax, None))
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
        reconstruction=args.density_mode,
        medium_parameters=np.stack(frame_medium_parameters),
        **true_ray_data,
    )
    if args.density_mode == "parameterization":
        frame_output["parameters"] = np.stack(
            frame_medium_parameters
        )
        frame_output["parameter_names"] = np.asarray(
            parameter_names
        )

    return frame_output
