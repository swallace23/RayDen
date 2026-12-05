import jax
import jax.numpy as jnp
import numpy as np
import time
from ..rt import tracing as at
from ..rt import dispersion as AH
from ..models.density import tomography_density, trilinear_interpolate
from ..models.magnetic import B_dip_3d
from ..models.collisions import coll_3d_exp
from ..constants import c, e, me, eps0


def make_forward_model(
    *,
    altitude_m,
    args,
    coll_args,
    density_from_medium,
    frequencies_jax,
    geometry,
    initial_medium_jax,
    lat,
    log,
    lon,
    mag_args,
    observed_times_jax,
    origin,
    position_scales,
    receiver_r,
    split_state,
    started,
    taper_m,
    density_func=None,
    magnetic=None,
    collision=None,
):
    """Build ray or Breit-Tuve predictions and the scaled observation misfit."""
    breit_tuve_prediction = None
    midpoint_lon = midpoint_lat = None
    bearing = receiver_r[:2] / jnp.maximum(jnp.linalg.norm(receiver_r[:2]), 1.)

    def lift_positions(positions):
        return jnp.stack((positions[..., 0] * bearing[0],
                          positions[..., 0] * bearing[1], positions[..., 1]), axis=-1)

    def planar_grid_density(r, density_args):
        return tomography_density(lift_positions(r), density_args)

    def make_model_from_density(density):
        density_args = (origin, lon, lat, altitude_m, density, taper_m)
        if args.ray_dim == 2:
            return at.make_model(planar_grid_density, density_args)
        if args.background == "NFNC":
            return at.make_model(tomography_density, density_args)
        return at.make_model(
            tomography_density,
            density_args,
            mag_func,
            mag_parameters,
            coll_func,
            coll_parameters,
            AH.AHH,
            mode=args.wfwc_mode,
        )

    mag_func = B_dip_3d if magnetic is None else magnetic.func
    mag_parameters = mag_args if magnetic is None else magnetic.args
    coll_func = coll_3d_exp if collision is None else collision.func
    coll_parameters = coll_args if collision is None else collision.args

    def make_model(medium_parameters):
        if args.density_mode == "parameterization":
            if args.background == "NFNC":
                return at.make_model(density_func, medium_parameters)
            return at.make_model(
                density_func, medium_parameters, mag_func, mag_parameters,
                coll_func, coll_parameters, AH.AHH,
                mode=args.wfwc_mode,
            )
        return make_model_from_density(density_from_medium(medium_parameters))

    tracer = None
    if args.breit_tuve:
        horizontal_distance_m = jnp.linalg.norm(receiver_r[:2])
        half_distance_m = 0.5 * horizontal_distance_m
        midpoint_lon = 0.5 * (
            jnp.deg2rad(geometry["tx_lon"])
            + jnp.deg2rad(geometry["rx_lon"])
        )
        midpoint_lat = 0.5 * (
            jnp.deg2rad(geometry["tx_lat"])
            + jnp.deg2rad(geometry["rx_lat"])
        )
        plasma_frequency_factor = jnp.sqrt(
            e**2
            / (
                4.0
                * jnp.pi**2
                * me
                * eps0
            )
        )
        time_scale_s = args.time_scale_us * 1e-6

        def midpoint_density_profile(medium_parameters):
            if args.density_mode == "parameterization":
                def at_altitude(height):
                    return density_func(jnp.array([receiver_r[0] / 2,
                                                   receiver_r[1] / 2, height]),
                                        medium_parameters)
                return jax.vmap(at_altitude)(altitude_m)
            density = density_from_medium(medium_parameters)

            def at_altitude(query_altitude_m):
                return trilinear_interpolate(
                    lon,
                    lat,
                    altitude_m,
                    density,
                    jnp.array([
                        midpoint_lon,
                        midpoint_lat,
                        query_altitude_m,
                    ]),
                )

            return jax.vmap(at_altitude)(altitude_m)

        def one_breit_tuve_frequency(plasma_frequency_hz, frequency_hz):
            # For a flat-earth midpoint mirror at height h:
            # cos(phi_0) = h / sqrt(h^2 + (D/2)^2), with phi_0 measured
            # from vertical. The equivalent vertical frequency is therefore
            # f_0 cos(phi_0). Its first rising-side intersection with the
            # midpoint plasma-frequency profile defines the turning height.
            equivalent_vertical_hz = (
                frequency_hz
                * altitude_m
                / jnp.sqrt(altitude_m**2 + half_distance_m**2)
            )
            mismatch = plasma_frequency_hz - equivalent_vertical_hz
            crossings = (
                (mismatch[:-1] <= 0.0)
                & (mismatch[1:] >= 0.0)
            )
            has_crossing = jnp.any(crossings)
            crossing_index = jnp.argmax(crossings)

            lower_value = mismatch[crossing_index]
            upper_value = mismatch[crossing_index + 1]
            denominator = upper_value - lower_value
            fraction = jnp.clip(
                -lower_value
                / jnp.where(jnp.abs(denominator) > 1e-12, denominator, 1.0),
                0.0,
                1.0,
            )
            turning_altitude_m = (
                altitude_m[crossing_index]
                + fraction
                * (
                    altitude_m[crossing_index + 1]
                    - altitude_m[crossing_index]
                )
            )
            phi0_from_vertical_rad = jnp.arctan2(
                half_distance_m,
                turning_altitude_m,
            )
            sin_phi0 = jnp.sin(phi0_from_vertical_rad)
            predicted_time_s = horizontal_distance_m / (
                c * jnp.maximum(sin_phi0, 1e-8)
            )
            turning_plasma_frequency_hz = (
                plasma_frequency_hz[crossing_index]
                + fraction
                * (
                    plasma_frequency_hz[crossing_index + 1]
                    - plasma_frequency_hz[crossing_index]
                )
            )
            # If no intersection exists, increase the midpoint density until
            # the transmission curve is reached. This supplies a useful
            # gradient rather than evaluating a nonphysical square root.
            no_crossing_penalty = jax.nn.relu(
                -jnp.max(mismatch) / frequency_hz
            )
            return (
                predicted_time_s,
                turning_altitude_m,
                turning_plasma_frequency_hz,
                phi0_from_vertical_rad,
                has_crossing,
                no_crossing_penalty,
            )

        def breit_tuve_prediction(medium_parameters):
            density_profile = midpoint_density_profile(medium_parameters)
            plasma_frequency_profile_hz = (
                plasma_frequency_factor
                * jnp.sqrt(jnp.maximum(density_profile, 1.0))
            )
            values = jax.vmap(
                one_breit_tuve_frequency,
                in_axes=(None, 0),
            )(plasma_frequency_profile_hz, frequencies_jax)
            return values + (density_profile, plasma_frequency_profile_hz)

        def forward_residual(state):
            medium_parameters, _, _ = split_state(state)
            prediction = breit_tuve_prediction(medium_parameters)
            predicted_times = prediction[0]
            has_crossing = prediction[4]
            no_crossing_penalty = prediction[5]
            time_residual = jnp.where(
                has_crossing,
                (predicted_times - observed_times_jax) / time_scale_s,
                0.0,
            )
            return jnp.concatenate([
                time_residual,
                no_crossing_penalty / 0.01,
            ])
    else:
        initial_model = make_model(initial_medium_jax)
        log(f"Building differentiable {args.ray_dim}-D {args.background} tracer")
        tracer = at.make_tracer(
            args.background, initial_model, args.ray_dim, args.n_steps, False,
            track_polarization=False, adaptive=args.adaptive,
        )
        log(f"Tracer setup completed in {time.perf_counter() - started:.1f}s")

        def arrival_position(model, frequency, elevation, azimuth, arrival_time):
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
                positions = lift_positions(positions)
            return jnp.stack([
                jnp.interp(arrival_time, solution.ts, positions[:, component])
                for component in range(3)
            ])

        arrival_positions = jax.vmap(
            arrival_position,
            in_axes=(None, 0, 0, 0, 0),
        )

        def predict_positions(medium, elevations, azimuths):
            return arrival_positions(
                make_model(medium), frequencies_jax, elevations, azimuths, observed_times_jax,
            )

        if args.density_mode == "parameterization" and args.fit_launch_angles:
            # Each ray depends only on the shared medium and its own two angles.
            # Differentiate the local trace before assembling the global Jacobian.
            def ray_position_and_jacobian(medium, frequency, elevation, azimuth, arrival_time):
                parameters = jnp.concatenate((medium, jnp.stack((elevation, azimuth))))

                def predict(parameters):
                    position = arrival_position(
                        make_model(parameters[:-2]), frequency, parameters[-2], parameters[-1],
                        arrival_time,
                    )
                    return position, position

                jacobian, position = jax.jacfwd(predict, has_aux=True)(parameters)
                return position, jacobian

            positions_and_jacobians = jax.vmap(
                ray_position_and_jacobian, in_axes=(None, 0, 0, 0, 0),
            )
            predict_positions = jax.custom_jvp(predict_positions)

            @predict_positions.defjvp
            def predict_positions_jvp(primals, tangents):
                medium, elevations, azimuths = primals
                medium_delta, elevation_delta, azimuth_delta = tangents
                positions, jacobians = positions_and_jacobians(
                    medium, frequencies_jax, elevations, azimuths, observed_times_jax,
                )
                angle_delta = jnp.stack((elevation_delta, azimuth_delta), axis=-1)
                position_delta = jacobians[..., :-2] @ medium_delta + jnp.einsum(
                    "nij,nj->ni", jacobians[..., -2:], angle_delta,
                )
                return positions, position_delta

        def forward_residual(state):
            positions = predict_positions(*split_state(state))
            return ((positions - receiver_r) / position_scales).ravel()


    return make_model, make_model_from_density, tracer, breit_tuve_prediction, midpoint_lon, midpoint_lat, forward_residual
