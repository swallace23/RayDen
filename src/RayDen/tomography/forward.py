import jax
import jax.numpy as jnp
import numpy as np
import time
from ..rt import tracing as at
from ..rt import dispersion as AH
from ..models.density import tomography_density, trilinear_interpolate
from ..models.magnetic import B_dip_3d
from ..models.collisions import coll_3d_exp
from ._physics import C_M_S, E_CHARGE_C, ELECTRON_MASS_KG, EPSILON_0_F_M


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
):
    """Build ray or Breit-Tuve predictions and the scaled observation misfit."""
    breit_tuve_prediction = None
    midpoint_lon = midpoint_lat = None
    def make_model_from_density(density):
        return at.make_model(
            tomography_density,
            (origin, lon, lat, altitude_m, density, taper_m),
            B_dip_3d,
            mag_args,
            coll_3d_exp,
            coll_args,
            AH.AHH,
        )

    def make_model(medium_parameters):
        return make_model_from_density(
            density_from_medium(medium_parameters)
        )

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
            E_CHARGE_C**2
            / (
                4.0
                * jnp.pi**2
                * ELECTRON_MASS_KG
                * EPSILON_0_F_M
            )
        )
        time_scale_s = args.time_scale_us * 1e-6

        def midpoint_density_profile(medium_parameters):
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
                C_M_S * jnp.maximum(sin_phi0, 1e-8)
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
        log("Compiling/warming differentiable 3-D tracer")
        tracer = at.make_tracer(
            "WFWC", initial_model, 3, args.n_steps, False
        )
        log(f"Tracer warmup completed in {time.perf_counter() - started:.1f}s")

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
            return jnp.stack([
                jnp.interp(arrival_time, solution.ts, positions[:, component])
                for component in range(3)
            ])

        arrival_positions = jax.vmap(
            arrival_position,
            in_axes=(None, 0, 0, 0, 0),
        )

        def forward_residual(state):
            medium_parameters, optimized_elevation, optimized_azimuth = (
                split_state(state)
            )
            model = make_model(medium_parameters)
            positions = arrival_positions(
                model,
                frequencies_jax,
                optimized_elevation,
                optimized_azimuth,
                observed_times_jax,
            )
            return ((positions - receiver_r) / position_scales).ravel()


    return make_model, make_model_from_density, tracer, breit_tuve_prediction, midpoint_lon, midpoint_lat, forward_residual
