import jax
import jax.numpy as jnp
import numpy as np
import time
from collections.abc import Callable
from dataclasses import dataclass
import equinox as eqx
import optimistix as optx
from ..constants import R_E
from .options import TomographyOptions
from .parameterizations import make_parameterization
from .forward import make_forward_model
from .residuals import make_residual
from ._diagnostics import make_movie_frames


class RecordingLeastSquaresSolver(optx.AbstractLeastSquaresSolver):
    """Delegate to an Optimistix solver while recording each returned iterate."""

    inner: optx.AbstractLeastSquaresSolver
    callback: Callable = eqx.field(static=True)

    @property
    def rtol(self):
        return self.inner.rtol

    @property
    def atol(self):
        return self.inner.atol

    @property
    def norm(self):
        return self.inner.norm

    def init(self, fn, y, args, options, f_struct, aux_struct, tags):
        return self.inner.init(
            fn, y, args, options, f_struct, aux_struct, tags
        )

    def step(self, fn, y, args, options, state, tags):
        y, state, aux = self.inner.step(fn, y, args, options, state, tags)
        jax.debug.callback(self.callback, y, ordered=True)
        return y, state, aux

    def terminate(self, *args, **kwargs):
        return self.inner.terminate(*args, **kwargs)

    def postprocess(self, *args, **kwargs):
        return self.inner.postprocess(*args, **kwargs)


@dataclass
class TomographyResult:
    """Fit data (NPZ-compatible), Optimistix solution, and optional movie frames."""

    data: dict
    optimizer: object
    frames: dict | None = None


def solve_tomography(
    geometry, frequencies, observed_times, elevations, azimuths,
    initial_medium_parameters, *, initial_elevations=None, initial_azimuths=None,
    observation_indices=None, options=None, true_density=None, logger=None,
):
    """Fit electron density and launch angles without reading or writing files.

    geometry contains increasing lon/lat axes in degrees, altitude_km, and
    tx_lat/tx_lon/rx_lat/rx_lon in degrees. Grid order is (lon, lat, altitude).
    Frequencies are Hz, observed times seconds, and launch angles degrees.
    initial_medium_parameters is log10 density (grid or flattened), or 3/9
    Chapman parameters when options.chapman is True. Chapman parameters use
    log10(Nm), hm in km, and natural log(H in km); nine-parameter models group
    each intercept with its x/y gradients per 100 km.

    Initial angles default to observed angles. The ray model fits receiver
    positions at the observed times; Breit-Tuve fits propagation times.
    Returns TomographyResult; inspect optimizer.result for convergence.
    Float64 follows RayDen.rt.tracing's existing JAX configuration.
    """
    args = options if options is not None else TomographyOptions()
    started = time.perf_counter()
    log = logger if logger is not None else lambda message: None
    geometry = dict(geometry)
    for key in ("lon", "lat", "altitude_km"):
        axis = np.asarray(geometry[key], dtype=float)
        if axis.ndim != 1 or len(axis) < 2 or not np.all(np.isfinite(axis)) or np.any(np.diff(axis) <= 0):
            raise ValueError(f"geometry[{key!r}] must be a finite, strictly increasing 1-D axis with at least two points")
        geometry[key] = axis
    expected_shape = tuple(len(geometry[k]) for k in ("lon", "lat", "altitude_km"))
    frequencies, observed_times, elevations, azimuths = [
        np.asarray(a, dtype=float) for a in (frequencies, observed_times, elevations, azimuths)
    ]
    if frequencies.ndim != 1 or frequencies.size == 0 or any(a.shape != frequencies.shape for a in (observed_times, elevations, azimuths)):
        raise ValueError("Observation arrays must be nonempty 1-D arrays of equal length")
    if any(not np.all(np.isfinite(a)) for a in (frequencies, observed_times, elevations, azimuths)) or np.any(frequencies <= 0) or np.any(observed_times < 0):
        raise ValueError("Observations must be finite, with positive frequencies and nonnegative times")
    initial_elevations = np.asarray(elevations if initial_elevations is None else initial_elevations, dtype=float)
    initial_azimuths = np.asarray(azimuths if initial_azimuths is None else initial_azimuths, dtype=float)
    if any(a.shape != frequencies.shape or not np.all(np.isfinite(a)) for a in (initial_elevations, initial_azimuths)):
        raise ValueError("Initial angles must be finite and match the observations")
    observation_indices = np.arange(len(frequencies)) if observation_indices is None else np.asarray(observation_indices)
    if observation_indices.shape != frequencies.shape:
        raise ValueError("observation_indices must match the observations")
    initial_medium_parameters = np.asarray(initial_medium_parameters, dtype=float).ravel()
    if not np.all(np.isfinite(initial_medium_parameters)):
        raise ValueError("Initial medium parameters must be finite")
    if args.chapman:
        if initial_medium_parameters.size not in (3, 9):
            raise ValueError("Chapman inversion requires 3 or 9 parameters")
    elif initial_medium_parameters.size != np.prod(expected_shape):
        raise ValueError("Initial log10 density must match the geometry grid")
    if args.n_steps < 2 or args.max_steps < 1 or args.movie_frame_stride < 1:
        raise ValueError("n_steps must be >= 2; max_steps and movie_frame_stride must be >= 1")
    positive = (args.t_max_ms, args.horizontal_scale_km, args.vertical_scale_km,
                args.prior_sigma_dex, args.time_scale_us, args.chapman_log10_nm_sigma,
                args.chapman_hm_sigma_km, args.chapman_log_h_sigma,
                args.elevation_prior_sigma_deg, args.azimuth_prior_sigma_deg,
                args.horizontal_gradient_sigma_dex_per_100_km, args.rtol, args.atol)
    if any(not np.isfinite(x) or x <= 0 for x in positive):
        raise ValueError("Scales, prior sigmas, time limit, and tolerances must be finite and positive")
    if any(not np.isfinite(x) or x < 0 for x in (args.regularization_weight, args.horizontal_gradient_weight)):
        raise ValueError("Regularization weights must be finite and nonnegative")
    if args.horizontal_gradient_weight > 0 and (args.chapman or args.breit_tuve):
        raise ValueError("Horizontal-gradient regularization requires full-grid ray tracing")
    if args.breit_tuve and args.save_movie_frames:
        raise ValueError("Breit-Tuve does not generate movie trajectories")
    if observed_times.max() >= args.t_max_ms * 1e-3:
        raise ValueError("An observed arrival time is outside t_max_ms")
    if args.save_movie_frames and args.include_true_rays:
        if true_density is None or np.shape(true_density) != expected_shape:
            raise ValueError("include_true_rays requires true_density matching the grid")
    lon = jnp.deg2rad(jnp.asarray(geometry["lon"]))
    lat = jnp.deg2rad(jnp.asarray(geometry["lat"]))
    altitude_m = jnp.asarray(geometry["altitude_km"] * 1e3)
    origin = (
        jnp.deg2rad(geometry["tx_lat"]),
        jnp.deg2rad(geometry["tx_lon"]),
        jnp.asarray(0.0),
    )
    receiver_r = jnp.asarray([
        (
            jnp.deg2rad(geometry["rx_lon"]) - origin[1]
        ) * (R_E + origin[2]) * jnp.cos(origin[0]),
        (
            jnp.deg2rad(geometry["rx_lat"]) - origin[0]
        ) * (R_E + origin[2]),
        0.0,
    ])
    frequencies_jax = jnp.asarray(frequencies)
    observed_times_jax = jnp.asarray(observed_times)
    observed_elevations_jax = jnp.asarray(elevations)
    observed_azimuths_jax = jnp.asarray(azimuths)
    initial_elevations_jax = jnp.asarray(initial_elevations)
    initial_azimuths_jax = jnp.asarray(initial_azimuths)
    initial_medium_jax = jnp.asarray(initial_medium_parameters)
    medium_parameter_count = len(initial_medium_parameters)
    ray_count = len(frequencies)
    initial_state_jax = jnp.concatenate([
        initial_medium_jax,
        initial_elevations_jax,
        initial_azimuths_jax,
    ])
    position_scales = jnp.asarray([
        args.horizontal_scale_km * 1e3,
        args.horizontal_scale_km * 1e3,
        args.vertical_scale_km * 1e3,
    ])
    taper_m = jnp.asarray(args.density_taper_km * 1e3)
    mag_args = (jnp.array([0.0, 0.0, 1.0]),)
    coll_args = (1e5, 90e3, 15e3, 1.0)
    earth_radius_km = float(R_E) / 1e3
    lon_spacing_km = (
        np.diff(np.deg2rad(geometry["lon"]))
        * earth_radius_km
        * np.cos(np.deg2rad(geometry["tx_lat"]))
    )
    lat_spacing_km = (
        np.diff(np.deg2rad(geometry["lat"]))
        * earth_radius_km
    )
    lon_spacing_jax = jnp.asarray(lon_spacing_km)
    lat_spacing_jax = jnp.asarray(lat_spacing_km)

    density_from_medium, split_state = make_parameterization(
        args=args,
        expected_shape=expected_shape,
        geometry=geometry,
        medium_parameter_count=medium_parameter_count,
        ray_count=ray_count,
    )

    (
        make_model, make_model_from_density, tracer, breit_tuve_prediction,
        midpoint_lon, midpoint_lat, forward_residual,
    ) = make_forward_model(
        altitude_m=altitude_m,
        args=args,
        coll_args=coll_args,
        density_from_medium=density_from_medium,
        frequencies_jax=frequencies_jax,
        geometry=geometry,
        initial_medium_jax=initial_medium_jax,
        lat=lat,
        log=log,
        lon=lon,
        mag_args=mag_args,
        observed_times_jax=observed_times_jax,
        origin=origin,
        position_scales=position_scales,
        receiver_r=receiver_r,
        split_state=split_state,
        started=started,
        taper_m=taper_m,
    )

    residual = make_residual(
        args=args,
        expected_shape=expected_shape,
        forward_residual=forward_residual,
        initial_azimuths_jax=initial_azimuths_jax,
        initial_elevations_jax=initial_elevations_jax,
        initial_medium_jax=initial_medium_jax,
        lat_spacing_jax=lat_spacing_jax,
        lon_spacing_jax=lon_spacing_jax,
        medium_parameter_count=medium_parameter_count,
        split_state=split_state,
    )

    base_solver = optx.LevenbergMarquardt(
        rtol=args.rtol,
        atol=args.atol,
    )
    iterate_history = [np.asarray(initial_state_jax).copy()]

    def record_iterate(value):
        iterate_history.append(np.asarray(value).copy())

    solver = (
        RecordingLeastSquaresSolver(base_solver, record_iterate)
        if args.save_movie_frames
        else base_solver
    )
    log(
        f"Starting Optimistix LM: max_steps={args.max_steps}, "
        f"regularization_weight={args.regularization_weight}"
    )
    fit = optx.least_squares(
        residual,
        solver,
        initial_state_jax,
        args=None,
        max_steps=args.max_steps,
        throw=False,
    )
    jax.block_until_ready(fit.value)
    if args.save_movie_frames:
        jax.effects_barrier()
    fitted_medium_jax, fitted_elevations_jax, fitted_azimuths_jax = (
        split_state(fit.value)
    )
    fitted_density = np.asarray(density_from_medium(fitted_medium_jax))
    fitted_log_density = np.log10(np.maximum(fitted_density, 1.0))
    initial_density = np.asarray(density_from_medium(initial_medium_jax))
    initial_log_density_output = np.log10(
        np.maximum(initial_density, 1.0)
    )
    fitted_elevations = np.asarray(fitted_elevations_jax)
    fitted_azimuths = np.asarray(fitted_azimuths_jax)
    final_residual = np.asarray(residual(fit.value, None))
    analytic_output = {}
    if args.breit_tuve:
        (
            predicted_jax,
            turning_altitude_jax,
            turning_frequency_jax,
            phi0_jax,
            has_crossing_jax,
            no_crossing_penalty_jax,
            midpoint_density_jax,
            midpoint_plasma_frequency_jax,
        ) = breit_tuve_prediction(fitted_medium_jax)
        predicted_times = np.asarray(predicted_jax)
        turning_altitude_m = np.asarray(turning_altitude_jax)
        turning_plasma_frequency_hz = np.asarray(turning_frequency_jax)
        phi0_from_vertical_deg = np.rad2deg(np.asarray(phi0_jax))
        has_turning_point = np.asarray(has_crossing_jax, dtype=bool)
        analytic_output = {
            "predicted_arrival_time_s": predicted_times,
            "propagation_time_residual_s": predicted_times - observed_times,
            "turning_altitude_km": turning_altitude_m / 1e3,
            "vertical_plasma_frequency_hz": turning_plasma_frequency_hz,
            "phi0_from_vertical_deg": phi0_from_vertical_deg,
            "sin_phi0": np.sin(np.deg2rad(phi0_from_vertical_deg)),
            "has_turning_point": has_turning_point,
            "no_turning_point_penalty": np.asarray(
                no_crossing_penalty_jax
            ),
            "midpoint_density_m3": np.asarray(midpoint_density_jax),
            "midpoint_plasma_frequency_hz": np.asarray(
                midpoint_plasma_frequency_jax
            ),
            "midpoint_lon_deg": float(np.rad2deg(np.asarray(midpoint_lon))),
            "midpoint_lat_deg": float(np.rad2deg(np.asarray(midpoint_lat))),
            "time_scale_us": args.time_scale_us,
        }
        receiver_miss_m = np.full(len(frequencies), np.nan)
    else:
        ray_residual = final_residual[:3 * len(frequencies)].reshape(-1, 3)
        receiver_miss_m = np.linalg.norm(
            ray_residual * np.asarray(position_scales), axis=1
        )

    output_data = dict(
        density=fitted_density,
        log10_density=fitted_log_density,
        initial_density=initial_density,
        initial_log10_density=initial_log_density_output,
        lon=geometry["lon"],
        lat=geometry["lat"],
        alt_km=geometry["altitude_km"],
        frequency_hz=frequencies,
        arrival_time_s=observed_times,
        elevation_deg=fitted_elevations,
        azimuth_deg=fitted_azimuths,
        initial_elevation_deg=initial_elevations,
        initial_azimuth_deg=initial_azimuths,
        observed_elevation_deg=elevations,
        observed_azimuth_deg=azimuths,
        observation_indices=observation_indices,
        receiver_miss_m=receiver_miss_m,
        final_residual=final_residual,
        final_cost=0.5 * np.dot(final_residual, final_residual),
        optimizer_result=str(fit.result),
        optimizer_stats=str(fit.stats),
        reconstruction=(
            "chapman_parameters" if args.chapman else "full_density_grid"
        ),
        horizontal_gradient_weight=args.horizontal_gradient_weight,
        horizontal_gradient_sigma_dex_per_100_km=(
            args.horizontal_gradient_sigma_dex_per_100_km
        ),
        regularization_weight=args.regularization_weight,
        prior_sigma_dex=args.prior_sigma_dex,
        elevation_prior_sigma_deg=args.elevation_prior_sigma_deg,
        azimuth_prior_sigma_deg=args.azimuth_prior_sigma_deg,
        horizontal_scale_km=args.horizontal_scale_km,
        vertical_scale_km=args.vertical_scale_km,
        max_steps=args.max_steps,
        rtol=args.rtol,
        atol=args.atol,
        forward_model=(
            "breit_tuve_midpoint_transmission_curve"
            if args.breit_tuve
            else "differentiable_3d_ray_tracer"
        ),
        elapsed_seconds=time.perf_counter() - started,
    )
    if args.chapman:
        chapman_names = (
            ["log10_Nm", "hm_km", "log_H_km"]
            if medium_parameter_count == 3
            else [
                "log10_Nm_center",
                "dlog10_Nm_dx_per_100km",
                "dlog10_Nm_dy_per_100km",
                "hm_center_km",
                "dhm_dx_km_per_100km",
                "dhm_dy_km_per_100km",
                "log_H_center",
                "dlog_H_dx_per_100km",
                "dlog_H_dy_per_100km",
            ]
        )
        output_data.update(
            chapman_parameters=np.asarray(fitted_medium_jax),
            initial_chapman_parameters=np.asarray(initial_medium_jax),
            chapman_parameter_names=np.asarray(chapman_names),
        )
    output_data.update(analytic_output)
    frame_output = None
    chapman_names = output_data.get("chapman_parameter_names")
    if args.save_movie_frames:
        frame_output = make_movie_frames(
            args=args,
            azimuths=azimuths,
            chapman_names=chapman_names,
            density_from_medium=density_from_medium,
            elevations=elevations,
            expected_shape=expected_shape,
            fit=fit,
            frequencies=frequencies,
            frequencies_jax=frequencies_jax,
            geometry=geometry,
            initial_azimuths=initial_azimuths,
            initial_elevations=initial_elevations,
            initial_medium_jax=initial_medium_jax,
            iterate_history=iterate_history,
            lat_spacing_km=lat_spacing_km,
            log=log,
            lon_spacing_km=lon_spacing_km,
            make_model=make_model,
            make_model_from_density=make_model_from_density,
            medium_parameter_count=medium_parameter_count,
            observed_azimuths_jax=observed_azimuths_jax,
            observed_elevations_jax=observed_elevations_jax,
            observed_times=observed_times,
            position_scales=position_scales,
            receiver_r=receiver_r,
            split_state=split_state,
            tracer=tracer,
            true_density=true_density,
        )

    return TomographyResult(output_data, fit, frame_output)
