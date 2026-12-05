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
from ._block_solver import BlockDescent, BlockLevenbergMarquardt


class RecordingLeastSquaresSolver(optx.AbstractLeastSquaresSolver):
    """Delegate to an Optimistix solver while recording each returned iterate."""

    inner: optx.AbstractLeastSquaresSolver
    callback: Callable = eqx.field(static=True)
    convergence_callback: Callable | None = eqx.field(static=True, default=None)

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
        previous_y, previous_state = y, state
        y, state, aux = self.inner.step(fn, y, args, options, state, tags)
        if self.convergence_callback is not None:
            residual = state.f_info.residual
            previous_residual = previous_state.f_info.residual
            y_ratio = self.norm(
                jnp.abs(y - previous_y) / (self.atol + self.rtol * jnp.abs(y))
            )
            f_ratio = self.norm(
                jnp.abs(residual - previous_residual)
                / (self.atol + self.rtol * jnp.abs(residual))
            )
            accepted = state.num_accepted_steps > previous_state.num_accepted_steps
            jax.debug.callback(
                self.convergence_callback, accepted, y_ratio, f_ratio,
                state.terminate, ordered=True,
            )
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
    density_func=None, parameter_scales=None, parameter_prior_sigmas=None,
    parameter_names=None, magnetic=None, collision=None,
):
    """Fit electron density and launch angles without reading or writing files.

    geometry contains increasing lon/lat axes in degrees, altitude_km, and
    tx_lat/tx_lon/rx_lat/rx_lon in degrees. Grid order is (lon, lat, altitude).
    Frequencies are Hz, observed times seconds, and launch angles degrees.
    With density_mode="grid", initial_medium_parameters is log10 density on
    the geometry grid (or flattened). With density_mode="parameterization",
    supply density_func(position_m, parameters), a scalar JAX density in m^-3,
    and its flat initial parameter vector. Positions use the same transmitter
    Cartesian frame as the forward tracer: [east,north,z] or [along-track,z].
    Parameter units and transforms are entirely defined by density_func.

    parameter_scales sets the physical change corresponding to one optimizer
    unit (scalar or one positive value per parameter). Defaults to max(abs(p0),
    1) for parameterizations and 1 dex for grid nodes. parameter_prior_sigmas
    sets prior widths in physical parameter units; defaults to parameter_scales
    for parameterizations and prior_sigma_dex for grids. parameter_names labels
    parameterized results. Optional magnetic/collision Background objects from
    RayDen.rt select fixed WFWC fields; their parameters are not fitted.
    The optimizer value contains scaled offsets; data["medium_parameters"]
    and data["parameters"] (parameterization mode) contain physical fit values.

    Initial angles default to observed angles.
    With options.fit_launch_angles=False, supplied elevations/azimuths stay
    fixed, initial angle overrides are ignored, and only medium parameters
    enter the optimizer state.
    The ray model fits receiver positions at the observed times;
    Breit-Tuve fits propagation times.
    Returns TomographyResult; inspect optimizer.result for convergence.
    logger receives setup messages, per-step trial cost and step size, and
    a final termination summary. Omit it for silent execution. The first
    step message appears after JAX compilation and residual evaluation.
    Float64 follows RayDen.rt.tracing's existing JAX configuration.
    """
    args = options if options is not None else TomographyOptions()
    if args.background not in ("WFWC", "NFNC"):
        raise ValueError("background must be 'WFWC' or 'NFNC'")
    if args.wfwc_mode not in ("O", "X"):
        raise ValueError("wfwc_mode must be 'O' or 'X'")
    if args.ray_dim not in (2, 3):
        raise ValueError("ray_dim must be 2 or 3")
    if args.background == "WFWC" and args.ray_dim != 3 and not args.breit_tuve:
        raise ValueError("WFWC requires ray_dim=3; use NFNC for planar tracing")
    if args.density_mode not in ("parameterization", "grid"):
        raise ValueError("density_mode must be 'parameterization' or 'grid'")
    if args.density_mode == "parameterization" and not callable(density_func):
        raise ValueError("parameterization mode requires density_func(position, parameters)")
    if args.density_mode == "grid" and density_func is not None:
        raise ValueError("density_func is only used in parameterization mode")
    if args.ray_dim == 2 and (args.breit_tuve or args.fit_launch_angles):
        raise ValueError("ray_dim=2 requires ray tracing and fit_launch_angles=False")
    if magnetic is not None or collision is not None:
        if args.background != "WFWC" or args.breit_tuve:
            raise ValueError("magnetic/collision backgrounds require WFWC ray tracing")
        from ..rt.tracing import _validate_background
        if magnetic is not None:
            _validate_background(magnetic, 3, vector=True)
        if collision is not None:
            _validate_background(collision, 3)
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
    initial_elevations = np.asarray(elevations if initial_elevations is None or not args.fit_launch_angles else initial_elevations, dtype=float)
    initial_azimuths = np.asarray(azimuths if initial_azimuths is None or not args.fit_launch_angles else initial_azimuths, dtype=float)
    if any(a.shape != frequencies.shape or not np.all(np.isfinite(a)) for a in (initial_elevations, initial_azimuths)):
        raise ValueError("Initial angles must be finite and match the observations")
    observation_indices = np.arange(len(frequencies)) if observation_indices is None else np.asarray(observation_indices)
    if observation_indices.shape != frequencies.shape:
        raise ValueError("observation_indices must match the observations")
    initial_medium_parameters = np.asarray(initial_medium_parameters, dtype=float).ravel()
    if not np.all(np.isfinite(initial_medium_parameters)):
        raise ValueError("Initial medium parameters must be finite")
    if initial_medium_parameters.size == 0:
        raise ValueError("Initial medium parameters must be nonempty")
    if args.density_mode == "grid" and initial_medium_parameters.size != np.prod(expected_shape):
        raise ValueError("Initial log10 density must match the geometry grid")

    def positive_vector(value, default, label):
        try:
            values = np.broadcast_to(np.asarray(default if value is None else value, dtype=float),
                                     initial_medium_parameters.shape).copy()
        except ValueError as error:
            raise ValueError(f"{label} must be scalar or match the parameter vector") from error
        if not np.all(np.isfinite(values) & (values > 0)):
            raise ValueError(f"{label} must be finite and positive")
        return values

    parameter_scales = positive_vector(
        parameter_scales,
        np.maximum(np.abs(initial_medium_parameters), 1.) if args.density_mode == "parameterization" else 1.,
        "parameter_scales",
    )
    medium_prior_sigmas = positive_vector(
        parameter_prior_sigmas,
        parameter_scales if args.density_mode == "parameterization" else args.prior_sigma_dex,
        "parameter_prior_sigmas",
    )
    if args.density_mode == "parameterization":
        if parameter_names is None:
            parameter_names = [f"parameter_{i}" for i in range(initial_medium_parameters.size)]
        parameter_names = np.asarray(parameter_names, dtype=str)
        if parameter_names.shape != initial_medium_parameters.shape:
            raise ValueError("parameter_names must match the parameter vector")
    elif parameter_names is not None:
        raise ValueError("parameter_names is only used in parameterization mode")
    if args.density_mode == "parameterization":
        shape = jax.eval_shape(density_func, jnp.zeros(args.ray_dim),
                               jnp.asarray(initial_medium_parameters)).shape
        if shape != ():
            raise ValueError("density_func must return a scalar density")
    if args.n_steps < 2 or args.max_steps < 1 or args.movie_frame_stride < 1:
        raise ValueError("n_steps must be >= 2; max_steps and movie_frame_stride must be >= 1")
    if not isinstance(args.ray_batch_size, (int, np.integer)) or args.ray_batch_size < 1:
        raise ValueError("ray_batch_size must be a positive integer")
    positive = (args.t_max_ms, args.horizontal_scale_km, args.vertical_scale_km,
                args.prior_sigma_dex, args.time_scale_us,
                args.elevation_prior_sigma_deg, args.azimuth_prior_sigma_deg,
                args.horizontal_gradient_sigma_dex_per_100_km, args.rtol, args.atol)
    if any(not np.isfinite(x) or x <= 0 for x in positive):
        raise ValueError("Scales, prior sigmas, time limit, and tolerances must be finite and positive")
    if any(not np.isfinite(x) or x < 0 for x in (args.regularization_weight, args.horizontal_gradient_weight)):
        raise ValueError("Regularization weights must be finite and nonnegative")
    if args.horizontal_gradient_weight > 0 and (args.density_mode != "grid" or args.breit_tuve):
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
    if args.ray_dim == 2 and float(jnp.linalg.norm(receiver_r[:2])) == 0:
        raise ValueError("Planar inversion requires nonzero horizontal receiver range")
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
        jnp.zeros_like(initial_medium_jax),
        initial_elevations_jax,
        initial_azimuths_jax,
    ]) if args.fit_launch_angles else jnp.zeros_like(initial_medium_jax)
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
        density_func=density_func,
        initial_medium=initial_medium_jax,
        parameter_scales=jnp.asarray(parameter_scales),
    )
    initial_density_check = np.asarray(density_from_medium(initial_medium_jax))
    if not np.all(np.isfinite(initial_density_check) & (initial_density_check >= 0)):
        raise ValueError("Initial density must be finite and nonnegative on the output grid")
    if not args.fit_launch_angles:
        def split_state(state):
            medium = initial_medium_jax + state * jnp.asarray(parameter_scales)
            return medium, observed_elevations_jax, observed_azimuths_jax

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
        density_func=density_func,
        magnetic=magnetic,
        collision=collision,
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
        medium_prior_sigmas=jnp.asarray(medium_prior_sigmas),
        split_state=split_state,
    )

    solve_started = time.perf_counter()
    last_step_finished = solve_started
    trial_metrics = {}
    optimizer_step_wall_seconds = []

    def report_step(step, cost, step_size):
        trial_metrics.update(step=int(step) + 1, cost=float(cost), size=float(step_size))

    def report_convergence(accepted, y_ratio, f_ratio, converged):
        nonlocal last_step_finished
        now = time.perf_counter()
        optimizer_step_wall_seconds.append(now - last_step_finished)
        checks = (
            f"state_ratio={float(y_ratio):.6g}, residual_ratio={float(f_ratio):.6g} "
            f"(both < 1), converged={bool(converged)}"
            if bool(accepted) else "convergence=not checked (rejected trial)"
        )
        log(
            f"Optimistix LM step {trial_metrics['step']}/{args.max_steps}: "
            f"trial_cost={trial_metrics['cost']:.6g}, step_size={trial_metrics['size']:.6g}, "
            f"accepted={bool(accepted)}, {checks}, "
            f"step_time={optimizer_step_wall_seconds[-1]:.3f}s"
        )
        last_step_finished = time.perf_counter()

    def verbose_step(**fields):
        jax.debug.callback(
            report_step,
            fields["num_steps"][1],
            fields["loss_this_step"][1],
            fields["step_size"][1],
            ordered=True,
        )

    use_block_solver = (
        args.density_mode == "parameterization" and args.fit_launch_angles and not args.breit_tuve
    )
    if use_block_solver:
        base_solver = BlockLevenbergMarquardt(
            rtol=args.rtol,
            atol=args.atol,
            descent=BlockDescent(medium_parameter_count),
            verbose=verbose_step if logger is not None else lambda **_: None,
        )
    else:
        base_solver = optx.LevenbergMarquardt(
            rtol=args.rtol,
            atol=args.atol,
            verbose=verbose_step if logger is not None else False,
        )
    iterate_history = [np.asarray(initial_state_jax).copy()]

    def record_iterate(value):
        if args.save_movie_frames:
            iterate_history.append(np.asarray(value).copy())

    solver = (
        RecordingLeastSquaresSolver(
            base_solver, record_iterate,
            report_convergence if logger is not None else None,
        )
        if args.save_movie_frames or logger is not None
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
    if args.save_movie_frames or logger is not None:
        jax.effects_barrier()
    optimizer_wall_seconds = time.perf_counter() - solve_started
    log(
        f"Optimistix LM finished: result={fit.result}, "
        f"steps={int(fit.stats['num_steps'])}, "
        f"elapsed={optimizer_wall_seconds:.1f}s"
    )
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
        ray_dim=args.ray_dim,
        fit_launch_angles=args.fit_launch_angles,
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
        optimizer_wall_seconds=optimizer_wall_seconds,
        optimizer_step_wall_seconds=np.asarray(optimizer_step_wall_seconds),
        optimizer_result=str(fit.result),
        optimizer_stats=str(fit.stats),
        optimizer_linear_solver="block_qr" if use_block_solver else "qr",
        reconstruction=args.density_mode,
        density_mode=args.density_mode,
        medium_parameters=np.asarray(fitted_medium_jax),
        initial_medium_parameters=np.asarray(initial_medium_jax),
        parameter_scales=parameter_scales,
        parameter_prior_sigmas=medium_prior_sigmas,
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
        ray_batch_size=args.ray_batch_size,
        rtol=args.rtol,
        atol=args.atol,
        forward_model=(
            "breit_tuve_midpoint_transmission_curve"
            if args.breit_tuve
            else f"differentiable_{args.ray_dim}d_ray_tracer"
        ),
        elapsed_seconds=time.perf_counter() - started,
    )
    if args.density_mode == "parameterization":
        output_data.update(
            parameters=np.asarray(fitted_medium_jax),
            initial_parameters=np.asarray(initial_medium_jax),
            parameter_names=parameter_names,
            density_function=getattr(density_func, "__name__", type(density_func).__name__),
        )
    output_data.update(analytic_output)
    frame_output = None
    if args.save_movie_frames:
        frame_output = make_movie_frames(
            args=args,
            azimuths=azimuths,
            parameter_names=parameter_names,
            residual=residual,
            density_from_medium=density_from_medium,
            elevations=elevations,
            fit=fit,
            frequencies=frequencies,
            frequencies_jax=frequencies_jax,
            geometry=geometry,
            initial_azimuths=initial_azimuths,
            initial_elevations=initial_elevations,
            iterate_history=iterate_history,
            log=log,
            make_model=make_model,
            make_model_from_density=make_model_from_density,
            observed_azimuths_jax=observed_azimuths_jax,
            observed_elevations_jax=observed_elevations_jax,
            observed_times=observed_times,
            receiver_r=receiver_r,
            split_state=split_state,
            tracer=tracer,
            true_density=true_density,
        )

    return TomographyResult(output_data, fit, frame_output)
