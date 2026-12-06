"""Synthetic vertical-incidence observations and parameterized WFWC inversion."""

from dataclasses import asdict, replace
import json

import jax
import jax.numpy as jnp
import numpy as np
from diffrax import RESULTS

from ..models.collisions import coll_3d_exp
from ..models.density import chap, firic
from ..models.magnetic import B_dip_3d
from ..rt import CashKarpOptions, make_wfwc_tracer, parameterization
from .inversion import solve_tomography
from .options import TomographyOptions


PROFILES = {
    "chapman": (chap, ("Nm_m3", "hm_m", "H_m")),
    "firic": (firic, ("cE", "cF1", "cF2", "hmE", "hmF1", "hmF2",
                     "gamma_m_E", "gamma_m_F1", "gamma_m_F2")),
}
VERTICAL_ADAPTIVE = CashKarpOptions(max_steps=12000)


def _backgrounds(dipole_scale=1.):
    if not np.isfinite(dipole_scale) or dipole_scale <= 0:
        raise ValueError("dipole_scale must be finite and positive")
    return (
        parameterization(B_dip_3d, (jnp.array([0., 0., dipole_scale]),)),
        parameterization(coll_3d_exp, (1e5, 90e3, 15e3, 1.)),
    )


def _profile(model, parameters):
    if model not in PROFILES:
        raise ValueError("model must be 'chapman' or 'firic'")
    density, names = PROFILES[model]
    parameters = np.asarray(parameters, dtype=float)
    if parameters.shape != (len(names),) or not np.all(np.isfinite(parameters)):
        raise ValueError(f"{model} requires a finite parameter vector ordered {names}")
    if np.any(parameters[:3] < 0) or np.any(parameters[3:] <= 0):
        raise ValueError(f"Invalid {model} profile parameters")
    if model == "chapman" and np.any(parameters == 0):
        raise ValueError("Chapman peak density, height, and scale height must be positive")
    return density, names, parameters


def vertical_observations(model, parameters, frequencies_hz, *,
                          n_steps=4000, t_max_ms=8., mode="O", dipole_scale=1.,
                          batch_size=None, adaptive=VERTICAL_ADAPTIVE,
                          landing_tolerance_m=None):
    """Generate first ground-return times at fixed 90-degree elevation."""
    density, _, parameters = _profile(model, parameters)
    frequencies = np.asarray(frequencies_hz, dtype=float)
    if (frequencies.ndim != 1 or not frequencies.size
            or not np.all(np.isfinite(frequencies) & (frequencies > 0))):
        raise ValueError("frequencies_hz must be a nonempty vector of positive frequencies")
    if not np.isfinite(t_max_ms) or t_max_ms <= 0:
        raise ValueError("t_max_ms must be finite and positive")
    if mode not in ("O", "X"):
        raise ValueError("mode must be 'O' or 'X'")
    if landing_tolerance_m is not None and (
        not np.isfinite(landing_tolerance_m) or landing_tolerance_m <= 0
    ):
        raise ValueError("landing_tolerance_m must be finite and positive")

    trace = make_wfwc_tracer(
        parameterization(density, jnp.asarray(parameters)),
        *_backgrounds(dipole_scale),
        N_steps=n_steps, use_event=False, track_polarization=False, mode=mode,
        adaptive=adaptive,
    )

    @jax.jit
    def return_time(frequency):
        if landing_tolerance_m is not None:
            ray = trace.landing(frequency, 10., 90., 0., t_max_ms * 1e-3, 0.)
            miss = jnp.linalg.norm(ray.ys[0][0])
            valid = (ray.result == RESULTS.event_occurred) & (miss <= landing_tolerance_m)
            return jnp.where(valid, ray.ts[0], jnp.nan)
        ray = trace(frequency, h0=10., theta=90., phi=0., T=t_max_ms * 1e-3)
        altitude = ray.ys[0][:, 2]
        crossings = (altitude[:-1] > 0) & (altitude[1:] <= 0)
        index = jnp.argmax(crossings)
        depth = altitude[index] - altitude[index + 1]
        fraction = altitude[index] / jnp.where(depth > 0, depth, 1.)
        arrival = ray.ts[index] + fraction * (ray.ts[index + 1] - ray.ts[index])
        return jnp.where(jnp.any(crossings), arrival, jnp.nan)

    times = np.asarray(jax.lax.map(return_time, jnp.asarray(frequencies), batch_size=batch_size))
    returned = np.isfinite(times)
    if not returned.any():
        raise ValueError("No ground returns. Check the frequency range, trace duration, and profile.")
    return {
        "model": model,
        "frequency_hz": frequencies[returned],
        "arrival_time_s": times[returned],
        "n_steps": n_steps,
        "t_max_ms": t_max_ms,
        "mode": mode,
        "dipole_scale": dipole_scale,
        "adaptive_options": json.dumps(asdict(adaptive) if adaptive is not None else None),
    }


def solve_vertical_tomography(model, frequencies_hz, arrival_times_s,
                              initial_parameters, *, options=None, logger=None,
                              parameter_scales=None, parameter_prior_sigmas=None,
                              dipole_scale=1., adaptive=VERTICAL_ADAPTIVE):
    """Fit a horizontally homogeneous profile to monostatic WFWC echoes."""
    density, names, parameters = _profile(model, initial_parameters)
    options = replace(
        options if options is not None else TomographyOptions(n_steps=4000, t_max_ms=8.),
        background="WFWC", density_mode="parameterization", fit_launch_angles=False,
        breit_tuve=False, ray_dim=3, launch_alt_km=0.01,
        adaptive=adaptive,
    )
    times = np.asarray(arrival_times_s, dtype=float)
    if np.any((times <= 0) | (times > options.t_max_ms * 1e-3)):
        raise ValueError("Arrival times must be positive and within the trace duration")

    # The generic solver uses these axes to sample its reported profile.
    # The tracer evaluates the parameterization directly.
    geometry = dict(lon=[0., 0.01], lat=[0., 0.01], altitude_km=np.arange(0., 801.),
                    tx_lon=0., tx_lat=0., rx_lon=0., rx_lat=0.)
    angles = np.full(times.shape, 90.)
    magnetic, collision = _backgrounds(dipole_scale)
    return solve_tomography(
        geometry, frequencies_hz, times, angles, np.zeros_like(angles), parameters,
        options=options, density_func=density, parameter_names=names, logger=logger,
        parameter_scales=parameter_scales, parameter_prior_sigmas=parameter_prior_sigmas,
        magnetic=magnetic, collision=collision,
    )
