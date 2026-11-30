# Tomography API

Tomography selects **parameterization** or **grid**, independently of the
NFNC/WFWC propagation physics. There is no Chapman-specific inversion mode.

## Fit a density parameterization

Pass any JAX-compatible `density_func(position, parameters)` returning scalar
electron density in m^-3. `initial_medium_parameters` defines the flat vector
that the solver fits. The same function is evaluated directly during ray
tracing and sampled to create the output density grid; no interpolation or
altitude taper is applied to a parameterized model.

```python
import numpy as np
from RayDen.models.density import chap
from RayDen.tomography import TomographyOptions, solve_tomography

result = solve_tomography(
    geometry, frequencies, observed_times, elevations, azimuths,
    initial_medium_parameters=[1e11, 250e3, 40e3],
    density_func=chap,                         # built-in or your own function
    parameter_scales=[1e10, 20e3, 5e3],       # physical change per optimizer unit
    parameter_prior_sigmas=[5e10, 50e3, 10e3],
    parameter_names=["Nm_m3", "hm_m", "H_m"],
    options=TomographyOptions(
        density_mode="parameterization", background="NFNC",
        fit_launch_angles=False, t_max_ms=10., max_steps=100,
    ),
    logger=print,
)
print(result.data["parameters"])
np.savez("fit.npz", **result.data)
```

Parameter units and transformations belong to the supplied function. `chap`
expects physical peak density, height, and scale height; `chapman_linear`
expects its documented logarithmic coefficients. FIRIC accepts its own nine
parameters. The solver does not interpret a nine-element vector as Chapman.
There is no fixed parameter-count restriction: the function must accept the
supplied vector and return a scalar for a single ray position.

Positions match the forward tracer: 3D uses `[east, north, altitude]` in meters
relative to the transmitter; 2D uses `[along-track distance, altitude]` in the
TX–RX plane. Parameterized output densities are sampled at these same local
coordinates on the geographic geometry grid. Spatial reference points or
geographic conversions required by a custom model belong in its function or
wrapper. Unlike the previous implicit Chapman convention, the solver does not
shift horizontal model intercepts to the geographic grid center.

### FIRIC

```python
from RayDen.models.density import firic

# initial_firic can be obtained from est_firic_params(...), or supplied directly.
result = solve_tomography(
    geometry, frequencies, observed_times, elevations, azimuths,
    initial_firic,
    density_func=firic,
    parameter_scales=[5., 5., 20., 10., 20., 30., 5., 10., 20.],
    parameter_names=["cE", "cF1", "cF2", "hmE", "hmF1", "hmF2",
                     "gamma_m_E", "gamma_m_F1", "gamma_m_F2"],
    options=TomographyOptions(
        density_mode="parameterization", background="NFNC",
        fit_launch_angles=False, t_max_ms=10., max_steps=100,
    ),
)
fitted_firic = result.data["parameters"]
```

All nine FIRIC parameters enter the fit. Measurements must probe the layers
whose parameters you want to recover: E-layer rays alone do not determine the
F-region profile. Choose prior widths according to the information available.
The optimization is unconstrained; enforce model-specific parameter domains
through your density function's parameter transformations when needed.

### Scaling and priors

`parameter_scales` and `parameter_prior_sigmas` accept a positive scalar or one
value per parameter. Internally the medium state is a dimensionless offset:
`parameters = initial_parameters + optimizer_state * parameter_scales`.
This permits fitting raw SI parameters without mixing 1e11 densities and 1e5
heights in the optimizer. Default scales are `max(abs(initial_parameters), 1)`
for parameterizations and 1 dex for grids. Parameterization prior widths default
to these scales; grid priors default to `prior_sigma_dex`. Supply explicit
scales/prior widths when the parameters' useful variation differs from these
defaults. Priors are centered on the initial physical parameters and weighted
by `regularization_weight`; zero disables medium priors.

`result.data["parameters"]`, `initial_parameters`, and `parameter_names` contain
parameterized fit results. Both modes also return physical `medium_parameters`,
`initial_medium_parameters`, `parameter_scales`, and `parameter_prior_sigmas`.
`result.optimizer.value` contains scaled medium offsets, followed by angles if
angles are fitted. `result.data["density"]` always contains the sampled density
in m^-3, ordered `(longitude, latitude, altitude)`.

## Fit a density grid

```python
result = solve_tomography(
    geometry, frequencies, observed_times, elevations, azimuths,
    np.log10(initial_density_m3),
    options=TomographyOptions(density_mode="grid", background="NFNC"),
)
```

Each grid node is an independent log10 density parameter. The input can have
the grid shape or be flattened; its size must match the geometry. Grid rays use
geographic trilinear interpolation and the configured lower-altitude taper.
`horizontal_gradient_weight` enables horizontal smoothness regularization in
grid ray inversions. It is not applicable to arbitrary parameter vectors.

## Geometry, physics, and diagnostics

Geometry contains increasing `lon`, `lat` axes in degrees, `altitude_km`, and
station coordinates `tx_lon`, `tx_lat`, `rx_lon`, `rx_lat`. Each grid axis needs
at least two samples. Frequencies are Hz, observed arrival times seconds, and
launch angles degrees. The solver itself performs no file I/O.

`background="NFNC"` uses density alone and supports 2D/3D tomography. WFWC
requires 3D and includes fixed magnetic and collision backgrounds. Its defaults
are the existing dipole and exponential collision models. To mix fixed smooth
and sampled fields, pass `magnetic=parameterization(func, args)` or
`magnetic=grid(axes, B_samples)` and likewise `collision=...`, using the helpers
from `RayDen.rt`. These fields are held fixed; density parameters are fitted.
See [forward-model backgrounds](forward-model.md) for units and conventions.

The ray residual fits receiver positions at measured arrival times. By default,
launch angles are fitted too, with angle priors. Set `fit_launch_angles=False`
to fit only density and use the observed angles unchanged; initial angle
overrides are ignored in this mode. Planar inversion requires NFNC and fixed
angles, and supports either a parameterized density or a grid. `breit_tuve=True`
uses the midpoint transmission-curve approximation with either density mode;
parameterized midpoint profiles are evaluated directly at the sampled heights.

Pass `logger=print` for setup, trial costs, acceptance and convergence checks,
step timings, and solver status. Compilation can cause initial silence.
Inspect `result.optimizer.result` for convergence; exhausting steps is returned
rather than raised. Ray-tracing imports enable JAX float64.

`save_movie_frames=True` returns density, ray trajectories, physical parameter
histories, and costs in `result.frames`, using the same residual as the fit.
`include_true_rays=True` additionally requires a `true_density` grid in m^-3.
Breit–Tuve does not produce ray movie frames. Save with
`np.savez_compressed("frames.npz", **result.frames)`.

## Migration

Replace `TomographyOptions(chapman=True)` with
`TomographyOptions(density_mode="parameterization")` and pass `density_func`.
Convert the initial vector if the new function expects different units; for
example `chap` uses `[Nm, hm_m, H_m]`, not `[log10_Nm, hm_km, ln_H_km]`.
Custom logarithmic wrappers remain supported. Replace result keys
`chapman_parameters`/`chapman_parameter_names` with `parameters`/`parameter_names`.
The Chapman-specific sigma options have been replaced by
`parameter_prior_sigmas`. For grids select `density_mode="grid"` (the default).
Existing notebooks have not been modified.

## Receiver-targeted synthetic measurements

`RayDen.rt.find_launch_solutions` searches a fixed background for launch angles
and propagation times. Pass a configured 3-D tracer and a receiver position in
its local Cartesian coordinates (meters). A vertically varying Chapman density
can still be traced in three spatial dimensions:

```python
from functools import partial
import jax.numpy as jnp
import numpy as np
from RayDen.models.density import chap
from RayDen.rt.tracing import make_model, make_tracer
from RayDen.rt import find_launch_solutions

# Direct chap uses Nm in m^-3, hm in meters, H in meters, without logs.
model = make_model(chap, jnp.array([1e11, 250e3, 40e3]))
# NFNC omits magnetic field and collisions. WFWC models work with the same API.
tracer = partial(
    make_tracer("NFNC", model, dim=3, N_steps=1200, use_event=False),
    model,
)
frequencies = np.array([3e6, 3.1e6])
solutions = find_launch_solutions(
    tracer,
    frequencies,
    receiver_r=[400e3, 0., 0.],  # 400 km east, at ground level
    launch_alt_m=10.,
    t_max=10e-3,
    target_tolerance_m=100.,
)
valid = np.array([s["target_reached"] for s in solutions])
observed_frequencies = frequencies[valid]
elevations = np.array([s["elevation_deg"] for s in solutions])[valid]
azimuths = np.array([s["azimuth_deg"] for s in solutions])[valid]
observed_times = np.array([s["arrival_time_s"] for s in solutions])[valid]
```

Angles are degrees: elevation above horizontal, azimuth from east toward north.
The search uses the first descending crossing of receiver altitude, solves
along-track landing range with Brent's method, and corrects azimuth for
cross-track miss. Successful neighboring frequencies seed subsequent searches.
It returns one candidate per frequency; a failed candidate must not be used as
an observation. Multiple propagation branches may exist, and some frequencies
cannot reach the receiver. Increase `N_steps` to check time and angle accuracy.

For synthetic tomography with matching physics, use the same propagation
background, density profile, magnetic field, collisions, launch altitude, and
Hamiltonian as the inversion. For full-grid models also match the grid and taper.
The direct uniform `chap` model matches a parameterized inversion using the same `chap` function, physical
parameters, and `background="NFNC"`. The direct NFNC example above demonstrates the
search API; it uses different physics from the default tomography forward model.
The launch search was ported from `haystack_26X/ionosonde/pyiri_get_launch.py`.


## Linearly varying Chapman backgrounds

`RayDen.models.density.chapman_linear` remains an ordinary density function.
It uses six coefficients in 2D or nine in 3D, grouped by log10 peak density,
peak altitude in km, and natural-log scale height in km. Slopes are per 100 km.
Pass it as `density_func=chapman_linear` with
`density_mode="parameterization"`; its intercepts are at the transmitter.
Choose `ray_dim=2, background="NFNC", fit_launch_angles=False` for a planar fit.

## Plotting receiver-targeted rays

After `find_launch_solutions`, reuse its configured 3-D tracer:

```python
from RayDen.rt import plot_ray_trajectories
import matplotlib.pyplot as plt

fig, ax, ray_paths = plot_ray_trajectories(
    configured_tracer,
    freqs,
    solutions,
    receiver_r=receiver_r,
    launch_alt_m=10.,  # match the launch search
    t_max=.01,        # match the launch search
    include_failed=False,
)
plt.show()
# fig.savefig("ray_trajectories.png", dpi=200, bbox_inches="tight")
```

Install the optional dependency with `pip install 'RayDen[plotting]'`.
The function retraces the solutions and plots along-track distance against
altitude in km, with a frequency colorbar in MHz and transmitter/receiver
markers. Paths end at the interpolated first descending crossing of receiver
altitude. `include_failed=True` adds finite failed searches as faint dashed
lines; NaN launch angles are always skipped. Returned `ray_paths` includes
positions, times, and along/cross-track coordinates. No IRI files are needed.
This adapts the summer repository's `plot_simulated_ray_coverage`.

### Launch search with a 2-D tracer

Bind the model and explicitly select `dim=2` in the search:

```python
from functools import partial

trace = make_tracer("NFNC", model, dim=2, N_steps=1200, use_event=False)
configured_tracer = partial(trace, model)
solutions = find_launch_solutions(
    configured_tracer, freqs, receiver_r=receiver_r, dim=2,
)
fig, ax, ray_paths = plot_ray_trajectories(
    configured_tracer, freqs, solutions, receiver_r=receiver_r,
)
```

The planar tracer's x coordinate is distance toward the receiver, not
necessarily geographic east. Its density slopes must be
defined in that plane. The search solves only elevation, sets returned azimuth
to the straight-line east/north bearing, and disables azimuth corrections.
`receiver_r` remains a geographic local [east, north, altitude] vector in meters.
The plot automatically lifts [x, altitude] trajectories into that bearing.
Use `use_event=False` to retain fixed sampling and interpolate the landing.
Planar tracing uses NFNC. WFWC requires the full 3-D magnetic geometry.
