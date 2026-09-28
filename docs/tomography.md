# Tomography API

```python
from RayDen.io.backgrounds import load_geometry
from RayDen.io.observations import load_observations
from RayDen.io.initialization import load_initial_density, load_initial_angles
from RayDen.tomography import TomographyOptions, solve_tomography
import numpy as np

geometry = load_geometry("background.h5")
frequency, arrival_time, elevation, azimuth, indices = load_observations("observations.npz")
shape = tuple(len(geometry[k]) for k in ("lon", "lat", "altitude_km"))
initial_log_density = load_initial_density(
    "initial.npz", "", shape, geometry, False,
)
initial_elevation, initial_azimuth = load_initial_angles(
    "initial.npz", indices, len(frequency),
)
result = solve_tomography(
    geometry, frequency, arrival_time, elevation, azimuth,
    initial_log_density,
    initial_elevations=initial_elevation,
    initial_azimuths=initial_azimuth,
    observation_indices=indices,
    options=TomographyOptions(max_steps=20),
    logger=print,
)
print(result.optimizer.result)
np.savez("fit.npz", **result.data)
```

The solver accepts arrays and performs no file I/O. Geometry axes must be
strictly increasing and have at least two points. Density grid ordering is
(longitude, latitude, altitude). Frequencies are Hz, arrival times seconds,
angles and geographic coordinates degrees, and geometry altitude km.
Initial full-grid parameters are **log10 electron density in m^-3**.

For Chapman fits, set `chapman=True` and supply either three parameters
`[log10_Nm, hm_km, log_H_km]` or nine parameters grouped as each quantity's
intercept, east gradient, and north gradient. Gradients are per 100 km and
`log_H_km` is the natural logarithm of scale height in km.

`breit_tuve=True` selects the original midpoint analytic approximation.
The default ray model fits the receiver position evaluated at each observed
arrival time, jointly optimizing density and launch angles. Initial angles
default to the observed angles if omitted. All numerical defaults and formulas
are retained from the research worker. Existing tracing imports enable JAX
float64. Solver failure is returned in `result.optimizer.result`, not raised.

`save_movie_frames=True` records iterates and returns an NPZ-compatible dictionary
in `result.frames`. Save it with `np.savez_compressed(path, **result.frames)`.
For reference rays also set `include_true_rays=True` and pass a `true_density`
array in m^-3, already aligned with the geometry grid. Analytic fits do not
produce ray movie frames. Background filenames/hours belong to the caller;
add them to saved metadata if needed.

## Module responsibilities

- `options.py`: immutable numerical configuration.
- `parameterizations.py`: density evaluation and optimization-state unpacking.
- `forward.py`: ray/Breit–Tuve predictions and observation misfit.
- `residuals.py`: combines misfit with density, angle, and smoothness priors.
- `inversion.py`: public solve API, solver recording, and fitted results.
- `_diagnostics.py`: optional movie-frame arrays.
- `_physics.py`: preserves the worker's more precise analytic constants,
  separate from the existing rounded ray-tracing constants.

The original research worker is unchanged and can be adapted separately to
call this API. `initialization.py` remains available for future numerical
initialization methods; file loaders remain in `RayDen.io`.
