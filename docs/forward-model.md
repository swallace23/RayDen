# Tracer factories and backgrounds

`make_nfnc_tracer` uses density only and supports `dim=1`, `2`, or `3`.
`make_wfwc_tracer` uses density, magnetic field, and collision frequency and
requires `dim=3`. Each background independently selects `parameterization`
or `grid`. Both factories return `trace(f, h0=10., theta=30., phi=0., T=5e-3)`;
frequency is Hz, length is meters, angles are degrees, and time is seconds.
Compilation occurs on the first trace. The result is a Diffrax solution with
positions in `solution.ys[0]`, wavevectors in `solution.ys[1]`, and times in
`solution.ts`. With ground events enabled, samples after termination are `inf`.

```python
import jax.numpy as jnp
from RayDen.rt import parameterization, grid, make_nfnc_tracer, make_wfwc_tracer
from RayDen.models.density import chap
from RayDen.models.magnetic import B_dip_3d
from RayDen.models.collisions import coll_3d_exp

density = parameterization(chap, jnp.array([1e11, 250e3, 40e3]))
vertical = make_nfnc_tracer(density, dim=1, use_event=False)
solution = vertical(3e6, T=1e-3)

# Any built-in or custom JAX function with signature func(position, args).
magnetic = parameterization(B_dip_3d, (jnp.array([0., 0., 1.]),))
collision = parameterization(coll_3d_exp, (1e5, 90e3, 15e3, 1.))
trace = make_wfwc_tracer(density, magnetic, collision, use_event=False)
solution = trace(3e6, theta=45., phi=0., T=1e-3)
```

Density returns a scalar in m^-3, collision frequency a scalar in Hz, and B a
three-component vector in tesla in the ray's Cartesian frame. Custom smooth
functions must support JAX differentiation; sample non-JAX models onto a grid
before tracing.

## Adaptive Cash–Karp stepping

Pass `adaptive=CashKarpOptions()` to select Fontell’s adaptive Cash–Karp
method. Omitting `adaptive` selects fixed-step Tsit5. The options apply to
both the trajectory and the receiver-crossing solve.

```python
from RayDen.rt import CashKarpOptions, make_wfwc_tracer

trace = make_wfwc_tracer(
    density, magnetic, collision, mode="X", mode_switching=False,
    adaptive=CashKarpOptions(), N_steps=4000, use_event=False,
)
```

The defaults use separate position and wavevector tolerances of `1e-8`,
an initial step of `1e-7` s, and a maximum step of `1e-6` s. With adaptive
stepping, `N_steps` sets the number of regularly spaced output samples.
`CashKarpOptions.max_steps` limits internal trial steps, including rejected
steps. The solution reports accepted and rejected step counts in `stats`.
Adaptive mode switching locates bracketed \(X=1\) crossings within the
step. Fixed-step mode switching applies its crossing decision at the step
endpoint.
The default WFWC Hamiltonian uses Booker quartic above \(X=0.1\) when
\(|\mathbf Y|\geq 10^{-3}\). For nearly parallel rays, it switches back to
Appleton–Hartree above \(X=0.9\). The parallel guard uses the transverse
refractive index \(c|\mathbf k\times\hat{\mathbf B}|/\omega\), with a threshold
of \(10^{-3}\), so it stays well defined as the ray turns and \(|\mathbf k|\)
shrinks. These thresholds are numerical safeguards. For oblique rays in a
magnetized plasma, Booker quartic can follow the sharp turn near \(X=1\).

## Discrete and mixed backgrounds

```python
x = jnp.linspace(-500e3, 500e3, 11)
y = jnp.linspace(-500e3, 500e3, 11)
z = jnp.linspace(0., 600e3, 61)
# B_samples: shape (11, 11, 61, 3), e.g. sampled from IGRF.
# nu_samples: shape (11, 11, 61), e.g. derived from an MSIS background.
# Supply actual samples in SI units and rotate B into the local ray frame.
magnetic = grid((x, y, z), B_samples, method="linear")
collision = grid((x, y, z), nu_samples, method="linear")
trace = make_wfwc_tracer(density, magnetic, collision)
```

Any combination is supported: density can also use `grid((x,y,z), N_samples)`.
IGRF/MSIS model execution is separate from the tracer; this interface accepts
their sampled outputs or JAX-compatible function adapters.

Grids use interpax, following `haystack_26X/ionosonde/pyiri_get_launch.py`.
Axes must be finite, strictly increasing, with at least two samples each.
Scalar values have shape `(nx, ...)`, vector B values `(nx, ..., 3)`.
`method="linear"` is the default; `method="cubic"` selects smooth interpolation.
Linear interpolation has piecewise constant gradients, discontinuous at cell
boundaries. `extrap=True` extrapolates outside the grid; `extrap=False` returns
NaN there. Choose grid coverage appropriate for the full trajectory.

NFNC coordinates are `[z]`, `[x,z]`, or `[x,y,z]`. Select a vertical line or
plane containing the relevant density gradients for reduced-dimensional rays;
the factory does not infer a plane from a 3D grid. For a 2D grid use
`grid((x,z), N_xz)` and `dim=2`. A height-only profile can also be embedded in
any dimension with `grid((z,), N_z, coordinates=(-1,))`. Coordinate indices
refer to the ray position; omitted directions have zero background gradient.
For a tilted plane, express the supplied density in that plane's coordinates.

The existing `make_model` / `make_tracer` API remains available for tomography
and callers passing dynamic model arguments, with the same dimensional limits.
`make_tracer` no longer performs an arbitrary warmup ray at construction.

## Reciprocity diagnostic

```python
from RayDen.rt import check_reciprocity

# configured_tracer must use use_event=False.
check = check_reciprocity(
    configured_tracer,
    frequency_hz=3e6,
    launch_alt_m=10., elevation_deg=45., azimuth_deg=0.,
    t_max=arrival_time_s,  # or the duration of any segment to test
    position_tolerance_m=1.,
)
print(check["passed"], check["max_position_error_m"], check["return_miss_m"])
```

The diagnostic traces the forward segment, then relaunches from its final
position with the complete final wavevector negated, preserving its magnitude.
It compares `r_reverse(s)` to `r_forward(T-s)` and `k_reverse(s)` to
`-k_forward(T-s)` in the unchanged background. It does not reflect the background,
translate coordinates, reset the wavevector magnitude to its vacuum value, or
apply a ground bounce. A ground-return test uses a previously determined arrival
time; the diagnostic does not search for one. Agreement is numerical, within
position and wavevector tolerances, rather than bitwise identity. It tests ray
path reversibility, not amplitude or polarization reciprocity.

The result includes both raw solutions, aligned expected/reverse states,
per-sample position and wavevector errors, maxima, separate pass flags, and
return miss in meters. Nonfinite or truncated trajectories raise an error
rather than silently passing on their remaining samples.

Configured tracers now also accept paired `initial_position` and
`initial_wavevector` keyword arguments. They override altitude/launch angles in
the same coordinate frame; positions are meters and wavevectors rad/m.

## Linear horizontal variation of an altitude profile

Any scalar altitude profile, including Chapman, FIRIC, or a custom function,
can receive linear horizontal fractional density scaling without a separate
model function:

```python
density = parameterization(
    firic, firic_params,
    linearly_varying=True,
    num_dims_to_vary=2,
    horizontal_slopes=[2e-7, -1e-7],
)
trace = make_nfnc_tracer(density, dim=3, use_event=False)
# The same density object can be passed to make_wfwc_tracer.
```

This evaluates `N(x,y,z) = N_profile(z) * (1 + slope_x*x + slope_y*y)`.
`num_dims_to_vary` counts horizontal directions, independently of ray dimension:

- `1`: vary x, using one slope; valid for 2D or 3D tracing. In 2D x is distance
  in the ray plane; in 3D it is eastward distance.
- `2`: vary east and north, using two slopes; requires a 3D ray.

Slopes are **fractional changes per meter (m^-1)**. For example, `2e-7`
means a 2% increase over 100 km east, at every altitude. The baseline profile
is defined at horizontal coordinate zero, normally the transmitter. The backend
evaluates the supplied function with horizontal coordinates zeroed and the
original altitude and position-vector dimension retained. Existing horizontal
dependence in that function is replaced by this fractional scaling. Both the
altitude parameters and slopes remain differentiable.

At fixed z, N_profile(z) is constant with respect to x and y. Consequently
`dN/dx = N_profile(z)*slope_x`, `dN/dy = N_profile(z)*slope_y`, and every second
horizontal derivative is zero: density remains an affine (linear-with-intercept)
function of horizontal position. The absolute gradient changes with altitude;
the fractional gradient relative to the reference profile is specified by the
user. A zero baseline stays zero, so the variation does not add density to the
empty lower atmosphere.

Choose slopes/domain for which `1 + slope_x*x + slope_y*y >= 0`; no clipping
is applied. This condition preserves nonnegative density for any nonnegative
altitude profile. `linearly_varying=False` evaluates the function unchanged.

**Migration:** horizontal_slopes now uses m^-1 instead of additive m^-4.
Do not reuse values such as `[2e4,-1e4]`. To match an old absolute gradient at
one reference height, divide it by the reference density there. For example,
at a Chapman peak of 1e11 m^-3, `[2e4,-1e4]` becomes `[2e-7,-1e-7]`.
This matches at the reference height, with smaller absolute changes where the
baseline is smaller.

The legacy model constructor accepts the same options:

```python
model = make_model(
    firic, firic_params,
    linearly_varying=True, num_dims_to_vary=1, horizontal_slopes=2e-7,
)
```

For a linearly varying `Background`, `density.args` contains
`(original_profile_args, horizontal_slopes)`. This is a forward-model option;
it does not automatically add slope parameters to the tomography fit vector.

## Horizontal ray view

`plot_horizontal_ray_trajectories` accepts the same arguments as
`plot_ray_trajectories` and plots east versus north in kilometers with equal
axis scales:

```python
from RayDen.rt import plot_horizontal_ray_trajectories

fig, ax, ray_paths = plot_horizontal_ray_trajectories(
    configured_tracer, freqs, solutions, receiver_r=receiver_r,
    tx_label="Millstone", rx_label="Dartmouth",
)
plt.show()
```

Both views color rays by frequency, mark the stations, and end paths at their
first descending receiver-altitude crossing. Set `include_failed=True` to show
finite failed solutions as dashed lines. Returned paths include `east_km` and
`north_km` as well as the full 3D positions. For 2D tracing, the horizontal
view projects along-track positions onto the receiver bearing; cross-track
bending requires a 3D tracer. Match `t_max` and launch altitude to the search.

## Maximum fractional slope before the multiplier becomes negative

Use `max_horizontal_density_slope` with the original altitude function and args:

```python
import numpy as np
from RayDen.models.density import max_horizontal_density_slope

limit = max_horizontal_density_slope(
    firic, firic_params,
    altitudes_m=np.linspace(10., 400e3, 1001),
    horizontal_bounds_m=[[-65459., 0.], [0., 120091.]],
    direction=[2., -1.],
    return_details=True,
)
print(limit["max_slope_per_m"])
```

The result is now in **m^-1**, and the details key is `max_slope_per_m` instead
of `max_slope_m4`. The function normalizes direction and bounds the magnitude s
of the fractional slope vector `s * direction/norm(direction)`. Omit direction
for a slope-norm bound safe in every orientation; it is not an independent
allowance for each component. Omit return_details to receive just the number.
A single `(min,max)` horizontal pair supports 2D profiles; use dim=3 to evaluate
a 3D profile with an x-only slope.

For a zero density floor, the limit ensures the fractional multiplier stays
nonnegative across the entire horizontal box. It does not collapse to zero
when the altitude profile approaches zero. The example gives about 8.91e-6 m^-1;
the slope vector `[2e-7,-1e-7]` is well inside this limit and has multiplier
0.9748991 at the receiver corner.

Baseline validity is checked at the supplied altitude samples. Multiplier
positivity protects every altitude where the base profile is nonnegative.
The optional positive `density_floor_m3` constraint uses the sampled minimum
baseline density and requires denser sampling to resolve profile minima; no
between-sample positive-floor guarantee is made. A base profile already below
the requested floor is rejected. A direction that never lowers the multiplier
returns an infinite bound. The bound checks the whole box, not just TX–RX, and
does not protect positions outside it.
