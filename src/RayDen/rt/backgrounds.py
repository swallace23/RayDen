"""Composable JAX backgrounds in local Cartesian coordinates (SI units)."""
from dataclasses import dataclass
from interpax import interp1d, interp2d, interp3d

import jax.numpy as jnp
import numpy as np


@dataclass(frozen=True)
class Background:
    """A function and its dynamic arguments, optionally tied to grid coordinates."""

    func: object
    args: object
    coordinates: tuple | None = None
    vector: bool = False


def parameterization(func, args=None, *, linearly_varying=False,
                     num_dims_to_vary=1, horizontal_slopes=None):
    """Wrap a built-in or custom JAX function ``func(position, args)``.

    Density and collision functions return scalars; magnetic functions return
    a three-component vector in the same Cartesian frame as the ray.

    For an altitudinal density profile, linearly_varying=True evaluates the
    baseline at zero horizontal coordinates, then multiplies it by
    ``1 + sum(horizontal_slopes[i] * position[i])`` at the ray position.
    num_dims_to_vary counts horizontal directions:
    1 uses x (along-track in 2D, east in 3D); 2 uses east and north in 3D.
    Slopes are fractional changes per meter (m^-1) and must contain one value per
    varying direction; a scalar is accepted for one direction. The reference
    profile is at the transmitter's horizontal origin. The base function keeps
    its original position-vector dimension, with altitude as the last entry.

    The returned args become (base_args, horizontal_slopes), retaining both as
    dynamic JAX leaves. Density is not clipped: choose slopes and a spatial
    domain where the multiplier stays nonnegative. Zero baseline density stays
    zero, and the horizontal gradient vanishes with the baseline profile.
    Existing horizontal dependence in func is evaluated only at the reference
    origin in this mode.
    """
    if not callable(func):
        raise TypeError("parameterization requires a callable")
    if not isinstance(linearly_varying, (bool, np.bool_)):
        raise ValueError("linearly_varying must be a boolean")
    if (isinstance(num_dims_to_vary, (bool, np.bool_))
            or not isinstance(num_dims_to_vary, (int, np.integer))
            or num_dims_to_vary not in (1, 2)):
        raise ValueError("num_dims_to_vary must be 1 or 2 horizontal dimensions")
    if not linearly_varying:
        if horizontal_slopes is not None:
            raise ValueError("horizontal_slopes requires linearly_varying=True")
        return Background(func, args)
    if horizontal_slopes is None:
        raise ValueError("linearly_varying=True requires horizontal_slopes")
    slopes = jnp.atleast_1d(jnp.asarray(horizontal_slopes, dtype=float))
    if slopes.shape != (num_dims_to_vary,) or not np.isfinite(np.asarray(slopes)).all():
        raise ValueError("horizontal_slopes must be finite with one value per varying dimension")

    def evaluate(r, parameters):
        r = jnp.asarray(r)
        if r.ndim != 1 or r.shape[0] - 1 < num_dims_to_vary:
            raise ValueError("num_dims_to_vary exceeds the ray's horizontal dimensions")
        base_args, density_slopes = parameters
        reference_position = r.at[:-1].set(0.)
        baseline = func(reference_position, base_args)
        if jnp.shape(baseline) != ():
            raise ValueError("linearly_varying requires a scalar density function")
        return baseline * (1. + jnp.dot(density_slopes, r[:num_dims_to_vary]))

    return Background(evaluate, (args, slopes))


def grid(axes, values, *, coordinates=None, method="linear", extrap=True):
    """Wrap a rectilinear grid with multilinear interpolation/extrapolation.

    ``axes`` is a tuple of 1–3 strictly increasing coordinate arrays in meters.
    Values have shape ``(n0, ..., nd)`` for scalars or ``(..., 3)`` for B [T].
    By default axes match all ray coordinates. To use an altitude-only profile
    in a 2D/3D ray, pass ``coordinates=(-1,)``. A 2D ray uses [x,z], a 3D ray
    [x,y,z]. Outside the grid the nearest cell is linearly extrapolated.
    Set method="cubic" for smooth interpolation; extrap=False returns NaN
    outside the grid.
    Interpolation is differentiable in position and values within each cell;
    gradients can jump at cell boundaries.
    """
    axes = tuple(np.asarray(axis, dtype=float) for axis in axes)
    if not 1 <= len(axes) <= 3:
        raise ValueError("grid requires 1, 2, or 3 axes")
    for axis in axes:
        if axis.ndim != 1 or len(axis) < 2 or not np.all(np.isfinite(axis)) or not np.all(np.diff(axis) > 0):
            raise ValueError("grid axes must be finite, strictly increasing arrays with at least two points")
    shape = tuple(len(axis) for axis in axes)
    values = jnp.asarray(values, dtype=float)
    if values.shape not in (shape, shape + (3,)):
        raise ValueError(f"grid values must have shape {shape} or {shape + (3,)}")
    if coordinates is None:
        coordinates = tuple(range(len(axes)))
    else:
        coordinates = tuple(coordinates)
    if len(coordinates) != len(axes) or any(not isinstance(i, int) for i in coordinates):
        raise ValueError("coordinates must contain one integer per grid axis")
    if method not in ("linear", "cubic"):
        raise ValueError("method must be linear or cubic")
    interpolate = (interp1d, interp2d, interp3d)[len(axes) - 1]

    def evaluate(r, args):
        grid_axes, samples = args
        query = tuple(r[i] for i in coordinates)
        return interpolate(*query, *grid_axes, samples, method=method, extrap=extrap)
    return Background(evaluate, (tuple(jnp.asarray(axis) for axis in axes), values),
                      coordinates, values.shape == shape + (3,))
