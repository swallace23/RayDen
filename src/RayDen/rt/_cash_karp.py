"""Fontell §4.5 Cash–Karp integration for the (position, wavevector) ray state."""

from dataclasses import dataclass
import math
from typing import ClassVar

from diffrax import (
    AbstractERK, AbstractStepSizeController, ButcherTableau, RESULTS,
    ThirdOrderHermitePolynomialInterpolation,
)
from equinox import field
from jax import lax, tree_util
import jax.numpy as jnp
import numpy as np


@dataclass(frozen=True)
class CashKarpOptions:
    """Adaptive ray integration settings. Step sizes are in seconds.

    Absolute position and wavevector tolerances are in m and rad/m, respectively.
    max_steps limits trial steps independently of the saved trajectory length.
    """

    position_atol: float = 1e-8
    position_rtol: float = 1e-8
    wavevector_atol: float = 1e-8
    wavevector_rtol: float = 1e-8
    initial_step: float = 1e-7
    max_step: float = 1e-6
    max_steps: int = 100_000

    def __post_init__(self):
        for name in ("position_atol", "wavevector_atol", "initial_step", "max_step"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("position_rtol", "wavevector_rtol"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if type(self.max_steps) is not int or self.max_steps < 1:
            raise ValueError("max_steps must be a positive integer")


_B5 = np.array([37/378, 0, 250/621, 125/594, 0, 512/1771])
_B4 = np.array([2825/27648, 0, 18575/48384, 13525/55296, 277/14336, 1/4])


class CashKarp(AbstractERK):
    """Embedded six-stage, fifth/fourth-order Cash–Karp pair."""

    tableau: ClassVar[ButcherTableau] = ButcherTableau(
        c=np.array([1/5, 3/10, 3/5, 1, 7/8]),
        a_lower=(
            np.array([1/5]),
            np.array([3/40, 9/40]),
            np.array([3/10, -9/10, 6/5]),
            np.array([-11/54, 5/2, -70/27, 35/27]),
            np.array([1631/55296, 175/512, 575/13824, 44275/110592, 253/4096]),
        ),
        b_sol=_B5,
        b_error=_B5 - _B4,
    )
    interpolation_cls: ClassVar = ThirdOrderHermitePolynomialInterpolation.from_k

    def order(self, terms):
        return 5

    def step(self, terms, t0, t1, y0, args, solver_state, made_jump):
        y1, error, dense, state, result = super().step(
            terms, t0, t1, y0, args, solver_state, made_jump,
        )
        # The sixth stage is at 7/8 of the step. Hermite interpolation needs
        # the derivative at the fifth-order endpoint, on the same ray branch.
        endpoint_derivative = terms.vf(t1, y1, args)
        dense["k"] = tree_util.tree_map(
            lambda stages, derivative: jnp.stack((stages[0], (t1 - t0) * derivative)),
            dense["k"], endpoint_derivative,
        )
        return y1, error, dense, state, result


class FontellController(AbstractStepSizeController):
    options: CashKarpOptions = field(static=True)

    def wrap(self, direction):
        # Diffrax normalizes time to run forward inside the controller.
        return self

    def init(self, terms, t0, t1, y0, dt0, args, func, error_order):
        return t0 + min(self.options.initial_step, self.options.max_step), jnp.asarray(False)

    def adapt_step_size(self, t0, t1, y0, y1_candidate, args, y_error,
                        error_order, previous_rejected):
        options = self.options
        squared_errors = []
        for start, end, error, atol, rtol in zip(
            y0, y1_candidate, y_error,
            (options.position_atol, options.wavevector_atol),
            (options.position_rtol, options.wavevector_rtol),
        ):
            scale = atol + rtol * jnp.maximum(jnp.abs(start), jnp.abs(end))
            normalized = jnp.where(jnp.isfinite(end), error / scale, jnp.inf)
            squared_errors.append(jnp.sum(normalized**2))
        rms = lax.stop_gradient(jnp.sqrt(sum(squared_errors) / (y0[0].size + y0[1].size)))
        rms = jnp.where(jnp.isfinite(rms), rms, jnp.inf)
        accepted = rms <= 1
        max_factor = jnp.where(previous_rejected, 1., 10.)
        factor = jnp.clip(0.9 * rms**(-1 / error_order), 0.2, max_factor)
        next_start = jnp.where(accepted, t1, t0)
        next_end = next_start + jnp.minimum(options.max_step, (t1 - t0) * factor)
        result = RESULTS.where(next_end <= next_start, RESULTS.dt_min_reached, RESULTS.successful)
        return accepted, next_start, next_end, False, ~accepted, result
