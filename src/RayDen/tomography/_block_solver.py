"""Block QR for LM steps with shared density parameters and per-ray angles."""

from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.scipy.linalg import solve_triangular
import optimistix as optx


class RayBlocks(NamedTuple):
    ray_residual: jax.Array
    medium_residual: jax.Array
    ray_medium_jacobian: jax.Array
    ray_angle_jacobian: jax.Array
    medium_jacobian: jax.Array


def _block_qr_step(blocks, damping):
    """Eliminate angle increments from one damped linear least-squares problem."""
    ray_count, _, medium_size = blocks.ray_medium_jacobian.shape
    dtype = blocks.ray_medium_jacobian.dtype
    sqrt_damping = jnp.sqrt(damping)
    angle_damping = sqrt_damping * jnp.eye(2, dtype=dtype)
    angle_columns = jnp.concatenate((
        blocks.ray_angle_jacobian,
        jnp.broadcast_to(angle_damping, (ray_count, 2, 2)),
    ), axis=1)
    ray_system = jnp.concatenate((
        blocks.ray_medium_jacobian, -blocks.ray_residual[..., None],
    ), axis=2)
    ray_system = jnp.pad(ray_system, ((0, 0), (0, 2), (0, 0)))

    # Project the density columns and RHS off the local angle columns.
    # This is square-root elimination, so it does not form normal equations.
    angle_q, angle_r = jnp.linalg.qr(angle_columns)
    angle_projection = angle_q.mT @ ray_system
    reduced_rays = ray_system - angle_q @ angle_projection

    medium_prior = jnp.column_stack((blocks.medium_jacobian, -blocks.medium_residual))
    medium_damping = jnp.pad(sqrt_damping * jnp.eye(medium_size, dtype=dtype), ((0, 0), (0, 1)))
    reduced_system = jnp.concatenate((
        reduced_rays.reshape(-1, medium_size + 1), medium_prior, medium_damping,
    ))
    medium_q, medium_r = jnp.linalg.qr(reduced_system[:, :-1])
    medium_step = solve_triangular(medium_r, medium_q.T @ reduced_system[:, -1])

    # Recover both angle increments per ray using the shared density step.
    angle_rhs = angle_projection[..., -1] - angle_projection[..., :-1] @ medium_step
    angle_step = solve_triangular(angle_r, angle_rhs[..., None])[..., 0]
    return jnp.concatenate((medium_step, angle_step[:, 0], angle_step[:, 1]))


class BlockDescent(optx.AbstractDescent):
    medium_size: int

    def init(self, y, f_info_struct):
        ray_count = (y.size - self.medium_size) // 2
        prior_size = f_info_struct.residual.size - 5 * ray_count
        dtype = y.dtype
        return RayBlocks(
            jnp.zeros((ray_count, 5), dtype), jnp.zeros(prior_size, dtype),
            jnp.zeros((ray_count, 5, self.medium_size), dtype),
            jnp.zeros((ray_count, 5, 2), dtype),
            jnp.zeros((prior_size, self.medium_size), dtype),
        )

    def query(self, y, f_info, state):
        ray_count = state.ray_residual.shape[0]

        def split_rows(values):
            receiver = values[:3 * ray_count].reshape(ray_count, 3)
            angles = values[-2 * ray_count:].reshape(2, ray_count).T
            return jnp.concatenate((receiver, angles), axis=1), values[3 * ray_count:-2 * ray_count]

        ray_residual, medium_residual = split_rows(f_info.residual)
        # All elevation columns have disjoint ray rows. The same holds for
        # azimuth. One JVP for each angle family recovers all those columns.
        medium_seeds = jnp.pad(jnp.eye(self.medium_size, dtype=y.dtype),
                               ((0, 0), (0, 2 * ray_count)))
        angle_seeds = jnp.pad(jnp.repeat(jnp.eye(2, dtype=y.dtype), ray_count, axis=1),
                              ((0, 0), (self.medium_size, 0)))

        def columns(seed):
            return split_rows(f_info.jac.mv(seed))

        ray_columns, medium_columns = jax.vmap(columns, out_axes=(2, 1))(
            jnp.concatenate((medium_seeds, angle_seeds)),
        )
        return RayBlocks(
            ray_residual, medium_residual, ray_columns[..., :self.medium_size],
            ray_columns[..., self.medium_size:], medium_columns[:, :self.medium_size],
        )

    def step(self, step_size, state):
        # Match Optimistix LM's damping convention, including very small steps.
        finfo = jnp.finfo(step_size.dtype)
        safe_step = jnp.where(step_size > finfo.eps, step_size, 1.)
        damping = jnp.where(step_size > finfo.eps, 1. / safe_step, finfo.max)
        step = _block_qr_step(state, damping)
        result = optx.RESULTS.where(jnp.all(jnp.isfinite(step)), optx.RESULTS.successful,
                                    optx.RESULTS.nonfinite)
        return step, result


class BlockLevenbergMarquardt(optx.AbstractGaussNewton):
    """Use Optimistix's LM trust region and convergence with a block QR step."""

    rtol: float
    atol: float
    descent: BlockDescent
    verbose: Callable[..., None]
    norm: Callable = optx.max_norm
    search: optx.ClassicalTrustRegion = optx.ClassicalTrustRegion()
