"""Evaluate arbitrary density parameterizations or log-density grids."""
import jax
import jax.numpy as jnp
from ..constants import R_E
from ..coordinates import receiver_position


def grid_positions(geometry, dim=3):
    """Positions of the geographic output grid in the tracer's Cartesian frame.

    Three-dimensional positions are [east, north, altitude] from the
    transmitter. Two-dimensional positions are [distance along TX–RX, altitude].
    All components are meters, and altitude is measured above ground.
    """
    east = (jnp.deg2rad(jnp.asarray(geometry["lon"]) - geometry["tx_lon"])
            * R_E * jnp.cos(jnp.deg2rad(geometry["tx_lat"])))
    north = jnp.deg2rad(jnp.asarray(geometry["lat"]) - geometry["tx_lat"]) * R_E
    x, y, z = jnp.meshgrid(east, north, jnp.asarray(geometry["altitude_km"]) * 1e3,
                          indexing="ij")
    if dim == 2:
        receiver = receiver_position(geometry["tx_lon"], geometry["tx_lat"],
                                     geometry["rx_lon"], geometry["rx_lat"])
        bearing = receiver[:2] / jnp.linalg.norm(receiver[:2])
        return jnp.stack((x * bearing[0] + y * bearing[1], z), axis=-1)
    return jnp.stack((x, y, z), axis=-1)


def make_parameterization(
    *, args, expected_shape, geometry, medium_parameter_count, ray_count,
    density_func=None, initial_medium=None, parameter_scales=None,
):
    """Build output-grid evaluation and optimizer state decoding.

    The optimizer uses dimensionless offsets from initial_medium. Density
    functions always receive the physical parameters supplied by the user.
    Grid parameters are log10(N / m^-3); parameterized density returns m^-3.
    """
    if args.density_mode == "parameterization":
        points = grid_positions(geometry, args.ray_dim).reshape(-1, args.ray_dim)

        def density_from_medium(parameters):
            return jax.vmap(density_func, in_axes=(0, None))(
                points, parameters
            ).reshape(expected_shape)
    else:
        def density_from_medium(parameters):
            return 10.0 ** parameters.reshape(expected_shape)

    initial = jnp.zeros(medium_parameter_count) if initial_medium is None else initial_medium
    scales = jnp.ones(medium_parameter_count) if parameter_scales is None else parameter_scales

    def split_state(state):
        medium = initial + state[:medium_parameter_count] * scales
        elevation = state[medium_parameter_count:medium_parameter_count + ray_count]
        azimuth = state[medium_parameter_count + ray_count:medium_parameter_count + 2 * ray_count]
        return medium, elevation, azimuth

    return density_from_medium, split_state
