import jax.numpy as jnp
def coll_1d_exp(r, args):
    """
    Exponential collision-frequency profile for a 1D vertical ray.
    """
    nu0, z0, Hnu, nu_floor = args
    z = r[0]

    return nu_floor + nu0 * jnp.exp(-(z - z0) / Hnu)
def coll_2d_exp(r, args):
    nu0, z0, Hnu, nu_floor = args
    z = r[1]
    return nu_floor + nu0 * jnp.exp(-(z - z0) / Hnu)
def coll_3d_exp(r, args):
    nu0, z0, Hnu, nu_floor = args
    z = r[-1]
    return nu_floor + nu0 * jnp.exp(-(z - z0) / Hnu)

