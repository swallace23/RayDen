import jax.numpy as jnp
from ..constants import B_E, R_E

def B_dip_1d(r, args):
    """
    Dipole magnetic field for a 1D vertical ray.

    Parameters
    ----------
    r : array-like, shape (1,)
        Altitude coordinate [m].
    args : tuple
        (mhat,), where mhat has shape (2,) in the local x-z plane.

    Returns
    -------
    ndarray, shape (2,)
        Magnetic-field vector [T] in the local x-z plane.
    """
    (mhat,) = args
    z = r[0]

    r_geo = jnp.array([0.0, R_E + z])
    rnorm = jnp.linalg.norm(r_geo)
    rhat = r_geo / rnorm

    B = B_E * (R_E / rnorm)**3 * (
        3 * jnp.dot(mhat, rhat) * rhat - mhat
    )
    return  jnp.array([B[-1]])

def B_dip_2d(r,args):
    (mhat,) = args
    x,z = r
    r_geo = jnp.array([x, R_E + z])
    rnorm = jnp.linalg.norm(r_geo)
    rhat = r_geo / rnorm
    return B_E * (R_E / rnorm)**3 * (
        3 * jnp.dot(mhat, rhat) * rhat - mhat
    )

def B_dip_3d(r,args):
    (mhat,) = args
    x,y,z = r
    r_geo = jnp.array([x,y, R_E + z])
    rnorm = jnp.linalg.norm(r_geo)
    rhat = r_geo / rnorm
    return B_E * (R_E / rnorm)**3 * (
        3 * jnp.dot(mhat, rhat) * rhat - mhat
    )

