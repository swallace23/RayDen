import jax.numpy as jnp
from ..constants import eps0, me, e
from ..coordinates import local_to_geodetic

def chap(r,args):
    z = r[-1]
    Nm, hm, H = args
    eta = (z-hm)/H
    return Nm*jnp.exp(0.5*(1-eta-jnp.exp(-eta)))

def chap_lin2d(r,args):
    x,z = r
    m_N, Nm0, m_h, hm0, m_H, H0 = args
    Nm = m_N*x + Nm0
    hm = m_h*x + hm0
    H  = m_H*x + H0

    eta = (z - hm)/H
    return Nm*jnp.exp(0.5*(1 - eta - jnp.exp(-eta)))

def chap_2d(r, args):
    z = r[-1]
    return chap(jnp.array([z]), args)
def chap_lin3d(r,args):
    x,y,z = r
    mx_N, my_N, Nm0, mx_h, my_h, hm0, mx_H, my_H, H0 = args
    Nm = mx_N*x +my_N*y+ Nm0
    hm = mx_h*x +my_h*y+ hm0
    H  = mx_H*x +my_H*y+ H0

    eta = (z - hm)/H
    return Nm*jnp.exp(0.5*(1 - eta - jnp.exp(-eta)))

def chap_gen(lam,z): return jnp.exp(lam*(1-z-jnp.exp(-z)))

def firic_N_1d(r, args):
    coeffs, hmD, hmE, hmF1, hmF2, gamma_m_D, gamma_m_E, gamma_m_F1, gamma_m_F2 = args
    c1,c2,c3,c4 = coeffs
    z = r[-1]
    z_km = z/1e3
    fp2_MHz2 = (c1*chap_gen(1,jnp.sqrt(2)*(z_km-hmD)/gamma_m_D)+
            c2*chap_gen(1/2,2*(z_km-hmE)/gamma_m_E)+
            c3*chap_gen(1/2,2*(z_km-hmF1)/gamma_m_F1)+
            c4*chap_gen(1,jnp.sqrt(2)*(z_km-hmF2)/gamma_m_F2)
            )
    fp2_MHz2 = jnp.maximum(fp2_MHz2, 0.0)
    fp2_Hz2 = fp2_MHz2 * 1e12  # (MHz)^2 -> (Hz)^2

    return eps0 * me * (2*jnp.pi)**2 * fp2_Hz2 / e**2

def iri_N_3d(r, args):
    origin, interpolator = args
    lat0_rad, lon0_rad, alt0_m = origin
    lon, lat, alt = local_to_geodetic(
        r, lat0_rad, lon0_rad, alt0_m
    )
    return interpolator(lon, lat, alt)# Nm0 = 1.0e11

def trilinear_interpolate(x_axis, y_axis, z_axis, values, point):
    """Differentiable trilinear interpolation with linear extrapolation."""
    x, y, z = point

    def interval(axis, coordinate):
        index = jnp.clip(jnp.searchsorted(axis, coordinate) - 1, 0, len(axis) - 2)
        fraction = (
            (coordinate - axis[index])
            / (axis[index + 1] - axis[index])
        )
        return index, fraction

    ix, tx = interval(x_axis, x)
    iy, ty = interval(y_axis, y)
    iz, tz = interval(z_axis, z)

    c000 = values[ix, iy, iz]
    c001 = values[ix, iy, iz + 1]
    c010 = values[ix, iy + 1, iz]
    c011 = values[ix, iy + 1, iz + 1]
    c100 = values[ix + 1, iy, iz]
    c101 = values[ix + 1, iy, iz + 1]
    c110 = values[ix + 1, iy + 1, iz]
    c111 = values[ix + 1, iy + 1, iz + 1]

    c00 = c000 * (1.0 - tx) + c100 * tx
    c01 = c001 * (1.0 - tx) + c101 * tx
    c10 = c010 * (1.0 - tx) + c110 * tx
    c11 = c011 * (1.0 - tx) + c111 * tx
    c0 = c00 * (1.0 - ty) + c10 * ty
    c1 = c01 * (1.0 - ty) + c11 * ty
    return c0 * (1.0 - tz) + c1 * tz

def tomography_density(r, args):
    """Interpolate a dynamic density grid in the tracer's local coordinates."""
    origin, lon, lat, altitude_m, density, taper_m = args
    lat0_rad, lon0_rad, alt0_m = origin
    query_lon, query_lat, query_alt = local_to_geodetic(
        r, lat0_rad, lon0_rad, alt0_m
    )
    ne = trilinear_interpolate(
        lon, lat, altitude_m, density,
        jnp.array([query_lon, query_lat, query_alt]),
    )

    altitude_min = altitude_m[0]
    safe_taper = jnp.maximum(taper_m, 1.0)
    u = jnp.clip((query_alt - altitude_min) / safe_taper, 0.0, 1.0)
    smooth_weight = u * u * (3.0 - 2.0 * u)
    hard_weight = jnp.where(query_alt < altitude_min, 0.0, 1.0)
    weight = jnp.where(taper_m > 0.0, smooth_weight, hard_weight)
    return weight * ne
