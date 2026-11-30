import jax.numpy as jnp
from jax import config
config.update("jax_enable_x64", True)
from ..constants import eps0, me, e, R_E
from ..coordinates import local_to_geodetic

def chap(r,args):
    z = r[-1]
    Nm, hm, H = args
    eta = (z-hm)/H
    return Nm*jnp.exp(0.5*(1-eta-jnp.exp(-eta)))


def max_horizontal_density_slope(
    density_func, parameters, *, altitudes_m, horizontal_bounds_m,
    direction=None, dim=None, density_floor_m3=0., return_details=False,
):
    """Limit fractional horizontal slopes so the multiplier stays nonnegative.

    Matches N(r,z) = N_profile(z) * (1 + dot(slopes,r)) used by
    rt.parameterization(..., linearly_varying=True). Slopes are fractional
    changes per meter (m^-1), not absolute density gradients. Evaluate the base
    density_func(position, parameters), in m^-3, at horizontal zero and the
    supplied altitudes_m. The base profile must already satisfy the floor.

    horizontal_bounds_m is [(xmin,xmax)] or [(xmin,xmax),(ymin,ymax)], relative
    to the profile origin in meters; a single (xmin,xmax) pair is accepted.
    The entire box is checked, not just its diagonal. dim defaults to number
    of bounds + 1; use dim=3 for a 3D function with an x-only slope.

    With direction=None, return the largest slope-vector norm safe for EVERY
    orientation. Otherwise normalize direction and return the largest s >= 0
    for slopes=s*direction/||direction||. Reversing direction can change the
    bound. A direction that never lowers the multiplier has an infinite bound.

    For the default zero density floor the fractional budget is 1, independent
    of the minimum baseline density, including baseline zeros. The directed
    bound is 1 / max(0,-min_box dot(unit_direction,r)); the all-orientation
    bound is 1 / max_box ||r||. These ensure a nonnegative multiplier even for
    an entirely zero sampled profile. For a positive density_floor_m3 replace
    the budget by 1 - density_floor_m3/minimum_profile_density.

    Horizontal extrema are exact. Baseline validity and positive density-floor
    constraints are checked only at the supplied altitudes. At zero floor,
    multiplier positivity protects ALL heights where the base profile is
    nonnegative, including between samples; heights and locations outside the
    chosen domain are not validated. No clipping is applied by the model.

    Returns a float in m^-1. With return_details=True returns max_slope_per_m,
    minimum_density_m3, limiting_altitude_m, density_margin_m3,
    minimum_multiplier, fractional_margin, horizontal_leverage_m,
    worst_horizontal_position_m, and normalized direction (None for an
    all-orientation bound). Pass the original profile, not a linearized wrapper.
    """
    import numpy as np
    from jax import vmap

    if not callable(density_func):
        raise TypeError("density_func must be callable")
    altitudes = np.asarray(altitudes_m, dtype=float)
    if altitudes.ndim != 1 or altitudes.size == 0 or not np.isfinite(altitudes).all():
        raise ValueError("altitudes_m must be a nonempty finite 1D array")
    bounds = np.asarray(horizontal_bounds_m, dtype=float)
    if bounds.shape == (2,):
        bounds = bounds[None, :]
    if (bounds.shape not in ((1, 2), (2, 2)) or not np.isfinite(bounds).all()
            or np.any(bounds[:, 0] > bounds[:, 1])):
        raise ValueError("horizontal_bounds_m must contain one or two finite (min,max) pairs")
    horizontal_dim = len(bounds)
    dim = horizontal_dim + 1 if dim is None else dim
    if (not isinstance(dim, (int, np.integer)) or dim not in (2, 3)
            or horizontal_dim > dim - 1):
        raise ValueError("dim must be 2 or 3 with enough horizontal coordinates for the bounds")
    if not np.isfinite(density_floor_m3) or density_floor_m3 < 0:
        raise ValueError("density_floor_m3 must be finite and nonnegative")

    points = jnp.zeros((len(altitudes), dim)).at[:, -1].set(jnp.asarray(altitudes))
    densities = np.asarray(vmap(density_func, in_axes=(0, None))(points, parameters), dtype=float)
    if densities.shape != altitudes.shape:
        raise ValueError("density_func must return scalar density at each position")
    if not np.isfinite(densities).all() or np.any(densities < density_floor_m3):
        raise ValueError("The base profile must be finite and at least density_floor_m3 at every sampled altitude")
    minimum_index = int(np.argmin(densities))
    minimum = float(densities[minimum_index])
    margin = minimum - density_floor_m3
    minimum_multiplier = density_floor_m3 / minimum if density_floor_m3 > 0 else 0.
    fractional_margin = margin / minimum if density_floor_m3 > 0 else 1.

    if direction is None:
        corner = np.where(np.abs(bounds[:, 0]) >= np.abs(bounds[:, 1]), bounds[:, 0], bounds[:, 1])
        leverage = float(np.linalg.norm(corner))
        unit_direction = None
    else:
        unit_direction = np.atleast_1d(np.asarray(direction, dtype=float))
        if unit_direction.shape != (horizontal_dim,) or not np.isfinite(unit_direction).all():
            raise ValueError("direction must have one finite component per horizontal bound")
        # Scale before normalizing so large finite direction components do not overflow.
        scale = np.max(np.abs(unit_direction))
        if scale == 0:
            raise ValueError("direction must be nonzero")
        unit_direction = unit_direction / scale
        unit_direction = unit_direction / np.linalg.norm(unit_direction)
        corner = np.where(unit_direction >= 0, bounds[:, 0], bounds[:, 1])
        leverage = max(0., -float(np.dot(unit_direction, corner)))
    maximum = fractional_margin / leverage if leverage > 0 else float("inf")
    if not return_details:
        return maximum
    return dict(
        max_slope_per_m=maximum,
        minimum_multiplier=minimum_multiplier,
        fractional_margin=fractional_margin,
        minimum_density_m3=minimum,
        limiting_altitude_m=float(altitudes[minimum_index]),
        density_margin_m3=margin,
        horizontal_leverage_m=leverage,
        worst_horizontal_position_m=corner,
        direction=unit_direction,
    )


def chapman_linear(r, parameters):
    """Evaluate a logarithmically linear Chapman background for ray tracing.

    For r=[x,z], parameters are [log10_Nm0, log10_Nm_x, hm0_km,
    hm_x, ln_H0_km, ln_H_x]. For r=[x,y,z], each intercept is followed
    by its x/y slopes (nine parameters). Slopes are per 100 km; hm
    intercept/slopes use km. Coordinates are meters, with intercepts
    at x=y=0. Compatible with NFNC and WFWC and differentiable in all
    parameters. Tomography uses this convention centered on its grid.
    """
    width = r.shape[0]
    if width not in (2, 3) or parameters.shape[0] != 3 * width:
        raise ValueError("Linear Chapman requires 6 parameters in 2-D or 9 in 3-D")
    log_nm, hm, log_h = parameters.reshape(3, width) @ jnp.concatenate(
        (jnp.ones(1), r[:-1] / 1e5)
    )
    return chap(r, (10.0**log_nm, hm * 1e3, jnp.exp(log_h) * 1e3))


def tomography_chapman_density(r, args):
    """Evaluate 3/6/9 tomography Chapman parameters directly at a ray position.

    args is (origin, parameters, center_lon_rad, center_lat_rad). Parameters
    use log10(Nm), hm in km, and ln(H in km), with each intercept followed
    by east gradients per 100 km in the six-parameter model or east/north
    gradients in the nine-parameter model.
    No grid interpolation or altitude taper is applied.
    """
    origin, parameters, center_lon, center_lat = args
    lon, lat, altitude_m = local_to_geodetic(r, *origin)
    if parameters.shape[0] == 3:
        log10_nm, hm_km, log_h_km = parameters
    elif parameters.shape[0] == 6:
        x = (lon - center_lon) * R_E * jnp.cos(center_lat) / 1e5
        log10_nm, hm_km, log_h_km = parameters.reshape(3, 2) @ jnp.array([1., x])
    else:
        x = (lon - center_lon) * R_E * jnp.cos(center_lat) / 1e5
        y = (lat - center_lat) * R_E / 1e5
        coefficients = parameters.reshape(3, 3)
        log10_nm, hm_km, log_h_km = coefficients @ jnp.array([1., x, y])
    return chap(r.at[-1].set(altitude_m), (
        10.0**log10_nm, hm_km * 1e3, jnp.exp(log_h_km) * 1e3,
    ))

    
# def firic_1d(r, args):
#     c1,c2,c3,c4, hmD, hmE, hmF1, hmF2, gamma_m_D, gamma_m_E, gamma_m_F1, gamma_m_F2 = args
#     z = r[-1]
#     z_km = z/1e3
#     def chap(g,z): return jnp.exp(g*(1-z-jnp.exp(-z)))
#     fp2_MHz2 = (c1*chap(1,jnp.sqrt(2)*(z_km-hmD)/gamma_m_D)+
#             c2*chap(1/2,2*(z_km-hmE)/gamma_m_E)+
#             c3*chap(1/2,2*(z_km-hmF1)/gamma_m_F1)+
#             c4*chap(1,jnp.sqrt(2)*(z_km-hmF2)/gamma_m_F2)
#             )
#     fp2_MHz2 = jnp.maximum(fp2_MHz2, 0.0)
#     fp2_Hz2 = fp2_MHz2 * 1e12  # (MHz)^2 -> (Hz)^2

#     return eps0 * me * (2*jnp.pi)**2 * fp2_Hz2 / e**2

def firic(r, args):
    cE,cF1,cF2,hmE, hmF1, hmF2, gamma_m_E, gamma_m_F1, gamma_m_F2 = args
    z = r[-1]
    z_km = z/1e3
    def chap(g,z): return jnp.exp(g*(1-z-jnp.exp(-z)))
    fp2_MHz2 = (cE*chap(1/2,2*(z_km-hmE)/gamma_m_E)+
            cF1*chap(1/2,2*(z_km-hmF1)/gamma_m_F1)+
            cF2*chap(1,jnp.sqrt(2)*(z_km-hmF2)/gamma_m_F2)
            )
    fp2_MHz2 = jnp.maximum(fp2_MHz2, 0.0)
    fp2_Hz2 = fp2_MHz2 * 1e12  # (MHz)^2 -> (Hz)^2

    return eps0 * me * (2*jnp.pi)**2 * fp2_Hz2 / e**2


def est_firic_params(year,month,day,hour,lon,lat):
    import PyIRI.sh_library as sh
    import spaceweather as sw
    from PyIRI.main_library import F107_2_R12
    from apexpy import Apex
    import datetime
    import numpy as np

    def chap(g,z): return jnp.exp(g*(1-z-jnp.exp(-z)))

    apex_converter = Apex(date=datetime.datetime(year,month,day))
    mlat, mlon = apex_converter.convert(lat,lon,'geo','apex',height=0)

    hmF2_model = 'SHU2015'   
    foF2_coeff = 'URSI'     
    coord = 'GEO'           

    sw_date = f"{year}-{month}-{day}"
    sw_df = sw.sw_daily(update=True)
    f107 = sw_df.loc[sw_date,"f107_obs"]
    R12 = F107_2_R12(f107)

    alt = 300 #arbitrary, since don't need EDP
    F2, F1, E, _, _, _ = sh.IRI_density_1day(
    year, month, day, hour, lon, lat, alt, f107,
    coeff_dir=None,
    foF2_coeff=foF2_coeff,
    hmF2_model=hmF2_model,
    coord=coord,
    old_output=True)
    f0F2 = F2['fo'][0][0]
    M3000 = F2['M3000'][0][0]
    f0F1 = F1['fo'][0][0]
    f0E = E['fo'][0][0]
    D = (0.00232*R12+0.22)*((1-R12/150*np.exp(-mlat**2/1600))/(
    f0F2/f0E-1.2+0.0016*R12+0.096/150*(R12-25)
    ))
    hmE = 110
    hmF2 = 1490/(M3000+D)-176
    hmF1 = 0.65*hmE+0.35*hmF2

    gamma_m_E = 18
    gamma_m_F1 = hmF1/4
    gamma_m_F2 = (hmF2-hmE)/2

    x_vals = np.asarray([hmE,hmF1,hmF2],dtype=float)
    y_vals = np.asarray([f0E,f0F1,f0F2],dtype=float)**2
    params = [(1/2,2/gamma_m_E,-2*hmE/gamma_m_E),
              (1/2,2/gamma_m_F1,-2*hmF1/gamma_m_F1),
              (1,np.sqrt(2)/gamma_m_F2,-np.sqrt(2)*hmF2/gamma_m_F2)
              ]
    A = np.array([
        [chap(alpha, beta*x + offset) for alpha, beta, offset in params]
        for x in x_vals
    ])
    c = np.linalg.solve(A,y_vals)
    cE,cF1,cF2 = c
    return (cE,cF1,cF2,hmE, hmF1, hmF2,gamma_m_E, gamma_m_F1, gamma_m_F2)


def iri_cutoff(year,month,day,hour,lon,lat):
    import PyIRI.sh_library as sh
    import spaceweather as sw
    from apexpy import Apex
    import datetime
    from RayDen.constants import e,eps0,me

    apex_converter = Apex(date=datetime.datetime(year,month,day))
    mlat, mlon = apex_converter.convert(lat,lon,'geo','apex',height=0)

    hmF2_model = 'SHU2015'   
    foF2_coeff = 'URSI'     
    coord = 'GEO'           

    sw_date = f"{year}-{month}-{day}"
    sw_df = sw.sw_daily(update=True)
    f107 = sw_df.loc[sw_date,"f107_obs"]

    alt = 300 #arbitrary, since don't need EDP
    F2, F1, E, _, _, _ = sh.IRI_density_1day(
    year, month, day, hour, lon, lat, alt, f107,
    coeff_dir=None,
    foF2_coeff=foF2_coeff,
    hmF2_model=hmF2_model,
    coord=coord,
    old_output=True)
    f0F2 = F2['fo'][0][0]
    f0F2_hz = f0F2*1e6
    return f0F2_hz

    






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
