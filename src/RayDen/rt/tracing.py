from . import dispersion as AH
import jax.numpy as jnp
from jax import config, vmap
from equinox import filter_jit
from diffrax import RESULTS
from ._integrators import _AHWFWC_tracer_jit, _AHNFNC_tracer_jit

# prevent float underflow at low altitude
config.update("jax_enable_x64", True)

def tracer(funcs, func_args,f,H_func=AH.AHH, h0=10.0,theta_deg=30.0,phi_deg=None,T=5.0e-3,
                 N_steps = 1000, use_event=True,dim=3, background="WFWC", *,
                 initial_position=None, initial_wavevector=None, track_polarization=True,
                 mode_switching=True, adaptive=None, save_trajectory=True, fixed_step_s=None):
    """A generalized ionospheric ray tracer implemented with JAX and diffrax.

    Parameters:
    funcs (tuple): three JAX functions with call signature func(r, args) which describe the model
    electron density, magnetic field, and collision frequency respectively.
    Function return values must be in SI units (m^{-3}, T, Hz).
    r must be a vector of dimension 1, 2, or 3 that denotes position in Cartesian coordinates
    (in meters). Altitude must be the last component.
    func_args (tuple): (dens_args, B_args, coll_args, mode). The first three
    entries are passed into the N, B, and nu functions respectively.
    f (float): wave transmit frequency in Hz
    H_func (callable): custom Hamiltonian for ray tracing. The default uses
    BQH above X=0.1 for magnetized rays, with AHH above X=0.9 near parallel.
    h0 (float): ray launch altitude in meters. Must be non-zero if use_event=True
    theta_deg (float): ray launch elevation angle in degrees.
    phi_deg (float): ray launch azimuthal angle in degrees.
    T (float): max evaluation time.
    t_eval (int): number of time steps to save to output.
    use_event (bool): If True, stop evaluation when the ray hits z = 0.
    mode_switching (bool): allow WFWC O/X switches at strict X=1 crossings if Z>Zt.
    Z<Zt keeps the mode; equality keeps the mode and records the crossing time.
    Warnings are summarized after the trace.
    Set False to propagate the initial mode throughout the trace.
    Ground reflection not currently supported.
    initial_position, initial_wavevector: optional paired vectors of shape (dim,).
    Override the launch state in meters and rad/m without changing the background
    coordinate frame. When supplied, h0/theta_deg/phi_deg are ignored.
    dim (int): dimension of solution space. Must be 1, 2, or 3.
    track_polarization (bool): evaluate polarization at saved WFWC samples
    (default True). NFNC has no magnetic field and does not track polarization.
    adaptive: pass CashKarpOptions() for Fontell adaptive stepping. None uses
    fixed-step Tsit5. N_steps still controls the number of saved samples.
    save_trajectory: save the full time grid, or only the endpoint.
    fixed_step_s: optional fixed integration step independent of the end time.

    Returns:
    diffrax.Solution: see https://docs.kidger.site/diffrax/api/solution/#diffrax.Solution
    ys contains (positions, wavevectors, polarization) when tracking WFWC
    polarization, otherwise (positions, wavevectors). Unused event samples
    have NaN polarization.
    WFWC solution.stats includes mode_is_x (per saved sample), final_mode_is_x,
    mode_switch_times, mode_warning_times, and mode_warning_count. Time histories
    are padded with infinity; warnings denote Z==Zt at a crossing step endpoint.
    """
    _validate_options(background, dim, N_steps)
    if (initial_position is None) != (initial_wavevector is None):
        raise ValueError("initial_position and initial_wavevector must be supplied together")
    if initial_position is not None:
        initial_position = jnp.asarray(initial_position, dtype=float)
        initial_wavevector = jnp.asarray(initial_wavevector, dtype=float)
        if initial_position.shape != (dim,) or initial_wavevector.shape != (dim,):
            raise ValueError(f"initial_position and initial_wavevector must have shape ({dim},)")
    if phi_deg is None and dim==3 and initial_position is None:
        raise ValueError("Must provide phi_deg (azimuthal launch angle) when dim=3")
    if phi_deg is None:
        phi_deg = 0.0
    if background=="WFWC":
        if len(funcs)!=3:
            raise ValueError("Must provide density, field, and collision model for WFWC tracing")
        return _AHWFWC_tracer_jit(
             func_args, f, h0, theta_deg,phi_deg,T,N_steps,
            funcs=funcs,H_func=H_func,use_event=use_event,dim=dim,
            track_polarization=track_polarization,
            mode_switching=mode_switching,
            adaptive=adaptive,
            initial_position=initial_position, initial_wavevector=initial_wavevector,
            save_trajectory=save_trajectory, fixed_step_s=fixed_step_s,
        )
    elif background=="NFNC":
        dens_func = funcs[0]
        dens_args = func_args[0]
        return _AHNFNC_tracer_jit(dens_args,f,h0,theta_deg,phi_deg,T,N_steps,dens_func=dens_func,use_event=use_event,dim=dim,
                                  initial_position=initial_position, initial_wavevector=initial_wavevector,
                                  adaptive=adaptive, save_trajectory=save_trajectory,
                                  fixed_step_s=fixed_step_s)

def make_tracer(background,model, dim, N_steps,use_event, *, track_polarization=True,
                adaptive=None, save_trajectory=True, fixed_step_s=None):
    """Compatibility factory: return trace(model, f, h0, theta, phi, T).

    New code can bind backgrounds with make_nfnc_tracer / make_wfwc_tracer.
    Pass adaptive=CashKarpOptions() to use Fontell adaptive stepping.
    Compilation occurs on the first trace.
    """
    _validate_options(background, dim, N_steps)
    required = ("dens_func", "mag_func", "coll_func") if background == "WFWC" else ("dens_func",)
    if any(not callable(model.get(key)) for key in required):
        raise ValueError(f"{background} requires callable backgrounds: {required}")

    def trace(model, f, h0, theta, phi, T, *,
              initial_position=None, initial_wavevector=None):
        return tracer(
            (model.get("dens_func"), model.get("mag_func"), model.get("coll_func")),
            (model.get("dens_args"), model.get("mag_args"), model.get("coll_args"),
             model.get("mode", "O")),
            f, H_func=model.get("H") or AH.AHH, h0=h0, theta_deg=theta,
            phi_deg=phi, T=T, N_steps=N_steps, use_event=use_event,
            dim=dim, background=background,
            track_polarization=track_polarization,
            mode_switching=model.get("mode_switching", True),
            adaptive=adaptive,
            initial_position=initial_position, initial_wavevector=initial_wavevector,
            save_trajectory=save_trajectory, fixed_step_s=fixed_step_s,
        )
    return trace


def _validate_options(background, dim, N_steps):
    if background not in ("NFNC", "WFWC"):
        raise ValueError("background must be NFNC or WFWC")
    if dim not in (1, 2, 3):
        raise ValueError("dim must be 1, 2, or 3")
    if background == "WFWC" and dim != 3:
        raise ValueError("WFWC requires dim=3; use NFNC for 1D or 2D tracing")
    if not isinstance(N_steps, int) or N_steps < 2:
        raise ValueError("N_steps must be an integer >= 2")


def _validate_background(field, dim, *, vector=False):
    from .backgrounds import Background
    from jax import eval_shape
    if not isinstance(field, Background):
        raise TypeError("Use parameterization(func, args) or grid(axes, values) for each background")
    if field.coordinates is not None:
        normalized = tuple(i % dim for i in field.coordinates)
        if any(i < -dim or i >= dim for i in field.coordinates) or len(set(normalized)) != len(normalized):
            raise ValueError("grid coordinates must identify distinct ray coordinates")
        if field.vector != vector:
            raise ValueError("magnetic grids require three-component vectors; density/collision grids require scalars")
    shape = eval_shape(field.func, jnp.zeros(dim), field.args).shape
    expected = (3,) if vector else ()
    if shape != expected:
        raise ValueError(f"background must return shape {expected}, got {shape}")



def _attach_landing_tracer(bound, model, dim, N_steps, background, *, adaptive=None):
    """Expose terminal receiver crossings without changing trajectory calls."""
    def landing(f, h0, theta, phi, T, receiver_altitude, *, discovery=False):
        steps = None
        if adaptive is None:
            steps = jnp.where(discovery, min(N_steps, max(64, N_steps // 4)), N_steps)
        if background == "NFNC":
            return _AHNFNC_tracer_jit(
                model["dens_args"], f, h0, theta, phi, T, N_steps,
                dens_func=model["dens_func"], use_event=True, dim=dim,
                receiver_altitude=receiver_altitude, integration_steps=steps, save_trajectory=False,
                adaptive=adaptive,
            )
        return _AHWFWC_tracer_jit(
            (model["dens_args"], model["mag_args"], model["coll_args"], model["mode"]),
            f, h0, theta, phi, T, N_steps,
            funcs=(model["dens_func"], model["mag_func"], model["coll_func"]),
            H_func=model["H"] or AH.AHH, use_event=True, dim=dim,
            receiver_altitude=receiver_altitude, integration_steps=steps, save_trajectory=False,
            track_polarization=False,
            mode_switching=model.get("mode_switching", True),
            adaptive=adaptive,
        )
    bound.landing = landing
    return bound


def make_nfnc_tracer(density, *, dim=2, N_steps=1000, use_event=True,
                     track_polarization=True, adaptive=None):
    """Generate trace(f, h0=10, theta=30, phi=0, T=5e-3) for NFNC.

    Density accepts parameterization(...) or grid(...), in SI units.
    Coordinates are [z], [x,z], or [x,y,z]. Choose a line/plane along density
    gradients when reducing dimension. Compilation occurs on first use.
    find_launch_solutions automatically uses a terminal receiver-crossing
    solver attached to this callable. Fixed stepping uses fewer steps for initial discovery.
    Optional initial_position/initial_wavevector keywords override the full
    launch state in this same coordinate frame (meters and rad/m).
    track_polarization is accepted for API consistency; NFNC has no magnetic
    field and returns only positions and wavevectors.
    Pass adaptive=CashKarpOptions() to use Fontell adaptive stepping.
    """
    _validate_options("NFNC", dim, N_steps)
    _validate_background(density, dim)
    model = make_model(density.func, density.args)
    trace = make_tracer("NFNC", model, dim, N_steps, use_event,
                        track_polarization=track_polarization, adaptive=adaptive)

    def bound(f, h0=10., theta=30., phi=0., T=5e-3, *,
              initial_position=None, initial_wavevector=None):
        return trace(model, f, h0, theta, phi, T,
                     initial_position=initial_position, initial_wavevector=initial_wavevector)
    return _attach_landing_tracer(bound, model, dim, N_steps, "NFNC", adaptive=adaptive)


def make_wfwc_tracer(density, magnetic, collision, *, dim=3, N_steps=1000,
                     use_event=True, hamiltonian=AH.AHH, mode="O",
                     track_polarization=True, mode_switching=True, adaptive=None):
    """Generate a 3D WFWC tracer with independently selected backgrounds.

    Each field accepts parameterization(...) or grid(...). Density is in m^-3,
    B is a Cartesian three-vector in T, and collision frequency is in Hz.
    mode is passed as the fourth Hamiltonian argument tuple entry (default "O").
    Set mode_switching=False to keep that initial mode throughout the trace.
    Pass adaptive=CashKarpOptions() to use Fontell adaptive stepping.
    The default selects BQH above X=0.1 for magnetized rays and keeps AHH
    above X=0.9 near parallel. A custom Hamiltonian overrides this selection.
    track_polarization defaults to True and adds polarization at each saved
    sample as solution.ys[2]. Set False to return only positions and wavevectors.
    find_launch_solutions automatically uses a terminal receiver-crossing
    solver without polarization. Fixed stepping uses fewer steps for initial discovery.
    The returned callable has the same launch arguments and optional full-state
    overrides as make_nfnc_tracer.
    """
    _validate_options("WFWC", dim, N_steps)
    for field, vector in ((density, False), (magnetic, True), (collision, False)):
        _validate_background(field, dim, vector=vector)
    model = make_model(density.func, density.args, magnetic.func, magnetic.args,
                       collision.func, collision.args, hamiltonian, mode=mode,
                       mode_switching=mode_switching)
    trace = make_tracer("WFWC", model, dim, N_steps, use_event,
                        track_polarization=track_polarization, adaptive=adaptive)

    def bound(f, h0=10., theta=30., phi=0., T=5e-3, *,
              initial_position=None, initial_wavevector=None):
        return trace(model, f, h0, theta, phi, T,
                     initial_position=initial_position, initial_wavevector=initial_wavevector)
    return _attach_landing_tracer(bound, model, dim, N_steps, "WFWC", adaptive=adaptive)


def make_model(dens_func, dens_args, mag_func=None, mag_args=None, coll_func=None,
                coll_args=None, hamiltonian=None, *, mode="O", mode_switching=True,
                linearly_varying=False,
                num_dims_to_vary=1, horizontal_slopes=None):
    """Build a model, optionally applying linear horizontal fractional scaling.

    The linear options have the same semantics as rt.parameterization: slopes
    are fractional changes per meter, and num_dims_to_vary counts horizontal directions.
    Set mode_switching=False to keep the initial WFWC mode throughout the trace.
    """
    if linearly_varying or horizontal_slopes is not None or num_dims_to_vary != 1:
        from .backgrounds import parameterization
        density = parameterization(
            dens_func, dens_args, linearly_varying=linearly_varying,
            num_dims_to_vary=num_dims_to_vary, horizontal_slopes=horizontal_slopes,
        )
        dens_func, dens_args = density.func, density.args
    return {
        "dens_func": dens_func,
        "mag_func": mag_func,
        "coll_func": coll_func,
        "dens_args": dens_args,
        "mag_args": mag_args,
        "coll_args": coll_args,
        "mode": mode,
        "mode_switching": mode_switching,
        "H": hamiltonian
    }

def make_inits(f,h0,theta,phi,T):
    return {
        "f": f,
        "h0": h0,
        "theta": theta,
        "phi": phi,
        "T": T
    }


def make_wfwc_reflection_batch(model, dim=3, N_steps=1000, *, adaptive=None):
    """Return a jitted, frequency-vectorized WFWC ground-return classifier.

    Unlike ``make_tracer``, this path saves only the terminal solver state.
    It is intended for calculations that need the event result but not the
    full ray trajectory.
    The returned callable accepts (dens_args, B_args, coll_args, mode) and frequencies.
    Pass adaptive=CashKarpOptions() to use Fontell adaptive stepping.
    """
    _validate_options("WFWC", dim, N_steps)
    funcs = (
        model.get("dens_func"),
        model.get("mag_func"),
        model.get("coll_func"),
    )
    H_func = model.get("H") or AH.AHH

    def trace_one(func_args, frequency):
        sol = _AHWFWC_tracer_jit(
            func_args=func_args,
            f=frequency,
            h0=10.0,
            theta_deg=40.0,
            phi_deg=0.0,
            T=5e-3,
            N_steps=N_steps,
            funcs=funcs,
            H_func=H_func,
            use_event=True,
            dim=dim,
            save_trajectory=False,
            track_polarization=False,
            mode_switching=model.get("mode_switching", True),
            adaptive=adaptive,
        )
        return sol.result == RESULTS.event_occurred

    return filter_jit(vmap(trace_one, in_axes=(None, 0)))

