from functools import partial
from jax import grad, jit, vmap
from jax import lax, debug
from equinox import filter_jit, tree_at
from diffrax import ConstantStepSize, diffeqsolve, ODETerm, SaveAt, Tsit5, Event, ForwardMode, DirectAdjoint
import optimistix as optx
import jax.numpy as jnp
from ..constants import c, eps0, me, e
from .dispersion import AHH, BQH, X, Z, Zt, polarization
from ._cash_karp import CashKarp, FontellController


def _uses_booker_quartic(x):
    return (x > 0.1) & (x <= 0.9)


def _wfwc_hamiltonian(r, k, w, funcs, args, hamiltonian=AHH):
    """Select the default Hamiltonian locally; preserve explicit overrides."""
    if hamiltonian is not AHH:
        return hamiltonian(r, k, w, funcs, args)
    return lax.cond(
        _uses_booker_quartic(X(r, w, funcs[0], args[0])),
        lambda: BQH(r, k, w, funcs, args),
        lambda: AHH(r, k, w, funcs, args),
    )


def _print_mode_warning(warning, t, z, zt):
    if warning:
        print(f"Warning: Z == Zt at X=1 crossing (t={t}, Z={z}, Zt={zt}); keeping current mode.")


class _MagnetoionicMode:
    """Track the branch in Diffrax solver state, which rolls back on rejection."""

    def init(self, terms, t0, t1, y0, args):
        mode = jnp.asarray(args[2][3] == "X")
        base = super().init(terms, t0, t1, y0, (*args, mode))
        times = jnp.full(self.history_size, jnp.inf).at[0].set(t0)
        modes = jnp.full(self.history_size, mode)
        empty = jnp.full(self.history_size, jnp.inf)
        return base, mode, jnp.array(False), jnp.array(0), times, modes, empty, empty

    def step(self, terms, t0, t1, y0, args, solver_state, made_jump):
        base, mode, changed, index, times, modes, warnings, switches = solver_state
        y1, error, dense, base, result = super().step(
            terms, t0, t1, y0, (*args, mode), base, made_jump | changed,
        )
        w, funcs, parameters = args
        old_x = X(y0[0], w, funcs[0], parameters[0])
        new_x = X(y1[0], w, funcs[0], parameters[0])
        mode_changed = warning = jnp.asarray(False)
        if self.mode_switching:
            crossing = (old_x - 1) * (new_x - 1) < 0
            z = Z(y1[0], w, funcs[2], parameters[2])
            zt = Zt(y1[0], y1[1], w, funcs, parameters)
            mode_changed = crossing & (z > zt)
            warning = crossing & (z == zt)

            if self.warn_on_trial:
                def emit_warning(_):
                    debug.callback(_print_mode_warning, warning, t1, z, zt)

                lax.cond(warning, emit_warning, lambda _: None, operand=None)
        changed = mode_changed | (_uses_booker_quartic(old_x) != _uses_booker_quartic(new_x))
        mode = mode ^ mode_changed
        index = index + 1
        times = times.at[index].set(t1)
        modes = modes.at[index].set(mode)
        warnings = warnings.at[index].set(jnp.where(warning, t1, jnp.inf))
        switches = switches.at[index].set(jnp.where(mode_changed, t1, jnp.inf))
        state = base, mode, changed, index, times, modes, warnings, switches
        return y1, error, dense, state, result

    def func(self, terms, t0, y0, args):
        return super().func(terms, t0, y0, (*args, jnp.asarray(args[2][3] == "X")))


class _ModeSwitchingTsit5(_MagnetoionicMode, Tsit5):
    history_size: int = 1002
    mode_switching: bool = True
    warn_on_trial = True


class _ModeSwitchingCashKarp(_MagnetoionicMode, CashKarp):
    history_size: int = 1002
    mode_switching: bool = True
    warn_on_trial = False


def _print_accepted_warnings(count):
    if count:
        print(f"Warning: Z == Zt at {count} accepted X=1 crossing(s); keeping current mode.")


@filter_jit

def _AHWFWC_tracer_jit(

        func_args,

        f,

        h0,

        theta_deg,

        phi_deg,

        T,

        N_steps,

        *,

        funcs,

        H_func,

        use_event,

        dim,

        save_trajectory=True,

        receiver_altitude=None,

        integration_steps=None,

        track_polarization=True,
        mode_switching=True,
        adaptive=None,

        initial_position=None,

        initial_wavevector=None,

    ):

    w = 2*jnp.pi*f

    k0_mag = w/c

    theta = jnp.deg2rad(theta_deg)

    phi = jnp.deg2rad(phi_deg)

    def mode_hamiltonian(r, k, w, funcs, parameters, mode):
        return lax.cond(
            mode,
            lambda: _wfwc_hamiltonian(r, k, w, funcs, (*parameters[:3], "X"), H_func),
            lambda: _wfwc_hamiltonian(r, k, w, funcs, (*parameters[:3], "O"), H_func),
        )

    dHdr = grad(mode_hamiltonian,0)

    dHdk = grad(mode_hamiltonian,1)

    dHdw = grad(mode_hamiltonian,2)

    def vector_field(t,y,args):

        r,k = y

        w, funcs, func_args = args[:3]
        mode = args[3] if len(args) == 4 else jnp.asarray(func_args[3] == "X")

        drdt = -dHdk(r,k,w,funcs,func_args,mode)/dHdw(r,k,w,funcs,func_args,mode)

        dkdt = dHdr(r,k,w,funcs,func_args,mode)/dHdw(r,k,w,funcs,func_args,mode)

        return drdt,dkdt

    def hit_ground(t,y,args,**kwargs):

        r,k = y

        z=r[-1]

        return z if receiver_altitude is None else z - receiver_altitude

    event = Event(hit_ground) if receiver_altitude is None else Event(
        hit_ground, root_finder=optx.Newton(rtol=1e-8, atol=1e-8), direction=False,
    )

    term = ODETerm(vector_field)

    if adaptive is None:
        solver = _ModeSwitchingTsit5(history_size=N_steps + 2, mode_switching=mode_switching)
        controller = ConstantStepSize()
        max_steps = 100_000
    else:
        max_steps = adaptive.max_steps
        solver = _ModeSwitchingCashKarp(history_size=max_steps + 1, mode_switching=mode_switching)
        controller = FontellController(adaptive)

    t0=0.0

    t1=T

    if dim==3:

        r0 = jnp.array([0.0,0.0,h0])

        k0 = jnp.array([

            k0_mag * jnp.cos(theta) * jnp.cos(phi),

            k0_mag * jnp.cos(theta) * jnp.sin(phi),

            k0_mag * jnp.sin(theta)

        ])

    elif dim==2:

         r0 = jnp.array([0.0,h0])

         k0 = jnp.array([k0_mag*jnp.cos(theta),k0_mag*jnp.sin(theta)])

    elif dim==1:

         r0 = jnp.array([h0])

         k0 = jnp.array([k0_mag])

    else:

         raise ValueError("dim must be 1,2, or 3")

    if initial_position is not None:
        r0 = initial_position
        k0 = initial_wavevector

    y0=(r0,k0)

    saveat = (

        SaveAt(ts=jnp.linspace(t0, t1, N_steps), solver_state=True)

        if save_trajectory

        else SaveAt(t1=True, solver_state=True)

    )

    dt0 = (T / (N_steps if integration_steps is None else integration_steps)
           if adaptive is None else None)

    if use_event:

        sol = diffeqsolve(term,solver,t0=t0,t1=t1,dt0=dt0,y0=y0,

                      max_steps=max_steps, saveat=saveat, stepsize_controller=controller,

                      args=(w,funcs,func_args),event=event,adjoint=ForwardMode(),
                      throw=receiver_altitude is None)

    else:

        sol = diffeqsolve(term,solver,t0=t0,t1=t1,dt0=dt0,y0=y0,

                      max_steps=max_steps, saveat=saveat, stepsize_controller=controller,

                      args=(w,funcs,func_args),adjoint=ForwardMode())

    _, final_mode, _, _, times, modes, warnings, switches = sol.solver_state
    if adaptive is not None and not save_trajectory and use_event:
        # A receiver root can terminate the ray before the last step endpoint.
        endpoint = sol.ts[-1]
        final_mode = modes[jnp.searchsorted(times, endpoint, side="right") - 1]
        warnings = jnp.where(warnings <= endpoint, warnings, jnp.inf)
        switches = jnp.where(switches <= endpoint, switches, jnp.inf)
    indices = jnp.clip(jnp.searchsorted(times, sol.ts, side="right") - 1, 0, len(times) - 1)
    sample_modes = modes[indices]
    warning_count = jnp.sum(jnp.isfinite(warnings))
    if adaptive is not None and mode_switching:
        def emit_warnings(_):
            debug.callback(_print_accepted_warnings, warning_count)

        lax.cond(warning_count > 0, emit_warnings, lambda _: None, operand=None)
    sol.stats.update(
        mode_is_x=sample_modes,
        final_mode_is_x=final_mode,
        mode_switch_times=switches,
        mode_warning_times=warnings,
        mode_warning_count=warning_count,
    )
    if track_polarization:
        def sample_polarization(r, k, mode):
            return lax.cond(
                mode,
                lambda: polarization(r, k, w, funcs, (*func_args[:3], "X")),
                lambda: polarization(r, k, w, funcs, (*func_args[:3], "O")),
            )
        values = vmap(sample_polarization)(*sol.ys, sample_modes)
        values = jnp.where(jnp.isfinite(sol.ts), values, jnp.nan + 1j*jnp.nan)
        sol = tree_at(lambda solution: solution.ys, sol, (*sol.ys, values))
    return sol

@partial(jit, static_argnames=("dens_func", "N_steps", "use_event", "dim", "save_trajectory", "adaptive"))
def _AHNFNC_tracer_jit(
    dens_args,
    f,
    h0,
    theta_deg,
    phi_deg,
    T,
    N_steps,
    *,
    dens_func,
    use_event,
    dim,
    initial_position=None,
    initial_wavevector=None,
    receiver_altitude=None,
    integration_steps=None,
    save_trajectory=True,
    adaptive=None,
):
    w = 2 * jnp.pi * f
    k0_mag = w / c
    theta = jnp.deg2rad(theta_deg)
    phi = jnp.deg2rad(phi_deg)

    dNdr = grad(dens_func, 0)

    def vector_field(t, y, args):
        r, k = y
        dens_args = args

        drdt = c**2 / w * k
        grad_N = dNdr(r, dens_args)
        dkdt = -e**2 / (2 * eps0 * me * w) * grad_N

        return drdt, dkdt

    def hit_ground(t, y, args, **kwargs):
        r, k = y
        return r[-1] if receiver_altitude is None else r[-1] - receiver_altitude

    term = ODETerm(vector_field)
    t0 = 0.0
    t1 = T
    if adaptive is None:
        solver = Tsit5()
        controller = ConstantStepSize()
        max_steps = 100_000
        dt0 = T / (N_steps if integration_steps is None else integration_steps)
    else:
        solver = CashKarp()
        controller = FontellController(adaptive)
        max_steps = adaptive.max_steps
        dt0 = None

    if dim==3:
        r0 = jnp.array([0.0,0.0,h0])
        k0 = jnp.array([
            k0_mag * jnp.cos(theta) * jnp.cos(phi),
            k0_mag * jnp.cos(theta) * jnp.sin(phi),
            k0_mag * jnp.sin(theta)
        ])
    elif dim==2:
         r0 = jnp.array([0.0,h0])
         k0 = jnp.array([k0_mag*jnp.cos(theta),k0_mag*jnp.sin(theta)])
    elif dim==1:
         r0 = jnp.array([h0])
         k0 = jnp.array([k0_mag])
    else:
         raise ValueError("dim must be 1,2, or 3")

    if initial_position is not None:
        r0 = initial_position
        k0 = initial_wavevector

    y0 = (r0, k0)
    ts = jnp.linspace(t0, t1, N_steps)

    return diffeqsolve(
        term, solver, t0=t0, t1=t1, dt0=dt0, y0=y0,
        max_steps=max_steps, stepsize_controller=controller,
        saveat=SaveAt(ts=ts) if save_trajectory else SaveAt(t1=True), args=dens_args,
        event=(Event(hit_ground) if receiver_altitude is None else Event(
            hit_ground, root_finder=optx.Newton(rtol=1e-8, atol=1e-8), direction=False,
        )) if use_event else None,
        adjoint=ForwardMode(), throw=receiver_altitude is None,
    )
