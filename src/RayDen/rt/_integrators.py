from functools import partial
from jax import grad, jit, vmap
from jax import lax, debug, tree_util
from equinox import filter_jit, tree_at
from equinox.internal import unvmap_any
from diffrax import (
    AbstractLocalInterpolation, ConstantStepSize, diffeqsolve, ODETerm, SaveAt,
    Tsit5, Event, ForwardMode, DirectAdjoint, RESULTS,
    ThirdOrderHermitePolynomialInterpolation,
)
import optimistix as optx
import jax.numpy as jnp
from ..constants import c, eps0, me, e
from .dispersion import AHH, BQH, X, Y, Z, Zt, polarization
from ._cash_karp import CashKarp, FontellController


def _uses_booker_quartic(r, k, w, funcs, args):
    x = X(r, w, funcs[0], args[0])
    magnetic = Y(r, w, funcs[1], args[1])
    magnetic_squared = jnp.dot(magnetic, magnetic)
    transverse = (c / w) * jnp.cross(k, magnetic)
    # The transverse refractive index also stays small at a parallel turning
    # point, where a test based on the direction of k alone is ill-conditioned.
    oblique = jnp.dot(transverse, transverse) > 1e-6 * magnetic_squared
    magnetized = magnetic_squared >= 1e-6
    return magnetized & (x > 0.1) & ((x <= 0.9) | oblique)


def _wfwc_hamiltonian(r, k, w, funcs, args, hamiltonian=AHH):
    """Select the default Hamiltonian locally; preserve explicit overrides."""
    if hamiltonian is not AHH:
        return hamiltonian(r, k, w, funcs, args)
    return lax.cond(
        _uses_booker_quartic(r, k, w, funcs, args),
        lambda: BQH(r, k, w, funcs, args),
        lambda: AHH(r, k, w, funcs, args),
    )


class _MagnetoionicMode:
    """Track the branch in Diffrax solver state, which rolls back on rejection."""

    def init(self, terms, t0, t1, y0, args):
        mode = jnp.asarray(args[2][3] == "X")
        base = super().init(terms, t0, t1, y0, (*args, mode))
        if self.history_size == 0:
            return base, mode, jnp.array(False), None, None, None, jnp.array(0), None
        times = jnp.full(self.history_size, jnp.inf).at[0].set(t0)
        modes = jnp.full(self.history_size, mode)
        empty = jnp.full(self.history_size, jnp.inf)
        return base, mode, jnp.array(False), jnp.array(0), times, modes, empty, empty

    def step(self, terms, t0, t1, y0, args, solver_state, made_jump):
        base, mode, changed, index, times, modes, warnings, switches = solver_state
        step, mode_changed, warning, crossing_time = self._advance(
            terms, t0, t1, y0, args, base, made_jump | changed, mode,
        )
        y1, error, dense, base, result = step
        w, funcs, parameters = args
        changed = mode_changed
        if self.switch_hamiltonians:
            old_bqh = _uses_booker_quartic(*y0, w, funcs, parameters)
            new_bqh = _uses_booker_quartic(*y1, w, funcs, parameters)
            changed = changed | (old_bqh != new_bqh)
        mode = mode ^ mode_changed
        if self.history_size == 0:
            state = base, mode, changed, None, None, None, warnings + warning, None
            return y1, error, dense, state, result
        index = index + 1
        times = times.at[index].set(jnp.where(mode_changed, crossing_time, t1))
        modes = modes.at[index].set(mode)
        warnings = warnings.at[index].set(jnp.where(warning, crossing_time, jnp.inf))
        switches = switches.at[index].set(jnp.where(mode_changed, crossing_time, jnp.inf))
        state = base, mode, changed, index, times, modes, warnings, switches
        return y1, error, dense, state, result

    def _advance(self, terms, t0, t1, y0, args, base, made_jump, mode):
        y1, error, dense, base, result = super().step(
            terms, t0, t1, y0, (*args, mode), base, made_jump,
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

        return (y1, error, dense, base, result), mode_changed, warning, t1

    def func(self, terms, t0, y0, args):
        return super().func(terms, t0, y0, (*args, jnp.asarray(args[2][3] == "X")))


class _ModeSwitchingTsit5(_MagnetoionicMode, Tsit5):
    history_size: int = 1002
    mode_switching: bool = True
    switch_hamiltonians: bool = True


class _SplitCashKarpInterpolation(AbstractLocalInterpolation):
    """Use the original dense output up to the crossing and the restart after it."""

    t0: jnp.ndarray
    t1: jnp.ndarray
    split_time: jnp.ndarray
    before: ThirdOrderHermitePolynomialInterpolation
    after: ThirdOrderHermitePolynomialInterpolation

    def __init__(self, *, t0, t1, split_time, before, after):
        self.t0 = t0
        self.t1 = t1
        self.split_time = split_time
        self.before = ThirdOrderHermitePolynomialInterpolation.from_k(t0=t0, t1=t1, **before)
        # Unsplit steps have split_time == t1 and never use the second interpolant.
        restart = jnp.where(split_time < t1, split_time, t0)
        self.after = ThirdOrderHermitePolynomialInterpolation.from_k(t0=restart, t1=t1, **after)

    def evaluate(self, t0, t1=None, left=True):
        if t1 is not None:
            return tree_util.tree_map(
                lambda end, start: end - start,
                self.evaluate(t1, left=left), self.evaluate(t0, left=left),
            )
        before = self.before.evaluate(jnp.minimum(t0, self.split_time))
        after = self.after.evaluate(jnp.maximum(t0, self.after.t0))
        use_after = (self.split_time < self.t1) & (
            (t0 > self.split_time) | ((t0 == self.split_time) & (not left))
        )
        return tree_util.tree_map(lambda a, b: jnp.where(use_after, b, a), before, after)


def _bracketed_crossing_time(t0, t1, old_x, new_x, x_at):
    """Bisect a dense-output bracket, then interpolate within the final bracket."""
    def bisect(_, bracket):
        lo, hi, x_lo, x_hi = bracket
        midpoint = lo + (hi - lo) / 2
        x_mid = x_at(midpoint)
        on_start_side = (x_mid > 1) == (old_x > 1)
        return (
            jnp.where(on_start_side, midpoint, lo), jnp.where(on_start_side, hi, midpoint),
            jnp.where(on_start_side, x_mid, x_lo), jnp.where(on_start_side, x_hi, x_mid),
        )

    lo, hi, x_lo, x_hi = lax.fori_loop(0, 32, bisect, (t0, t1, old_x, new_x))
    spread = x_hi - x_lo
    fraction = jnp.where(spread != 0, (1 - x_lo) / jnp.where(spread != 0, spread, 1), .5)
    return lo + jnp.clip(fraction, 0., 1.) * (hi - lo)


class _ModeSwitchingCashKarp(_MagnetoionicMode, CashKarp):
    history_size: int = 1002
    mode_switching: bool = True
    switch_hamiltonians: bool = True
    interpolation_cls = _SplitCashKarpInterpolation

    def _advance(self, terms, t0, t1, y0, args, base, made_jump, mode):
        w, funcs, parameters = args
        old_x = X(y0[0], w, funcs[0], parameters[0])
        start_above = old_x > 1
        step_args = (*args, mode, start_above) if self.mode_switching else (*args, mode)
        y1, error, dense, trial_base, result = CashKarp.step(
            self, terms, t0, t1, y0, step_args, base, made_jump,
        )
        no_switch = jnp.asarray(False)
        unsplit = (
            (y1, error, dict(split_time=t1, before=dense, after=dense), trial_base, result),
            no_switch, no_switch, t1,
        )
        if not self.mode_switching:
            return unsplit

        new_x = X(y1[0], w, funcs[0], parameters[0])
        # Keep both subintervals representable even when the root rounds to an endpoint.
        margin = 2 * jnp.finfo(t1.dtype).eps * jnp.maximum(jnp.abs(t0), jnp.abs(t1))
        brackets = (start_above != (new_x > 1)) & (t1 - t0 > 2 * margin)

        def split(_):
            trial = ThirdOrderHermitePolynomialInterpolation.from_k(t0=t0, t1=t1, **dense)

            def x_at(time):
                return X(trial.evaluate(time)[0], w, funcs[0], parameters[0])

            crossing_time = _bracketed_crossing_time(t0, t1, old_x, new_x, x_at)
            crossing_time = jnp.clip(crossing_time, t0 + margin, t1 - margin)
            crossing_state = trial.evaluate(crossing_time)
            r_cross, k_cross = crossing_state
            z = Z(r_cross, w, funcs[2], parameters[2])
            zt = Zt(r_cross, k_cross, w, funcs, parameters)
            mode_changed = brackets & (z > zt)
            warning = brackets & (z == zt)

            def restart(_):
                restart_time = jnp.where(mode_changed, crossing_time, t0)
                restart_state = tree_util.tree_map(
                    lambda at_crossing, start: jnp.where(mode_changed, at_crossing, start),
                    crossing_state, y0,
                )
                end, tail_error, tail, tail_base, tail_result = CashKarp.step(
                    self, terms, restart_time, t1, restart_state,
                    (*args, mode ^ mode_changed, start_above ^ mode_changed), trial_base, True,
                )
                # Include both error estimates without cancellation.
                total_error = tree_util.tree_map(
                    lambda first, last: jnp.abs(first) + jnp.abs(last), error, tail_error,
                )
                split_step = (
                    end, total_error, dict(split_time=crossing_time, before=dense, after=tail),
                    tail_base, RESULTS.where(result == RESULTS.successful, tail_result, result),
                )
                return tree_util.tree_map(
                    lambda new, old: jnp.where(mode_changed, new, old), split_step, unsplit[0],
                )

            step = lax.cond(unvmap_any(mode_changed), restart, lambda _: unsplit[0], operand=None)
            return step, mode_changed, warning, crossing_time

        return lax.cond(unvmap_any(brackets), split, lambda _: unsplit, operand=None)


def _print_accepted_warnings(count):
    if count:
        print(f"Warning: Z == Zt at {count} accepted X=1 crossing(s); keeping current mode.")


def _report_mode_warnings(count):
    """Report a completed trace's warnings together, outside the solver loop."""
    def emit_warnings(_):
        debug.callback(_print_accepted_warnings, count)

    lax.cond(count > 0, emit_warnings, lambda _: None, operand=None)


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

        fixed_step_s=None,

        track_polarization=True,
        mode_switching=True,
        adaptive=None,

        save_dense=False,

        fixed_solver_factory=None,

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

    hamiltonian_gradient = grad(mode_hamiltonian, (0, 1, 2))

    def vector_field(t, y, args):
        r, k = y

        w, funcs, func_args = args[:3]
        mode = args[3] if len(args) >= 4 else jnp.asarray(func_args[3] == "X")
        if H_func is AHH and len(args) == 5:
            # Continue the same AH root across X=1 when constructing the trial
            # interpolant. The accepted mode still changes at the located crossing.
            above = X(r, w, funcs[0], func_args[0]) > 1
            across = above != args[4]

            def continue_branch(_):
                return mode ^ (across & (Z(r, w, funcs[2], func_args[2]) > Zt(r, k, w, funcs, func_args)))

            mode = lax.cond(unvmap_any(across), continue_branch, lambda _: mode, operand=None)

        dHdr, dHdk, dHdw = hamiltonian_gradient(r, k, w, funcs, func_args, mode)
        drdt = -dHdk / dHdw
        dkdt = dHdr / dHdw

        return drdt, dkdt

    def hit_ground(t,y,args,**kwargs):

        r,k = y

        z=r[-1]

        return z if receiver_altitude is None else z - receiver_altitude

    event = Event(hit_ground) if receiver_altitude is None else Event(
        hit_ground, root_finder=optx.Newton(rtol=1e-8, atol=1e-8), direction=False,
    )

    term = ODETerm(vector_field)

    # Endpoint-only traces without a receiver event need the active mode and
    # warning count, but never look up the mode at an earlier time.
    record_mode_history = (save_trajectory or use_event or track_polarization
                           or fixed_solver_factory is not None)
    if adaptive is None:
        if fixed_solver_factory is None:
            solver = _ModeSwitchingTsit5(
                history_size=N_steps + 2 if record_mode_history else 0,
                mode_switching=mode_switching,
                switch_hamiltonians=H_func is AHH,
            )
        else:
            solver = fixed_solver_factory(history_size=N_steps + 2)
        controller = ConstantStepSize()
        max_steps = 100_000
    else:
        max_steps = adaptive.max_steps
        solver = _ModeSwitchingCashKarp(
            history_size=max_steps + 1 if record_mode_history else 0,
            mode_switching=mode_switching,
            switch_hamiltonians=H_func is AHH,
        )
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

        SaveAt(ts=jnp.linspace(t0, t1, N_steps), t1=use_event and receiver_altitude is not None,
               dense=save_dense, solver_state=True)

        if save_trajectory

        else SaveAt(t1=True, dense=save_dense, solver_state=True)

    )

    dt0 = (T / (N_steps if integration_steps is None else integration_steps)
           if adaptive is None else None)
    if adaptive is None and fixed_step_s is not None:
        dt0 = fixed_step_s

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
    if not record_mode_history:
        sol.stats.update(
            mode_is_x=jnp.broadcast_to(final_mode, sol.ts.shape),
            final_mode_is_x=final_mode,
            mode_warning_count=warnings,
            mode_warning_times=jnp.empty(0, dtype=sol.ts.dtype),
            mode_switch_times=jnp.empty(0, dtype=sol.ts.dtype),
        )
        if mode_switching:
            _report_mode_warnings(warnings)
        return sol
    if use_event and receiver_altitude is not None:
        # A receiver root can terminate the ray before the last step endpoint.
        endpoint = jnp.max(jnp.where(jnp.isfinite(sol.ts), sol.ts, -jnp.inf))
        final_mode = modes[jnp.searchsorted(times, endpoint, side="right") - 1]
        warnings = jnp.where(warnings <= endpoint, warnings, jnp.inf)
        switches = jnp.where(switches <= endpoint, switches, jnp.inf)
    indices = jnp.clip(jnp.searchsorted(times, sol.ts, side="right") - 1, 0, len(times) - 1)
    sample_modes = modes[indices]
    warning_count = jnp.sum(jnp.isfinite(warnings))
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
    if mode_switching:
        _report_mode_warnings(warning_count)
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
    fixed_step_s=None,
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
        if fixed_step_s is not None:
            dt0 = fixed_step_s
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
