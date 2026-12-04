"""Critical-point mode switching checks. Run: python tests/check_critical_point.py."""

import contextlib
import io
import jax
import jax.numpy as jnp
import numpy as np
from diffrax import RESULTS
from RayDen.rt import parameterization, make_wfwc_tracer, make_nfnc_tracer
from RayDen.rt.tracing import make_model, make_wfwc_reflection_batch
from RayDen.rt.dispersion import polarization
from RayDen.constants import c, e, me, eps0

f = 1e7
w = 2*jnp.pi*f
critical = me*eps0*w*w/e**2

def density(r, a):
    return critical*(.5+r[-1]/1000.)

def constant(r, a):
    return a

def vacuum(r, k, w, funcs, args):
    return c*c*jnp.dot(k, k)/(w*w)-1

def sensitive(r, k, w, funcs, args):
    return vacuum(r, k, w, funcs, args) + (.1 if args[3] == 'X' else 0.)*c*k[0]/w

def trace_for(mode, b, collision, use_event=False, hamiltonian=vacuum, *, mode_switching=True):
    fields = (parameterization(density, None), parameterization(constant, b),
              parameterization(constant, jnp.asarray(collision)))
    return make_wfwc_tracer(*fields, mode=mode, N_steps=32,
                           use_event=use_event, hamiltonian=hamiltonian,
                           mode_switching=mode_switching)

angled = jnp.array([1e-5, 0., 3e-5])
parallel = jnp.array([0., 0., 3e-5])
for initial in ('O', 'X'):
    for case, b, collision in (('greater', angled, 1e9),
                                ('less', angled, 0.), ('equal', parallel, 0.)):
        for direction, altitude, duration in ((1., 10., 3e-6), (-1., 800., 2e-6)):
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                sol = trace_for(initial, b, collision)(
                    f, T=duration, initial_position=jnp.array([0., 0., altitude]),
                    initial_wavevector=jnp.array([0., 0., direction*w/c]))
                jax.block_until_ready(sol)
                jax.effects_barrier()
            assert sol.result == RESULTS.successful
            switched = case == 'greater'
            assert bool(sol.stats['final_mode_is_x']) == ((initial == 'X') ^ switched)
            assert np.isfinite(sol.stats['mode_switch_times']).sum() == int(switched)
            assert int(sol.stats['mode_warning_count']) == int(case == 'equal')
            assert ('Warning:' in output.getvalue()) == (case == 'equal')
            assert np.isfinite(sol.stats['mode_warning_times']).sum() == int(case == 'equal')
            expected = []
            funcs = (density, constant, constant)
            for r, k, mode in zip(*sol.ys[:2], sol.stats['mode_is_x']):
                args = (None, b, jnp.asarray(collision), 'X' if mode else 'O')
                expected.append(polarization(r, k, w, funcs, args))
            np.testing.assert_allclose(sol.ys[2], expected, rtol=1e-10, atol=1e-10)
print('Both crossing directions and initial modes: Z>Zt switches, Z<Zt retains, Z==Zt prints/saves warning; polarization follows mode.')

changing = trace_for('O', angled, 1e9, hamiltonian=sensitive)(
    f, T=3e-6, initial_position=jnp.array([0., 0., 10.]),
    initial_wavevector=jnp.array([0., 0., w/c]))
assert float(changing.ys[0][-1, 0]) > 1.
print('Mode changes affect subsequent Hamiltonian integration.')

for initial in ('O', 'X'):
    fixed = trace_for(initial, angled, 1e9, hamiltonian=sensitive, mode_switching=False)
    trajectory = fixed(f, h0=800., theta=-90., T=3e-6)
    landing = fixed.landing(f, 800., -90., 0., 3e-6, 100.)
    assert trajectory.result == RESULTS.successful
    assert landing.result == RESULTS.event_occurred
    for sol in (trajectory, landing):
        assert sol.ys[0][-1, -1] < 500.
        assert bool(sol.stats['final_mode_is_x']) == (initial == 'X')
        assert np.all(np.asarray(sol.stats['mode_is_x']) == (initial == 'X'))
        assert not np.isfinite(sol.stats['mode_switch_times']).any()
        assert (float(sol.ys[0][-1, 0]) > 1.) == (initial == 'X')
print('Fixed O and X modes persist through critical crossings in trajectories and landing traces.')

for enabled in (False, True):
    sol = trace_for('O', angled, 1e9, use_event=enabled)(
        f, T=3e-6, initial_position=jnp.array([0., 0., 10.]),
        initial_wavevector=jnp.array([0., 0., w/c]))
    assert sol.result == RESULTS.successful and bool(sol.stats['final_mode_is_x'])
ground = trace_for('O', angled, 1e9, use_event=True)(f, h0=10., theta=-90., T=3e-6)
assert ground.result == RESULTS.event_occurred
assert make_nfnc_tracer(parameterization(density, None), dim=1, N_steps=32,
                        use_event=False)(f, h0=10., T=3e-6).result == RESULTS.successful
print('Ground stopping and crossing checks are independent; NFNC continues through cutoff.')

model = make_model(density, None, constant, angled, constant, jnp.asarray(1e9), vacuum)
batch = make_wfwc_reflection_batch(model, N_steps=8)
assert not np.asarray(batch((None, angled, jnp.asarray(1e9), 'O'), jnp.array([1e7, 2e7]))).any()
print('Frequency-batched ground classifier passed.')

def oscillating_density(r, a):
    return critical*(.95+.1*jnp.sin(2*jnp.pi*r[-1]/300.))

repeated = make_wfwc_tracer(
    parameterization(oscillating_density, None), parameterization(constant, angled),
    parameterization(constant, jnp.asarray(1e9)), N_steps=64, use_event=False,
    hamiltonian=vacuum)(f, T=3e-6, initial_position=jnp.array([0., 0., 10.]),
                       initial_wavevector=jnp.array([0., 0., w/c]))
switch_count = np.isfinite(repeated.stats['mode_switch_times']).sum()
assert switch_count >= 4
assert bool(repeated.stats['final_mode_is_x']) == bool(switch_count % 2)
print('Repeated crossings retain and toggle the current mode correctly.')

warning_trace = make_wfwc_tracer(
    parameterization(oscillating_density, None), parameterization(constant, parallel),
    parameterization(constant, jnp.asarray(0.)), N_steps=64, use_event=False,
    hamiltonian=vacuum, track_polarization=False,
)

def trace_from_altitude(altitude):
    return warning_trace(f, T=3e-6, initial_position=jnp.array([0., 0., altitude]),
                         initial_wavevector=jnp.array([0., 0., w/c]))

output = io.StringIO()
with contextlib.redirect_stdout(output):
    batch = jax.block_until_ready(jax.jit(jax.vmap(trace_from_altitude))(jnp.array([10., 20.])))
    jax.effects_barrier()
warning_counts = np.asarray(batch.stats['mode_warning_count'])
assert np.all(warning_counts > 1)
np.testing.assert_array_equal(np.isfinite(batch.stats['mode_warning_times']).sum(axis=1), warning_counts)
assert output.getvalue().count('Warning:') == len(warning_counts)
print('Batched traces save every warning time and print one summary per ray.')

def endpoint(collision_rate):
    return trace_for('O', angled, collision_rate)(
        f, T=3e-6, initial_position=jnp.array([0., 0., 10.]),
        initial_wavevector=jnp.array([0., 0., w/c])).ys[0][-1, -1]

assert np.isfinite(jax.jacfwd(endpoint)(jnp.asarray(1e9)))
print('Forward differentiation remains supported with mode switching.')
