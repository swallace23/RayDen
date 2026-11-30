"""Regression tests for Fontell adaptive ray integration."""
import unittest

from diffrax import ODETerm, RESULTS, SaveAt, diffeqsolve
import jax.numpy as jnp
import numpy as np

from RayDen.constants import c, e, eps0, me
from RayDen.rt import CashKarpOptions, make_wfwc_tracer, parameterization
from RayDen.rt._cash_karp import CashKarp, FontellController


def constant(r, value):
    return jnp.asarray(value)


def critical_profile(r, critical_density):
    return critical_density * (0.5 + r[-1] / 1000.)


def mode_sensitive_vacuum(r, k, w, funcs, args):
    vacuum = c**2 * jnp.dot(k, k) / w**2 - 1.
    return vacuum + (0.1 * c * k[0] / w if args[3] == "X" else 0.)


class CashKarpTests(unittest.TestCase):
    def test_controller_retry_and_growth_limits(self):
        controller = FontellController(CashKarpOptions(
            position_atol=1., position_rtol=0., wavevector_atol=2.,
            wavevector_rtol=0., max_step=100.,
        ))
        state = (jnp.zeros(3), jnp.zeros(3))
        error = (jnp.full(3, 32.), jnp.full(3, 64.))
        keep, start, end, _, rejected, _ = controller.adapt_step_size(
            0., 1., state, state, None, error, 5, False,
        )
        self.assertFalse(keep)
        self.assertEqual(float(start), 0.)
        self.assertAlmostEqual(float(end), 0.45)
        self.assertTrue(rejected)

        zero_error = state
        for after_rejection, expected_step in ((True, 1.), (False, 10.)):
            keep, start, end, _, rejected, _ = controller.adapt_step_size(
                0., 1., state, state, None, zero_error, 5, after_rejection,
            )
            self.assertTrue(keep)
            self.assertFalse(rejected)
            self.assertAlmostEqual(float(end - start), expected_step)

    def test_rejection_and_dense_solution(self):
        options = CashKarpOptions(initial_step=0.5, max_step=0.5, max_steps=100)
        times = jnp.linspace(0., 1., 21)
        sol = diffeqsolve(
            ODETerm(lambda t, y, args: y), CashKarp(), t0=0., t1=1., dt0=None,
            y0=(jnp.ones(1), jnp.ones(1)), saveat=SaveAt(ts=times),
            stepsize_controller=FontellController(options), max_steps=options.max_steps,
        )
        self.assertEqual(sol.result, RESULTS.successful)
        self.assertGreater(int(sol.stats["num_rejected_steps"]), 0)
        np.testing.assert_allclose(sol.ys[0][:, 0], np.exp(times), rtol=2e-6)

    def test_adaptive_wfwc_mode_history_and_receiver(self):
        f = 1e7
        critical_density = me * eps0 * (2 * np.pi * f)**2 / e**2
        fields = (
            parameterization(critical_profile, critical_density),
            parameterization(constant, jnp.array([1e-5, 0., 3e-5])),
            parameterization(constant, 1e9),
        )
        options = CashKarpOptions(max_step=2e-7, max_steps=64)
        for switching in (True, False):
            with self.subTest(switching=switching):
                trace = make_wfwc_tracer(
                    *fields, adaptive=options, N_steps=4, use_event=False,
                    mode_switching=switching, hamiltonian=mode_sensitive_vacuum,
                    track_polarization=False,
                )
                sol = trace(f, h0=800., theta=-90., T=3e-6)
                self.assertEqual(sol.result, RESULTS.successful)
                self.assertGreater(int(sol.stats["num_accepted_steps"]), len(sol.ts))
                np.testing.assert_array_equal(sol.stats["mode_is_x"], [False, False, switching, switching])
                self.assertEqual(np.isfinite(sol.stats["mode_switch_times"]).sum(), int(switching))
                self.assertEqual(float(sol.ys[0][-1, 0]) > 1., switching)

                landing = trace.landing(f, 800., -90., 0., 3e-6, 100.)
                self.assertEqual(landing.result, RESULTS.event_occurred)
                self.assertAlmostEqual(float(landing.ys[0][-1, -1]), 100.)
                self.assertEqual(bool(landing.stats["final_mode_is_x"]), switching)
