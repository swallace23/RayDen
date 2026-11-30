"""Reciprocity checks use exact endpoint states in an unchanged background."""
from functools import partial
from types import SimpleNamespace
import unittest

import jax.numpy as jnp
import numpy as np

from RayDen.constants import c, e, eps0, me
from RayDen.rt import check_reciprocity, make_nfnc_tracer, make_wfwc_tracer, parameterization
from RayDen.rt.tracing import make_model, make_tracer


def density(r, p):
    return p[0] + jnp.dot(r, p[1:]) + .1*r[-1]**2


def constant(r, p):
    return jnp.asarray(p)


class ReciprocityTests(unittest.TestCase):
    def test_nfnc_reverses_all_dimensions_in_spatially_varying_background(self):
        for dim in (1, 2, 3):
            field = parameterization(density, jnp.array([1e8] + [i*1e6 for i in range(1,dim+1)]))
            trace = make_nfnc_tracer(field, dim=dim, N_steps=64, use_event=False)
            result = check_reciprocity(trace, 10e6, launch_alt_m=100e3,
                elevation_deg=40., azimuth_deg=25., t_max=2e-4,
                position_tolerance_m=1e-5, wavevector_atol=1e-11, wavevector_rtol=1e-9)
            self.assertTrue(result['passed'], result['max_position_error_m'])
            forward, reverse = result['forward_solution'], result['reverse_solution']
            np.testing.assert_array_equal(reverse.ys[0][0], forward.ys[0][-1])
            np.testing.assert_array_equal(reverse.ys[1][0], -forward.ys[1][-1])
            # Endpoint magnitude must not be replaced with the vacuum w/c value.
            self.assertNotAlmostEqual(float(jnp.linalg.norm(forward.ys[1][-1])), 2*np.pi*10e6/c, places=6)
            self.assertLess(result['return_miss_m'], 1e-5)

    def test_model_bound_legacy_tracer_retraces_a_returning_ray(self):
        slope = 1e7
        def linear(r, p):
            return p*r[-1]
        frequency = 5e6
        acceleration = c**2*e**2*slope/(2*eps0*me*(2*np.pi*frequency)**2)
        duration = 2*c*np.sin(np.deg2rad(45.))/acceleration
        model = make_model(linear, slope)
        trace = partial(make_tracer('NFNC',model,2,128,False),model)
        result = check_reciprocity(trace,frequency,elevation_deg=45.,t_max=duration,
                                  position_tolerance_m=1e-5)
        self.assertTrue(result['passed'])
        z = np.asarray(result['forward_solution'].ys[0])[:,-1]
        self.assertGreater(z.max(), 1000.)
        self.assertAlmostEqual(z[-1], 10., places=7)

    def test_wfwc_retraces_with_fixed_magnetic_and_collision_fields(self):
        trace = make_wfwc_tracer(
            parameterization(density,jnp.array([1e8,1e3,-2e3,1e4])),
            parameterization(constant,jnp.array([1e-5,2e-5,3e-5])),
            parameterization(constant,1.),N_steps=64,use_event=False)
        result = check_reciprocity(trace,10e6,launch_alt_m=100e3,
            elevation_deg=40.,azimuth_deg=25.,t_max=1e-4,position_tolerance_m=1e-4)
        self.assertTrue(result['passed'], result['max_position_error_m'])

    def test_detects_nonreciprocal_trajectory(self):
        def drift_tracer(f,h,theta,phi,T,*,initial_position=None,initial_wavevector=None):
            r = np.array([0.,h]) if initial_position is None else initial_position
            k = np.array([1.,1.]) if initial_wavevector is None else initial_wavevector
            times = np.linspace(0.,T,5)
            positions = r + times[:,None]*(k + np.array([.2,0.]))
            return SimpleNamespace(ts=times,ys=(positions,np.tile(k,(5,1))))
        result = check_reciprocity(drift_tracer,1.,t_max=1.,position_tolerance_m=.01)
        self.assertFalse(result['passed'])
        self.assertFalse(result['position_passed'])
        self.assertTrue(result['wavevector_passed'])
        self.assertAlmostEqual(result['return_miss_m'], .4)

    def test_detects_wavevector_error_even_when_positions_match(self):
        def wrong_wavevector(f,h,theta,phi,T,*,initial_position=None,initial_wavevector=None):
            r = np.array([0.,h]) if initial_position is None else initial_position
            k = np.array([1.,1.]) if initial_wavevector is None else initial_wavevector
            times = np.linspace(0.,T,5)
            return SimpleNamespace(ts=times,ys=(r+times[:,None]*k,np.tile(np.abs(k),(5,1))))
        result = check_reciprocity(wrong_wavevector,1.,t_max=1.)
        self.assertTrue(result['position_passed'])
        self.assertFalse(result['wavevector_passed'])
        self.assertFalse(result['passed'])

    def test_rejects_truncated_or_nonfinite_trajectories(self):
        def incomplete(*args):
            return SimpleNamespace(ts=np.array([0.,.5,np.inf]),
                ys=(np.ones((3,2)),np.ones((3,2))))
        with self.assertRaisesRegex(ValueError,'use_event=False'):
            check_reciprocity(incomplete,1.,t_max=1.)
        trace = make_nfnc_tracer(parameterization(constant,1.),dim=2,N_steps=8,use_event=False)
        for kwargs in (dict(t_max=0.),dict(wavevector_atol=-1.),dict(position_tolerance_m=np.nan)):
            with self.assertRaises(ValueError):
                check_reciprocity(trace,5e6,**kwargs)
        with self.assertRaisesRegex(ValueError,'supplied together'):
            trace(5e6,initial_position=np.ones(2))
        with self.assertRaisesRegex(ValueError,'shape'):
            trace(5e6,initial_position=np.ones(3),initial_wavevector=np.ones(3))
