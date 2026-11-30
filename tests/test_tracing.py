"""Background composition, dimensions, and differentiable tracer regressions."""
import unittest
from itertools import product

import jax
import jax.numpy as jnp
import numpy as np
from diffrax import RESULTS

from RayDen.rt import grid, parameterization, make_nfnc_tracer, make_wfwc_tracer
from RayDen.rt.tracing import make_model, make_tracer, tracer, make_wfwc_reflection_batch


def constant(r, value):
    return jnp.asarray(value)


class BackgroundTests(unittest.TestCase):
    def test_affine_interpolation_and_gradients(self):
        for dim in (1, 2, 3):
            axes = tuple(np.array([-2., 0., 3.]) for _ in range(dim))
            mesh = np.meshgrid(*axes, indexing='ij')
            values = 10. + sum((i + 1) * x for i, x in enumerate(mesh))
            field = grid(axes, values)
            for point in (jnp.full(dim, .5), jnp.full(dim, 4.)):
                np.testing.assert_allclose(field.func(point, field.args), 10. + sum((i+1)*point[i] for i in range(dim)))
                np.testing.assert_allclose(jax.grad(field.func)(point, field.args), np.arange(1, dim+1))
            derivative = jax.grad(lambda samples: field.func(jnp.full(dim, .5), (field.args[0], samples)))(field.args[1])
            self.assertAlmostEqual(float(derivative.sum()), 1.)
            vector = grid(axes, np.stack([values, 2*values, 3*values], axis=-1))
            np.testing.assert_allclose(vector.func(jnp.zeros(dim), vector.args), [10.,20.,30.])

    def test_nfnc_all_dimensions_and_representations(self):
        for dim, discrete in product((1, 2, 3), (False, True)):
            field = grid(([0., 1e6],), [1e8, 1e8], coordinates=(-1,)) if discrete else parameterization(constant, 1e8)
            trace = make_nfnc_tracer(field, dim=dim, N_steps=8, use_event=False)
            sol = trace(5e6, T=1e-5)
            self.assertEqual(sol.ys[0].shape, (8, dim))
            self.assertTrue(np.isfinite(sol.ys[0]).all())

    def test_wfwc_all_mixed_combinations(self):
        analytic = (parameterization(constant, 1e8), parameterization(constant, jnp.array([1e-5, 0., 3e-5])), parameterization(constant, 1.))
        discrete = (grid(([0., 1e6],), [1e8,1e8], coordinates=(-1,)), grid(([0., 1e6],), [[1e-5,0.,3e-5]]*2, coordinates=(-1,)), grid(([0., 1e6],), [1.,1.], coordinates=(-1,)))
        reference = None
        for choices in product((False, True), repeat=3):
            fields = tuple(discrete[i] if choice else analytic[i] for i,choice in enumerate(choices))
            sol = make_wfwc_tracer(*fields, N_steps=8, use_event=False)(5e6, T=1e-5)
            self.assertTrue(np.isfinite(sol.ys[0]).all())
            if reference is None:
                reference = sol.ys[0]
            np.testing.assert_allclose(sol.ys[0], reference, atol=1e-8)

    def test_validation(self):
        field = parameterization(constant, 1.)
        model = make_model(constant, 1.)
        for dim in (1, 2):
            with self.assertRaisesRegex(ValueError, 'WFWC requires'):
                make_wfwc_tracer(field, field, field, dim=dim)
            with self.assertRaisesRegex(ValueError, 'WFWC requires'):
                make_tracer('WFWC', model, dim, 8, False)
            with self.assertRaisesRegex(ValueError, 'WFWC requires'):
                tracer((constant,)*3, (1.,)*3, 5e6, dim=dim)
            with self.assertRaisesRegex(ValueError, 'WFWC requires'):
                make_wfwc_reflection_batch(model, dim=dim)
        for axes, values in ((([1.,0.],), [1.,2.]), (([0.],), [1.]), (([0.,1.],), [1.])):
            with self.assertRaises(ValueError):
                grid(axes, values)
        with self.assertRaisesRegex(ValueError, 'coordinates'):
            make_nfnc_tracer(grid(([0.,1.],), [1.,2.], coordinates=(2,)), dim=2)
        with self.assertRaises(ValueError):
            make_wfwc_tracer(field, field, field)

    def test_ground_event_and_forward_derivative(self):
        density = parameterization(lambda r, slope: 1e8 + slope*r[-1], 1e7)
        sol = make_nfnc_tracer(density, dim=1, N_steps=32)(1e6, h0=10., T=1e-3)
        self.assertEqual(sol.result, RESULTS.event_occurred)
        def endpoint(slope):
            trace = make_nfnc_tracer(parameterization(density.func, slope), dim=1, N_steps=8, use_event=False)
            return trace(5e6, T=1e-5).ys[0][-1,0]
        derivative = jax.jacfwd(endpoint)(jnp.array(1e6))
        finite_difference = (endpoint(1e6+100.)-endpoint(1e6-100.))/200.
        np.testing.assert_allclose(derivative, finite_difference, rtol=1e-5)
