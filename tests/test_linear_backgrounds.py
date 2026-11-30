"""Generic horizontal density slopes over arbitrary altitudinal profiles."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from RayDen.constants import c, e, eps0, me
from RayDen.models.density import chap, firic
from RayDen.rt import parameterization, make_nfnc_tracer, make_wfwc_tracer
from RayDen.rt.tracing import make_model, make_tracer


def constant(r, p):
    return jnp.asarray(p)


class LinearBackgroundTests(unittest.TestCase):
    def test_builtin_profiles_and_horizontal_gradient(self):
        profiles = ((chap,jnp.array([1e11,250e3,40e3])),
                    (firic,jnp.array([10.,18.,71.,110.,184.,321.,18.,46.,106.])))
        for func, args in profiles:
            for dim, count in ((2,1),(3,1),(3,2)):
                slopes = jnp.array([2e-7,-3e-7])[:count]
                field = parameterization(func,args,linearly_varying=True,
                    num_dims_to_vary=count,horizontal_slopes=slopes)
                point = jnp.array([25e3,220e3] if dim == 2 else [25e3,-10e3,220e3])
                reference = point.at[:-1].set(0.)
                factor = 1.+jnp.dot(slopes,point[:count])
                expected = func(reference,args)*factor
                np.testing.assert_allclose(field.func(point,field.args),expected)
                gradient = jax.grad(field.func)(point,field.args)
                horizontal_hessian = jax.hessian(field.func)(point,field.args)[:-1,:-1]
                np.testing.assert_allclose(horizontal_hessian,0.,atol=0.)
                np.testing.assert_allclose(gradient[:count],func(reference,args)*slopes)
                np.testing.assert_allclose(gradient[-1],jax.grad(func)(reference,args)[-1]*factor)
                if dim == 3 and count == 1:
                    self.assertEqual(float(gradient[1]),0.)
                # Both altitude parameters and user slopes remain differentiable.
                base_gradient, slope_gradient = jax.grad(field.func,1)(point,field.args)
                self.assertTrue(np.isfinite(base_gradient).all())
                np.testing.assert_allclose(slope_gradient,func(reference,args)*point[:count])

    def test_density_varies_linearly_and_base_is_referenced_at_origin(self):
        def supplied(r,p):
            return p*r[-1]+100*r[0]**2
        field = parameterization(supplied,2.,linearly_varying=True,horizontal_slopes=.1)
        values = jax.vmap(lambda x:field.func(jnp.array([x,10.]),field.args))(jnp.array([-5.,0.,5.]))
        np.testing.assert_allclose(values,[10.,20.,30.])
        base = parameterization(supplied,2.)
        self.assertIs(base.func,supplied)
        self.assertEqual(base.args,2.)

    def test_nfnc_ray_bends_in_each_selected_direction(self):
        frequency = 5e6
        duration = 1e-4
        for dim, slopes in ((2,[1e-5]),(3,[1e-5,-2e-5])):
            field = parameterization(constant,1e10,linearly_varying=True,
                num_dims_to_vary=len(slopes),horizontal_slopes=slopes)
            sol = make_nfnc_tracer(field,dim=dim,N_steps=32,use_event=False)(
                frequency,h0=100e3,theta=40.,phi=20.,T=duration)
            initial_k = np.asarray(sol.ys[1][0])
            gradient = 1e10*np.array(slopes+[0.])
            w = 2*np.pi*frequency
            acceleration = -c**2*e**2*gradient/(2*eps0*me*w**2)
            expected = np.array([0.]*(dim-1)+[100e3])+c**2/w*initial_k*duration+.5*acceleration*duration**2
            np.testing.assert_allclose(sol.ys[0][-1],expected,atol=1e-7)

    def test_wfwc_supports_the_same_density_option(self):
        field = parameterization(chap,jnp.array([1e11,250e3,40e3]),
            linearly_varying=True,num_dims_to_vary=2,horizontal_slopes=[1e-8,-2e-8])
        trace = make_wfwc_tracer(field,
            parameterization(constant,jnp.array([1e-5,2e-5,3e-5])),
            parameterization(constant,1.),N_steps=16,use_event=False)
        sol = trace(10e6,h0=100e3,T=1e-4)
        self.assertTrue(np.isfinite(sol.ys[0]).all())

    def test_legacy_model_options_use_the_same_backend(self):
        args = jnp.array([1e11,250e3,40e3])
        model = make_model(chap,args,linearly_varying=True,num_dims_to_vary=1,
                           horizontal_slopes=2e-7)
        point = jnp.array([20e3,200e3])
        np.testing.assert_allclose(model['dens_func'](point,model['dens_args']),
                                   chap(point,args)*(1.+2e-7*point[0]))
        sol = make_tracer('NFNC',model,2,16,False)(model,10e6,100e3,40.,0.,1e-4)
        self.assertTrue(np.isfinite(sol.ys[0]).all())

    def test_zero_lower_atmosphere_and_fractional_change_at_all_heights(self):
        for func,p in ((chap,jnp.array([1e11,350e3,40e3])),
                       (firic,jnp.array([10.,18.,71.,110.,184.,321.,18.,46.,106.]))):
            field = parameterization(func,p,linearly_varying=True,num_dims_to_vary=2,
                                     horizontal_slopes=[2e-7,-1e-7])
            for height in (10.,100e3,250e3,350e3):
                point = jnp.array([-65459.,120091.,height])
                baseline = func(point.at[:-1].set(0.),p)
                value = field.func(point,field.args)
                self.assertGreaterEqual(float(value),0.)
                np.testing.assert_allclose(value,baseline*.9748991,rtol=1e-12,atol=0.)
                np.testing.assert_allclose(jax.grad(field.func)(point,field.args)[:2],
                                           baseline*jnp.array([2e-7,-1e-7]),rtol=1e-12,atol=0.)

    def test_invalid_options_and_dimensions(self):
        for options in (dict(linearly_varying=True),dict(horizontal_slopes=[1.]),
                        dict(linearly_varying=True,num_dims_to_vary=3,horizontal_slopes=[1.,2.,3.]),
                        dict(linearly_varying=True,num_dims_to_vary=2,horizontal_slopes=[1.]),
                        dict(linearly_varying=True,horizontal_slopes=[np.nan]),
                        dict(linearly_varying=True,num_dims_to_vary=True,horizontal_slopes=[1.])):
            with self.assertRaises(ValueError):
                parameterization(constant,1.,**options)
        field = parameterization(constant,1.,linearly_varying=True,
                                 num_dims_to_vary=2,horizontal_slopes=[1.,2.])
        for dim in (1,2):
            with self.assertRaisesRegex(ValueError,'horizontal dimensions'):
                make_nfnc_tracer(field,dim=dim)
        vector = parameterization(constant,jnp.ones(3),linearly_varying=True,horizontal_slopes=1.)
        with self.assertRaisesRegex(ValueError,'scalar density'):
            make_nfnc_tracer(vector,dim=3)
