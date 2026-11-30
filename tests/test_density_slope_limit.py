"""Positivity limits for the fractional horizontal density model."""
from itertools import product
import unittest

import jax.numpy as jnp
import numpy as np

from RayDen.models.density import chap, firic, max_horizontal_density_slope
from RayDen.rt import parameterization


def constant(r,p):
    return jnp.asarray(p)


class DensitySlopeLimitTests(unittest.TestCase):
    def test_directed_bound_is_attained_and_larger_slopes_fail(self):
        bounds = np.array([[-2.,1.],[-1.,3.]])
        direction = np.array([2.,-1.])
        result = max_horizontal_density_slope(constant,100.,altitudes_m=[0.,10.],
            horizontal_bounds_m=bounds,direction=direction,density_floor_m3=10.,return_details=True)
        slope = result['max_slope_per_m']*result['direction']
        field = parameterization(constant,100.,linearly_varying=True,
                                 num_dims_to_vary=2,horizontal_slopes=slope)
        values = [float(field.func(jnp.array([x,y,0.]),field.args))
                  for x,y in product(*bounds)]
        self.assertAlmostEqual(min(values),10.)
        bad = parameterization(constant,100.,linearly_varying=True,
                               num_dims_to_vary=2,horizontal_slopes=slope*1.01)
        corner = jnp.array([*result['worst_horizontal_position_m'],0.])
        self.assertLess(float(bad.func(corner,bad.args)),10.)

    def test_all_orientation_bound_and_direction_asymmetry(self):
        maximum = max_horizontal_density_slope(constant,100.,altitudes_m=[0.],
                                               horizontal_bounds_m=[[-3.,1.],[-4.,2.]])
        self.assertEqual(maximum,.2)
        for angle in np.linspace(0.,2*np.pi,65):
            slope = maximum*np.array([np.cos(angle),np.sin(angle)])
            for corner in product([-3.,1.],[-4.,2.]):
                self.assertGreaterEqual(100.*(1.+np.dot(slope,corner)),-1e-12)
        self.assertEqual(max_horizontal_density_slope(constant,100.,altitudes_m=[0.],
                            horizontal_bounds_m=(-2.,10.),direction=1.),.5)
        self.assertEqual(max_horizontal_density_slope(constant,100.,altitudes_m=[0.],
                            horizontal_bounds_m=(-2.,10.),direction=-1.),.1)

    def test_zero_profile_and_unbounded_increasing_direction(self):
        args = jnp.array([1e11,350e3,40e3])
        bounds = [[-65459.,0.],[0.,120091.]]
        maximum = max_horizontal_density_slope(chap,args,altitudes_m=[10.,100e3,350e3],
                            horizontal_bounds_m=bounds,direction=[2.,-1.])
        self.assertAlmostEqual(maximum,1./((2.*65459.+120091.)/np.sqrt(5.)))
        self.assertTrue(np.isinf(max_horizontal_density_slope(constant,0.,altitudes_m=[0.],
                            horizontal_bounds_m=(0.,10.),direction=1.)))
        self.assertTrue(np.isinf(max_horizontal_density_slope(constant,1.,altitudes_m=[0.],
                            horizontal_bounds_m=(0.,0.))))

    def test_profile_minimum_parameters_and_coordinate_dimension(self):
        for func,p in ((chap,jnp.array([1e11,350e3,40e3])),
                       (firic,jnp.array([10.,18.,71.,110.,184.,321.,18.,46.,106.]))):
            heights=np.array([250e3,300e3,350e3])
            result=max_horizontal_density_slope(func,p,altitudes_m=heights,
                horizontal_bounds_m=(-1e5,1e5),dim=3,return_details=True)
            densities=np.array([func(jnp.array([0.,0.,z]),p) for z in heights])
            self.assertAlmostEqual(result['max_slope_per_m'],1./1e5)
            self.assertEqual(result['limiting_altitude_m'],heights[densities.argmin()])
        def three_dimensional(r,p):
            x,y,z=r
            return p+z
        self.assertEqual(max_horizontal_density_slope(three_dimensional,100.,
            altitudes_m=[10.,20.],horizontal_bounds_m=(-2.,2.),dim=3),.5)

    def test_invalid_inputs(self):
        base=dict(altitudes_m=[0.],horizontal_bounds_m=(-1.,1.))
        cases=(dict(altitudes_m=[]),dict(altitudes_m=[np.nan]),
               dict(horizontal_bounds_m=(2.,1.)),dict(horizontal_bounds_m=[[0.,1.]]*3),
               dict(direction=0.),dict(direction=[1.,2.]),dict(direction=[np.inf]),
               dict(density_floor_m3=-1.),dict(dim=1))
        for override in cases:
            with self.assertRaises(ValueError):
                max_horizontal_density_slope(constant,100.,**(base|override))
        with self.assertRaisesRegex(ValueError,'base profile'):
            max_horizontal_density_slope(constant,-1.,**base)
        with self.assertRaisesRegex(ValueError,'scalar density'):
            max_horizontal_density_slope(constant,jnp.ones(2),**base)
