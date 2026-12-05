"""Generic parameter fits, including FIRIC and scaled physical parameters."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import optimistix as optx

from RayDen.constants import c, e, eps0, me, R_E
from RayDen.models.density import firic
from RayDen.rt import grid, parameterization
from RayDen.tomography import solve_tomography, TomographyOptions
from RayDen.tomography._block_solver import BlockDescent, BlockLevenbergMarquardt
from RayDen.tomography.parameterizations import make_parameterization


FIRIC = np.array([10., 18., 71., 110., 184., 321., 18., 46., 106.])
NAMES = ['cE', 'cF1', 'cF2', 'hmE', 'hmF1', 'hmF2', 'gammaE', 'gammaF1', 'gammaF2']


def linear_density(r, p):
    return p[0] * r[-1]


class ParameterizedTomographyTests(unittest.TestCase):
    def setUp(self):
        self.geometry = dict(lon=np.array([0., 1.]), lat=np.array([0., 1.]),
            altitude_km=np.linspace(90., 400., 12), tx_lon=0., tx_lat=0.,
            rx_lon=1., rx_lat=0.)

    def test_firic_grid_derivatives_and_nine_parameter_fit(self):
        options = TomographyOptions(density_mode='parameterization', background='NFNC',
            fit_launch_angles=False, regularization_weight=0., max_steps=30)
        density, _ = make_parameterization(args=options, expected_shape=(2,2,12),
            geometry=self.geometry, medium_parameter_count=9, ray_count=3,
            density_func=firic)
        derivative = jax.jacfwd(density)(jnp.asarray(FIRIC))
        self.assertTrue(np.isfinite(derivative).all())
        self.assertTrue(np.all(np.any(np.abs(derivative) > 0., axis=(0,1,2))))
        heights = jnp.array([95.,103.,112.,140.,165.,190.,240.,300.,360.])*1e3
        evaluate = jax.vmap(lambda h,p: jnp.log(firic(jnp.array([0.,0.,h]),p)), in_axes=(0,None))
        target = evaluate(heights, jnp.asarray(FIRIC))

        def build_forward(**kwargs):
            def residual(state):
                physical, _, _ = kwargs['split_state'](state)
                return evaluate(heights, physical) - target
            return None,None,None,None,None,None,residual

        # Isolate the nine-parameter optimizer plumbing from ray identifiability.
        with patch('RayDen.tomography.inversion.make_forward_model', side_effect=build_forward):
            result = solve_tomography(self.geometry, [3e6]*3, [.001]*3, [45.]*3, [0.]*3,
                FIRIC*1.0001, density_func=firic, options=options, parameter_names=NAMES)
        np.testing.assert_allclose(result.data['parameters'], FIRIC, rtol=1e-5)
        np.testing.assert_array_equal(result.data['parameter_names'], NAMES)
        self.assertEqual(result.optimizer.value.shape, (9,))
        self.assertEqual(result.data['reconstruction'], 'parameterization')
        np.testing.assert_allclose(result.data['density'], density(result.data['parameters']))

    def test_real_ray_fit_scaled_parameters_and_movie_costs(self):
        frequency = 5e6
        arrival = .0002
        elevation = 45.
        acceleration_factor = c**2 * e**2 / (2 * eps0 * me * (2*np.pi*frequency)**2)
        truth = 2*(10. + c*np.sin(np.deg2rad(elevation))*arrival)/(acceleration_factor*arrival**2)
        distance = c*np.cos(np.deg2rad(elevation))*arrival
        geometry = dict(self.geometry, rx_lon=np.rad2deg(distance/R_E))
        for dim in (2, 3):
            result = solve_tomography(geometry, [frequency], [arrival], [elevation], [0.],
                [truth*.8], density_func=linear_density, parameter_scales=[truth],
                parameter_prior_sigmas=[truth*.2], parameter_names=['density_gradient'],
                options=TomographyOptions(density_mode='parameterization', background='NFNC',
                    ray_dim=dim, fit_launch_angles=False, regularization_weight=0.,
                    max_steps=12, n_steps=21, t_max_ms=1., save_movie_frames=True))
            np.testing.assert_allclose(result.data['parameters'], [truth], rtol=1e-6)
            self.assertLess(result.data['receiver_miss_m'][0], .01)
            self.assertAlmostEqual(result.frames['cost'][-1], result.data['final_cost'], places=10)
            np.testing.assert_allclose(result.frames['parameters'][-1], result.data['parameters'])
            np.testing.assert_allclose(result.data['initial_medium_parameters'] +
                result.optimizer.value*result.data['parameter_scales'], result.data['parameters'])

    def test_real_firic_ray_forward_and_fixed_mixed_backgrounds(self):
        from RayDen.rt.tracing import make_tracer
        for background in ('NFNC', 'WFWC'):
            keywords = {} if background == 'NFNC' else dict(
                magnetic=grid(([0.,1e6],), [[1e-5,0.,3e-5]]*2, coordinates=(-1,)),
                collision=parameterization(lambda r,p: p[0], jnp.array([1.])))
            # Start at truth to verify a full FIRIC ray Jacobian without asserting
            # that one short ray can uniquely recover nine density parameters.
            with patch('RayDen.tomography.forward.at.make_tracer', wraps=make_tracer) as factory:
                result = solve_tomography(self.geometry, [5e6], [.0001], [45.], [0.],
                    FIRIC, density_func=firic, parameter_names=NAMES, **keywords,
                    options=TomographyOptions(density_mode='parameterization', background=background,
                        fit_launch_angles=False, n_steps=12, t_max_ms=.5, max_steps=1))
            model = factory.call_args.args[1]
            self.assertIs(model['dens_func'], firic)
            if background == 'WFWC':
                self.assertIs(model['mag_func'], keywords['magnetic'].func)
                self.assertIs(model['coll_func'], keywords['collision'].func)
            self.assertEqual(result.optimizer.value.shape, (9,))
            self.assertTrue(np.isfinite(result.data['final_cost']))

    def test_joint_parameterized_fit_recovers_shared_medium_and_distinct_ray_angles(self):
        frequencies = np.array([3e6, 5e6, 7e6])
        expected_elevations = 45. + frequencies / 1e6
        expected_azimuths = -frequencies / 1e6
        distance = np.deg2rad(1.) * R_E

        def trace(model, frequency, launch_altitude, elevation, azimuth, duration):
            mhz = frequency / 1e6
            density_residual = model["dens_args"][0] - 10.
            position = jnp.array([
                distance + elevation - (45. + mhz) + density_residual,
                azimuth + mhz,
                mhz * density_residual,
            ])
            return SimpleNamespace(ts=jnp.array([0., duration]), ys=(jnp.stack([position, position]),))

        options = TomographyOptions(
            density_mode="parameterization", background="NFNC", regularization_weight=0.,
            horizontal_scale_km=0.001, vertical_scale_km=0.001, max_steps=12,
            elevation_prior_sigma_deg=1e6, azimuth_prior_sigma_deg=1e6,
            ray_batch_size=2,
        )
        logs = []
        with patch("RayDen.tomography.forward.at.make_tracer", return_value=trace):
            result = solve_tomography(
                self.geometry, frequencies, [0.001] * 3,
                expected_elevations, expected_azimuths, [8.],
                initial_elevations=expected_elevations + 2.,
                initial_azimuths=expected_azimuths - 1.,
                density_func=linear_density, options=options, logger=logs.append,
            )
        np.testing.assert_allclose(result.data["parameters"], [10.], atol=1e-6)
        np.testing.assert_allclose(result.data["elevation_deg"], expected_elevations, atol=1e-6)
        np.testing.assert_allclose(result.data["azimuth_deg"], expected_azimuths, atol=1e-6)
        np.testing.assert_allclose(result.data["receiver_miss_m"], 0., atol=1e-6)
        self.assertEqual(result.data["optimizer_linear_solver"], "block_qr")
        self.assertEqual(len(result.data["optimizer_step_wall_seconds"]), result.optimizer.stats["num_steps"])
        self.assertTrue(any("accepted=True" in line for line in logs))

    def test_block_lm_matches_dense_qr_with_density_and_angle_priors(self):
        rng = np.random.default_rng(33)
        ray_count, medium_size = 7, 3
        medium_columns = rng.normal(size=(ray_count, 3, medium_size))
        angle_columns = rng.normal(size=(ray_count, 3, 2))
        receiver_offset = rng.normal(size=(ray_count, 3))
        medium_prior = rng.normal(size=medium_size)
        angle_prior = rng.normal(size=(ray_count, 2))

        def residual(y, _):
            medium = y[:medium_size]
            angles = y[medium_size:].reshape(2, ray_count).T
            receiver = (receiver_offset + medium_columns @ medium
                        + jnp.einsum("nij,nj->ni", angle_columns, angles))
            return jnp.concatenate((receiver.ravel(), medium - medium_prior,
                                    ((angles - angle_prior) / jnp.array([2., 5.])).T.ravel()))

        y0 = jnp.zeros(medium_size + 2 * ray_count)
        tolerance = dict(rtol=1e-8, atol=1e-8)
        dense = optx.LevenbergMarquardt(**tolerance)
        block = BlockLevenbergMarquardt(
            **tolerance, descent=BlockDescent(medium_size), verbose=lambda **_: None,
        )
        # A capped first update exercises nonzero LM damping. The converged
        # update also checks the behavior after the trust region changes it.
        for max_steps in (2, 20):
            expected = optx.least_squares(residual, dense, y0, max_steps=max_steps, throw=False)
            actual = optx.least_squares(residual, block, y0, max_steps=max_steps, throw=False)
            self.assertEqual(actual.result, expected.result)
            np.testing.assert_allclose(actual.value, expected.value, rtol=1e-10, atol=1e-11)

    def test_parameterized_breit_tuve_evaluates_the_supplied_function(self):
        # One density parameter per height, smoothly evaluated through a custom
        # profile function; no special Chapman or FIRIC interpretation.
        geometry = dict(self.geometry, altitude_km=np.array([100.,200.,300.]))
        distance = np.deg2rad(1.)*R_E
        height = 200e3
        frequency = 4e6
        turn = frequency*height/np.sqrt(height**2+(distance/2)**2)
        factor = e**2/(4*np.pi**2*me*eps0)
        density = np.array([1e6,turn,7e6])**2/factor
        def profile(r, p):
            return jnp.interp(r[-1], jnp.array([100e3,200e3,300e3]), 10.**p)
        observed = 2*np.sqrt(height**2+(distance/2)**2)/c
        result = solve_tomography(geometry,[frequency],[observed],[70.],[0.],
            np.log10(density),density_func=profile,
            options=TomographyOptions(density_mode='parameterization',breit_tuve=True,
                                      fit_launch_angles=False,max_steps=3))
        np.testing.assert_allclose(result.data['predicted_arrival_time_s'], [observed], atol=1e-12)
        self.assertLess(result.data['final_cost'],1e-15)

    def test_grid_ray_movies_use_grid_parameters_and_the_same_cost(self):
        geometry = dict(self.geometry, altitude_km=np.array([0.,200.,400.]))
        initial = np.full((2,2,3), 8.)
        for dim in (2,3):
            result = solve_tomography(geometry,[5e6],[.0001],[45.],[0.],initial,
                options=TomographyOptions(density_mode='grid',background='NFNC',ray_dim=dim,
                    fit_launch_angles=False,n_steps=12,t_max_ms=.5,max_steps=1,
                    save_movie_frames=True,include_true_rays=True),true_density=10.**initial)
            self.assertEqual(result.data['medium_parameters'].shape,(12,))
            self.assertTrue(np.isfinite(result.data['final_cost']))
            self.assertAlmostEqual(result.frames['cost'][-1],result.data['final_cost'],places=8)
            self.assertIn('true_ray_position_m',result.frames)
            self.assertNotIn('parameters',result.frames)

    def test_validation(self):
        def solve(**kwargs):
            return solve_tomography(self.geometry,[5e6],[.0001],[45.],[0.],[1.],**kwargs)
        options = TomographyOptions(density_mode='parameterization', background='NFNC', max_steps=1)
        for value in ([0.], [-1.], [np.nan], [1.,2.]):
            with self.assertRaisesRegex(ValueError, 'parameter_scales'):
                solve(options=options, density_func=linear_density, parameter_scales=value)
        with self.assertRaisesRegex(ValueError, 'density_mode'):
            solve(options=TomographyOptions(density_mode='firic'))
        with self.assertRaisesRegex(ValueError, 'scalar density'):
            solve(options=options, density_func=lambda r,p: jnp.ones(2))
        with self.assertRaisesRegex(ValueError, 'parameter_names'):
            solve(options=options, density_func=linear_density, parameter_names=['a','b'])
        with self.assertRaisesRegex(ValueError, 'nonnegative'):
            solve(options=options, density_func=lambda r,p: -p[0])
        with self.assertRaisesRegex(ValueError, 'match the geometry grid'):
            solve(options=TomographyOptions(density_mode='grid'))

    def test_grid_mode_density_and_state_are_still_logarithmic(self):
        shape = (2,2,12)
        initial = jnp.full(np.prod(shape), 11.)
        density, split = make_parameterization(args=TomographyOptions(), expected_shape=shape,
            geometry=self.geometry, medium_parameter_count=initial.size, ray_count=1,
            initial_medium=initial, parameter_scales=jnp.full(initial.size, .5))
        physical, _, _ = split(jnp.concatenate([jnp.ones(initial.size), jnp.array([45.,0.])]))
        np.testing.assert_allclose(physical, 11.5)
        np.testing.assert_allclose(density(physical), 10.**11.5)
