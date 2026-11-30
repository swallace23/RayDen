import unittest
from unittest.mock import patch
import jax
import jax.numpy as jnp
import numpy as np

from RayDen.coordinates import receiver_position
from RayDen.models.density import chapman_linear, tomography_chapman_density
from RayDen.tomography import TomographyOptions, solve_tomography
from RayDen.tomography.parameterizations import make_parameterization
from RayDen.rt.tracing import make_model, make_tracer
from RayDen.rt.dispersion import AHH
from RayDen.models.magnetic import B_dip_2d, B_dip_3d
from RayDen.models.collisions import coll_3d_exp


class LinearChapmanTests(unittest.TestCase):
    def test_grid_matches_analytic_and_gradients(self):
        geometry = dict(lon=np.array([0., 1.]), lat=np.array([40., 41.]),
                        altitude_km=np.array([150., 250., 350.]),tx_lon=0.,tx_lat=40.,rx_lon=1.,rx_lat=40.)
        for parameters in ([11., .02, 250., 5., np.log(40.), .01],
                           [11., .02, -.03, 250., 5., -3., np.log(40.), .01, -.01]):
            parameters = jnp.array(parameters)
            options = TomographyOptions(density_mode="parameterization")
            density, _ = make_parameterization(
                args=options, geometry=geometry, expected_shape=(2,2,3),
                medium_parameter_count=len(parameters), ray_count=1,
                density_func=lambda r, p: tomography_chapman_density(r, (
                    (jnp.deg2rad(40.), 0., 0.), p, jnp.deg2rad(.5), jnp.deg2rad(40.5))))
            grid = density(parameters)
            for i, lon in enumerate(geometry['lon']):
                for j, lat in enumerate(geometry['lat']):
                    for k, h in enumerate(geometry['altitude_km']):
                        r = receiver_position(0., 40., lon, lat, rx_alt_m=h*1000)
                        args = ((jnp.deg2rad(40.), 0., 0.), parameters,
                                jnp.deg2rad(.5), jnp.deg2rad(40.5))
                        np.testing.assert_allclose(tomography_chapman_density(r,args),
                                                   grid[i,j,k], rtol=1e-12)
            derivative = jax.jacfwd(density)(parameters)
            self.assertTrue(np.all(np.isfinite(derivative)))
            self.assertTrue(np.all(np.any(np.abs(derivative) > 0., axis=(0,1,2))))

    def test_direct_tracing_both_dimensions_and_backgrounds(self):
        for dim in (2, 3):
            p = jnp.array([11., .02, 250., 5., np.log(40.), .01] if dim == 2 else
                          [11., .02, -.03, 250., 5., -3., np.log(40.), .01, -.01])
            for background in (('NFNC',) if dim == 2 else ('NFNC', 'WFWC')):
                model = make_model(chapman_linear, p,
                    B_dip_2d if dim == 2 else B_dip_3d,
                    (jnp.array([0., 1.]) if dim == 2 else jnp.array([0.,0.,1.]),),
                    coll_3d_exp, (1e5,90e3,15e3,1.), AHH)
                trace = make_tracer(background, model, dim, 20, False)
                sol = trace(model, 3e6, 10., 45., 0., 1e-4)
                self.assertEqual(sol.ys[0].shape, (20, dim))
                self.assertTrue(np.all(np.isfinite(sol.ys[0])))

    def test_fitter_accepts_and_updates_all_gradient_parameters(self):
        geometry = dict(lon=np.array([0.,1.]),lat=np.array([40.,41.]),
            altitude_km=np.array([100.,200.,300.]),tx_lon=0.,tx_lat=40.,rx_lon=1.,rx_lat=40.)
        for count in (6, 9):
            truth = jnp.array([11.,.02,250.,5.,np.log(40.),.01] if count == 6 else
                [11.,.02,-.03,250.,5.,-3.,np.log(40.),.01,-.01])
            def build_forward(**kwargs):
                def residual(state):
                    medium, _, _ = kwargs['split_state'](state)
                    return jnp.pad(medium - truth, (0, 9 - count))
                return None,None,None,None,None,None,residual
            for background in ('NFNC','WFWC'):
                with patch('RayDen.tomography.inversion.make_forward_model', side_effect=build_forward):
                    result=solve_tomography(geometry,[3e6,4e6,5e6],[.001]*3,[45.]*3,[0.]*3,
                        np.asarray(truth)+.1,
                        density_func=lambda r, p: tomography_chapman_density(r, (
                            (jnp.deg2rad(40.), 0., 0.), p, jnp.deg2rad(.5), jnp.deg2rad(40.5))),
                        options=TomographyOptions(density_mode="parameterization",
                        background=background,fit_launch_angles=False,regularization_weight=0.,max_steps=20))
                np.testing.assert_allclose(result.data['parameters'],truth,atol=1e-5)
                self.assertEqual(len(result.data['parameter_names']),count)
