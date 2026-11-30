import unittest
from functools import partial
import numpy as np
import jax.numpy as jnp
from RayDen.coordinates import receiver_position
from RayDen.models.density import chapman_linear
from RayDen.models.magnetic import B_dip_2d
from RayDen.models.collisions import coll_2d_exp
from RayDen.rt.dispersion import AHH
from RayDen.rt.tracing import make_model, make_tracer
from RayDen.tomography import TomographyOptions, solve_tomography
from RayDen.tomography.parameterizations import make_parameterization


class PlanarTomographyTests(unittest.TestCase):
    def test_matches_standalone_planar_tracer_and_grid_for_nfnc(self):
        geometry = dict(lon=np.array([0.,1.]),lat=np.array([40.,41.]),
            altitude_km=np.array([100.,250.,400.]),tx_lon=0.,tx_lat=40.,rx_lon=1.,rx_lat=41.)
        params = jnp.array([11., .02, 350., 5., np.log(40.), .01])
        receiver = np.asarray(receiver_position(0.,40.,1.,41.))
        bearing = receiver[:2] / np.linalg.norm(receiver[:2])
        for background in ('NFNC',):
            options = TomographyOptions(density_mode="parameterization",ray_dim=2,background=background,
                fit_launch_angles=False,n_steps=20,max_steps=1,t_max_ms=1.)
            result = solve_tomography(geometry,[3e6],[.0001],[45.],[12.],params,options=options,density_func=chapman_linear)
            model=make_model(chapman_linear,jnp.asarray(result.data['parameters']),
                B_dip_2d,(jnp.array([0.,1.]),),coll_2d_exp,(1e5,90e3,15e3,1.),AHH)
            trace=make_tracer(background,model,2,20,False)
            solution=trace(model,3e6,10.,45.,0.,.001)
            x,z=[np.interp(.0001,np.asarray(solution.ts),np.asarray(solution.ys[0])[:,i]) for i in (0,1)]
            expected=(np.array([x*bearing[0],x*bearing[1],z])-receiver)/5000.
            np.testing.assert_allclose(result.data['final_residual'][:3],expected,rtol=1e-9,atol=1e-10)
            self.assertEqual(result.optimizer.value.shape,(6,))
            density,_=make_parameterization(args=options,geometry=geometry,
                expected_shape=(2,2,3),medium_parameter_count=6,ray_count=1,density_func=chapman_linear)
            grid=density(params)
            for i,lon in enumerate(geometry['lon']):
                for j,lat in enumerate(geometry['lat']):
                    r=receiver_position(0.,40.,lon,lat)
                    s=jnp.dot(r[:2],jnp.asarray(bearing))
                    for k,h in enumerate(geometry['altitude_km']):
                        np.testing.assert_allclose(grid[i,j,k],chapman_linear(jnp.array([s,h*1000]),params),rtol=1e-12)
            self.assertEqual(len(result.data['parameter_names']), 6)

    def test_planar_rejects_wfwc(self):
        with self.assertRaisesRegex(ValueError, 'WFWC requires ray_dim=3'):
            solve_tomography(dict(lon=[0,1],lat=[0,1],altitude_km=[100,200]),
                [3e6],[.001],[45.],[0.],np.ones(3),
                options=TomographyOptions(density_mode="parameterization",ray_dim=2,fit_launch_angles=False))

    def test_planar_checks_supplied_function_parameter_shape(self):
        with self.assertRaisesRegex(ValueError,'6 parameters'):

            solve_tomography(dict(lon=[0,1],lat=[0,1],altitude_km=[100,200]),
                [3e6],[.001],[45.],[0.],np.ones(9),density_func=chapman_linear,
                options=TomographyOptions(density_mode="parameterization",ray_dim=2,background="NFNC",fit_launch_angles=False))
