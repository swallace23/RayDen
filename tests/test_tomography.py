import unittest
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from RayDen.tomography import TomographyOptions, solve_tomography
from RayDen.tomography.parameterizations import make_parameterization
from RayDen.constants import c, e, me, eps0, R_E
from RayDen.rt import tracing
from RayDen.models.density import chap, tomography_chapman_density


def log_chapman(r, p):
    return chap(r, (10.**p[0], p[1]*1e3, jnp.exp(p[2])*1e3))



class TomographyTests(unittest.TestCase):
    def setUp(self):
        self.geometry = dict(
            lon=np.array([0., 1.]), lat=np.array([40., 41.]),
            altitude_km=np.array([100., 200., 300.]),
            tx_lon=0., tx_lat=40., rx_lon=1., rx_lat=40.,
        )

    def test_chapman_grid_and_derivative(self):
        density, split = make_parameterization(
            args=TomographyOptions(density_mode="parameterization"), expected_shape=(2, 2, 3),
            geometry=self.geometry, medium_parameter_count=3, ray_count=1,
            density_func=log_chapman,
        )
        params = jnp.array([11., 200., np.log(40.)])
        z = (self.geometry["altitude_km"] - 200.) / 40.
        expected = np.broadcast_to(1e11 * np.exp(.5 * (1-z-np.exp(-z))), (2,2,3))
        np.testing.assert_allclose(density(params), expected, rtol=1e-12)
        derivative = jax.jacfwd(density)(params)
        np.testing.assert_allclose(derivative[..., 0], expected*np.log(10.), rtol=1e-12)
        medium, elevation, azimuth = split(jnp.concatenate([params, jnp.array([70., 45.])]))
        np.testing.assert_array_equal(medium, params)
        np.testing.assert_array_equal(elevation, [70.])
        np.testing.assert_array_equal(azimuth, [45.])

    def test_breit_tuve_recovers_exact_synthetic_observation(self):
        distance = np.deg2rad(1.) * R_E * np.cos(np.deg2rad(40.))
        height = 200e3
        frequency = 4e6
        turning_frequency = frequency * height / np.sqrt(height**2 + (distance/2)**2)
        factor = e**2 / (4*np.pi**2*me*eps0)
        profile = np.array([1e6, turning_frequency, 7e6])**2 / factor
        initial = np.log10(np.broadcast_to(profile, (2,2,3)))
        observed = 2*np.sqrt(height**2 + (distance/2)**2) / c
        messages = []
        result = solve_tomography(
            self.geometry, [frequency], [observed], [70.], [45.], initial,
            options=TomographyOptions(breit_tuve=True, max_steps=3),
            logger=messages.append,
        )
        np.testing.assert_allclose(result.data["predicted_arrival_time_s"], [observed], atol=1e-12)
        np.testing.assert_allclose(result.data["density"], 10**initial, rtol=1e-9)
        self.assertLess(result.data["final_cost"], 1e-15)
        self.assertIsNone(result.frames)
        steps = [message for message in messages if message.startswith("Optimistix LM step ")]
        self.assertEqual(len(steps), int(result.optimizer.stats["num_steps"]))
        self.assertGreater(len(steps), 0)
        for index, message in enumerate(steps, start=1):
            self.assertIn(f"step {index}/3:", message)
            self.assertIn("trial_cost=", message)
            self.assertIn("step_size=", message)
            self.assertIn("step_time=", message)
            self.assertIn("accepted=", message)
            if "accepted=True" in message:
                self.assertIn("state_ratio=", message)
                self.assertIn("residual_ratio=", message)
            else:
                self.assertIn("not checked", message)
        self.assertTrue(any(message.startswith("Optimistix LM finished:") for message in messages))

    def test_invalid_parameter_count(self):
        with self.assertRaisesRegex(ValueError, "density_func"):
            solve_tomography(
                self.geometry, [4e6], [.001], [70.], [45.], [11., 200.],
                options=TomographyOptions(density_mode="parameterization"),
            )

    def test_nfnc_inversion_uses_density_only_tracer(self):
        with patch("RayDen.tomography.forward.at.make_tracer",
                   wraps=tracing.make_tracer) as make_tracer:
            result = solve_tomography(
                self.geometry, [3e6], [.0001], [45.], [0.],
                [11., 200., np.log(40.)],
                options=TomographyOptions(
                    density_mode="parameterization", background="NFNC", n_steps=20,
                    max_steps=1, t_max_ms=1., fit_launch_angles=False,
                ),
                density_func=log_chapman,
                initial_elevations=[20.], initial_azimuths=[30.],
            )
        self.assertEqual(make_tracer.call_args.args[0], "NFNC")
        self.assertIsNone(make_tracer.call_args.args[1]["mag_func"])
        self.assertIsNone(make_tracer.call_args.args[1]["coll_func"])
        self.assertIs(make_tracer.call_args.args[1]["dens_func"], log_chapman)
        self.assertTrue(np.isfinite(result.data["final_cost"]))
        self.assertEqual(result.optimizer.value.shape, (3,))
        np.testing.assert_array_equal(result.data["elevation_deg"], [45.])
        np.testing.assert_array_equal(result.data["azimuth_deg"], [0.])
        self.assertEqual(result.data["final_residual"].shape, (6,))
        self.assertFalse(result.data["fit_launch_angles"])

    def test_analytic_chapman_matches_direct_profile_outside_grid(self):
        parameters = jnp.array([11., 200., np.log(40.)])
        point = jnp.array([1234., 5678., 450e3])
        args = ((0., 0., 0.), parameters, 0., 0.)
        np.testing.assert_allclose(
            tomography_chapman_density(point, args),
            chap(point, (1e11, 200e3, 40e3)), rtol=1e-12,
        )
        derivative = jax.grad(lambda p: tomography_chapman_density(
            point, (args[0], p, 0., 0.)))(parameters)
        self.assertTrue(np.all(np.isfinite(derivative)))

    def test_analytic_gradient_chapman_matches_grid_nodes(self):
        parameters = jnp.array([11., .02, -.03, 200., 5., -3., np.log(40.), .01, -.01])
        density, _ = make_parameterization(
            args=TomographyOptions(density_mode="parameterization"), expected_shape=(2, 2, 3),
            geometry=self.geometry, medium_parameter_count=9, ray_count=1,
            density_func=lambda r, p: tomography_chapman_density(r, (
                (jnp.deg2rad(40.), 0., 0.), p, jnp.deg2rad(.5), jnp.deg2rad(40.5))),
        )
        from RayDen.coordinates import receiver_position
        origin = (jnp.deg2rad(40.), 0., 0.)
        for i, lon in enumerate(self.geometry['lon']):
            for j, lat in enumerate(self.geometry['lat']):
                for k, altitude in enumerate(self.geometry['altitude_km']):
                    point = receiver_position(0., 40., lon, lat, rx_alt_m=altitude * 1e3)
                    value = tomography_chapman_density(point, (
                        origin, parameters, jnp.deg2rad(.5), jnp.deg2rad(40.5),
                    ))
                    np.testing.assert_allclose(value, density(parameters)[i, j, k], rtol=1e-12)

    def test_invalid_background(self):
        with self.assertRaisesRegex(ValueError, "background"):
            solve_tomography(
                self.geometry, [3e6], [.001], [45.], [0.],
                [11., 200., np.log(40.)],
                options=TomographyOptions(density_mode="parameterization", background="invalid"),
            )


if __name__ == "__main__":
    unittest.main()
