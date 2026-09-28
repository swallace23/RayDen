import unittest

import jax
import jax.numpy as jnp
import numpy as np

from RayDen.tomography import TomographyOptions, solve_tomography
from RayDen.tomography.parameterizations import make_parameterization
from RayDen.tomography._physics import C_M_S, E_CHARGE_C, ELECTRON_MASS_KG, EPSILON_0_F_M
from RayDen.constants import R_E


class TomographyTests(unittest.TestCase):
    def setUp(self):
        self.geometry = dict(
            lon=np.array([0., 1.]), lat=np.array([40., 41.]),
            altitude_km=np.array([100., 200., 300.]),
            tx_lon=0., tx_lat=40., rx_lon=1., rx_lat=40.,
        )

    def test_chapman_grid_and_derivative(self):
        density, split = make_parameterization(
            args=TomographyOptions(chapman=True), expected_shape=(2, 2, 3),
            geometry=self.geometry, medium_parameter_count=3, ray_count=1,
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
        factor = E_CHARGE_C**2 / (4*np.pi**2*ELECTRON_MASS_KG*EPSILON_0_F_M)
        profile = np.array([1e6, turning_frequency, 7e6])**2 / factor
        initial = np.log10(np.broadcast_to(profile, (2,2,3)))
        observed = 2*np.sqrt(height**2 + (distance/2)**2) / C_M_S
        result = solve_tomography(
            self.geometry, [frequency], [observed], [70.], [45.], initial,
            options=TomographyOptions(breit_tuve=True, max_steps=3),
        )
        np.testing.assert_allclose(result.data["predicted_arrival_time_s"], [observed], atol=1e-12)
        np.testing.assert_allclose(result.data["density"], 10**initial, rtol=1e-9)
        self.assertLess(result.data["final_cost"], 1e-15)
        self.assertIsNone(result.frames)

    def test_invalid_parameter_count(self):
        with self.assertRaisesRegex(ValueError, "3 or 9"):
            solve_tomography(
                self.geometry, [4e6], [.001], [70.], [45.], [11., 200.],
                options=TomographyOptions(chapman=True),
            )


if __name__ == "__main__":
    unittest.main()
