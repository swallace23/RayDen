import unittest
from collections import namedtuple
from functools import partial
from unittest.mock import patch

import jax.numpy as jnp
import numpy as np
from scipy.optimize import brentq

from RayDen.rt import find_launch_solutions


Solution = namedtuple('Solution', 'ts ys')


def reflecting_tracer(f, h0, theta, phi, T, *, drift_deg=0., returns=True):
    """Analytic triangular ray with a frequency-dependent landing range."""
    t = jnp.linspace(0., T, 501)
    arrival = 0.004
    distance = (f / 1e6) * 10000. / jnp.tan(jnp.deg2rad(theta))
    bearing = jnp.deg2rad(phi + drift_deg)
    horizontal = distance * t / arrival
    z = jnp.where(t < arrival / 2, h0 + 1e7 * t,
                  (h0 + 1e7 * arrival / 2) * (arrival - t) / (arrival / 2))
    if not returns:
        z = h0 + 1e7 * t
    r = jnp.stack((horizontal * jnp.cos(bearing),
                   horizontal * jnp.sin(bearing), z), axis=1)
    return Solution(t, (r,))


class LaunchTests(unittest.TestCase):
    def test_planar_search_fixes_bearing_and_solves_elevation(self):
        def planar(f, h0, elevation, azimuth, T):
            solution = reflecting_tracer(f, h0, elevation, 0., T)
            return Solution(solution.ts, (solution.ys[0][:, [0, 2]],))
        for receiver in ([30000., 0., 0.], [0., 30000., 0.], [-18000., 24000., 0.]):
            results = find_launch_solutions(
                planar, [3e6, 3.1e6], receiver_r=receiver, dim=2,
                target_tolerance_m=1.,
            )
            for result in results:
                self.assertTrue(result['target_reached'])
                self.assertAlmostEqual(result['azimuth_deg'],
                    np.rad2deg(np.arctan2(receiver[1], receiver[0])), places=6)
                self.assertAlmostEqual(result['arrival_time_s'], .004, places=8)
            self.assertAlmostEqual(results[0]['elevation_deg'],45.,places=3)

    def test_angles_times_and_frequency_continuation(self):
        results = find_launch_solutions(
            reflecting_tracer, [3e6, 3.1e6], receiver_r=[30000., 0., 0.],
            target_tolerance_m=1.,
        )
        for frequency, result in zip([3e6, 3.1e6], results):
            self.assertTrue(result['target_reached'])
            self.assertAlmostEqual(result['elevation_deg'],
                                   np.rad2deg(np.arctan(frequency / 1e6 / 3)), places=3)
            self.assertAlmostEqual(result['arrival_time_s'], .004, places=8)
            self.assertLess(result['horizontal_miss_m'], 1.)
        self.assertEqual(results[1]['search_mode'], 'continuation')

    def test_corrects_cross_track_miss_and_nonzero_receiver_altitude(self):
        result = find_launch_solutions(
            partial(reflecting_tracer, drift_deg=5.), [3e6],
            receiver_r=[0., 30000., 5.], target_tolerance_m=1.,
        )[0]
        self.assertTrue(result['target_reached'])
        self.assertAlmostEqual(result['azimuth_deg'], 85., places=3)
        self.assertLess(result['arrival_time_s'], .004)

    def test_slope_continuation_reduces_root_searches_on_a_dense_grid(self):
        frequencies = np.linspace(3e6, 4e6, 100)
        counts = []
        for reuse_slope in (False, True):
            with patch('RayDen.rt.launch.brentq', wraps=brentq) as roots:
                results = find_launch_solutions(
                    reflecting_tracer, frequencies, receiver_r=[30000., 0., 0.],
                    target_tolerance_m=1., elevation_tolerance_deg=1e-6,
                    reuse_range_slope=reuse_slope,
                )
                counts.append(roots.call_count)
            # Recompute the landing independently from the *returned* angle.
            angles = np.deg2rad([r['elevation_deg'] for r in results])
            miss = np.abs(frequencies / 1e6 * 10000. / np.tan(angles) - 30000.)
            self.assertTrue(all(r['target_reached'] for r in results))
            self.assertLessEqual(miss.max(), 1.)
        self.assertLess(counts[1], counts[0])

    def test_no_ground_return_is_a_failed_measurement(self):
        result = find_launch_solutions(
            partial(reflecting_tracer, returns=False), [3e6],
            receiver_r=[30000., 0., 0.],
        )[0]
        self.assertFalse(result['target_reached'])
        self.assertTrue(np.isnan(result['arrival_time_s']))
        self.assertTrue(np.isinf(result['horizontal_miss_m']))

    def test_exact_root_at_upper_search_endpoint(self):
        result = find_launch_solutions(
            reflecting_tracer, [3e6], receiver_r=[30000., 0., 0.],
            elevation_range=(30., 45.), target_tolerance_m=1.,
        )[0]
        self.assertTrue(result['target_reached'])
        self.assertAlmostEqual(result['elevation_deg'], 45., places=3)

    def test_continuation_recovers_after_missing_frequency(self):
        def intermittent(f, h0, theta, phi, T):
            sol = reflecting_tracer(f, h0, theta, phi, T)
            positions = sol.ys[0]
            positions = positions.at[:, 2].set(jnp.where(
                f == 3.1e6, h0 + 1e7 * sol.ts, positions[:, 2]
            ))
            return Solution(sol.ts, (positions,))

        for reuse_slope in (False, True):
            results = find_launch_solutions(
                intermittent, [3e6, 3.1e6, 3.2e6, 3.3e6],
                receiver_r=[30000., 0., 0.], target_tolerance_m=1.,
                reuse_range_slope=reuse_slope,
            )
            self.assertEqual([r['target_reached'] for r in results],
                             [True, False, True, True])
            self.assertEqual(results[2]['search_mode'], 'continuation')
            self.assertEqual(results[3]['search_mode'], 'continuation')

    def test_unsorted_and_duplicate_frequencies(self):
        results = find_launch_solutions(
            reflecting_tracer, [3e6, 3e6, 2.9e6, 3.2e6],
            receiver_r=[30000., 0., 0.], target_tolerance_m=1.,
        )
        self.assertTrue(all(r['target_reached'] for r in results))

    def test_fine_fallback_when_discovery_misses_returns(self):
        from types import SimpleNamespace
        from diffrax import RESULTS

        def terminal(f, h0, theta, phi, T, receiver_altitude, *, discovery=False):
            distance = (f / 1e6) * 10000. / jnp.tan(jnp.deg2rad(theta))
            angle = jnp.deg2rad(phi)
            position = jnp.array([[distance * jnp.cos(angle),
                                   distance * jnp.sin(angle), receiver_altitude]])
            return SimpleNamespace(
                ts=jnp.array([.004]), ys=(position,),
                result=RESULTS.where(discovery, RESULTS.successful, RESULTS.event_occurred),
            )

        def trace(*args):
            raise AssertionError("terminal path should bypass trajectory tracing")
        trace.landing = terminal
        result = find_launch_solutions(
            trace, [3e6], receiver_r=[30000., 0., 0.], target_tolerance_m=1.,
        )[0]
        self.assertTrue(result['target_reached'])
        self.assertAlmostEqual(result['elevation_deg'], 45., places=3)

    def test_terminal_receiver_crossing_matches_trajectory(self):
        from RayDen.models.density import chap
        from RayDen.rt import make_nfnc_tracer, parameterization
        from diffrax import RESULTS
        trace = make_nfnc_tracer(
            parameterization(chap, (1e12, 300e3, 50e3)),
            dim=2, N_steps=2000, use_event=False,
        )
        receiver_altitude = 5000.
        terminal = trace.landing(3e6, 10000., 45., 0., .01, receiver_altitude)
        self.assertEqual(terminal.result, RESULTS.event_occurred)
        self.assertEqual(terminal.ys[0].shape, (1, 2))
        self.assertAlmostEqual(float(terminal.ys[0][0, -1]), receiver_altitude, places=4)
        self.assertLess(float(terminal.ts[0]), .01)
        full = trace(3e6, 10000., 45., 0., .01)
        positions = np.asarray(full.ys[0])
        heights = positions[:, -1]
        j = np.flatnonzero((heights[:-1] > receiver_altitude) &
                           (heights[1:] <= receiver_altitude))[0]
        fraction = (heights[j] - receiver_altitude) / (heights[j] - heights[j + 1])
        arrival = full.ts[j] + fraction * (full.ts[j + 1] - full.ts[j])
        self.assertAlmostEqual(float(terminal.ts[0]), float(arrival), places=7)
        escaped = trace.landing(20e6, 10000., 45., 0., .01, receiver_altitude)
        self.assertNotEqual(escaped.result, RESULTS.event_occurred)

    def test_rejects_invalid_inputs(self):
        for overrides in (
            {'frequencies_hz': [0.]}, {'receiver_r': [0., 0., 0.]},
            {'n_elevation': 1}, {'t_max': -1.},
            {'initial_solutions': []}, {'launch_alt_m': 0.},
        ):
            kwargs = dict(frequencies_hz=[3e6], receiver_r=[30000., 0., 0.])
            kwargs.update(overrides)
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                find_launch_solutions(reflecting_tracer, **kwargs)


if __name__ == '__main__':
    unittest.main()
