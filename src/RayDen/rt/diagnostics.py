"""Numerical checks for configured ray tracers."""
import numpy as np


def _trajectory(solution, duration, label):
    """Require a complete trajectory rather than silently dropping bad samples."""
    times = np.asarray(solution.ts, dtype=float)
    if not isinstance(solution.ys, (tuple, list)) or len(solution.ys) not in (2, 3):
        raise ValueError(f"{label} solution must save (positions, wavevectors)")
    positions, wavevectors = (np.asarray(value, dtype=float) for value in solution.ys[:2])
    if (times.ndim != 1 or len(times) < 2 or positions.ndim != 2
            or positions.shape[0] != len(times) or positions.shape[1] not in (1, 2, 3)
            or wavevectors.shape != positions.shape):
        raise ValueError(f"{label} solution must contain matching time, position, and wavevector samples")
    if (not np.isfinite(times).all() or not np.isfinite(positions).all()
            or not np.isfinite(wavevectors).all() or np.any(np.diff(times) <= 0)
            or not np.isclose(times[0], 0., rtol=0., atol=1e-14)
            or not np.isclose(times[-1], duration, rtol=1e-10, atol=1e-14)):
        raise ValueError(
            f"{label} trajectory must be finite and cover [0, t_max]. "
            "Configure the tracer with use_event=False and choose a finite ray segment."
        )
    return times, positions, wavevectors


def check_reciprocity(
    tracer, frequency_hz, *, launch_alt_m=10., elevation_deg=30., azimuth_deg=0.,
    t_max=5e-3, position_tolerance_m=1., wavevector_atol=1e-9, wavevector_rtol=1e-5,
):
    """Trace a ray, reverse its endpoint wavevector, and test path retracing.

    ``tracer`` is a configured RayDen tracer with signature
    ``trace(f, h0, theta, phi, T, *, initial_position=None,
    initial_wavevector=None)``. Both the bound factories and a model-bound
    ``make_tracer`` support this interface. Configure ``use_event=False``.
    Frequency is Hz, angles are degrees, lengths are meters, and time is seconds.

    The forward segment is traced over [0, t_max]. The reverse segment starts
    at its final position with **the entire final wavevector negated**, retaining
    its magnitude, in the same background and coordinate frame. No coordinates
    are translated and no material fields are reflected or changed. Reversal
    is not a specular ground reflection. To test a ground-returning ray, pass
    its arrival time as t_max; this function does not search for an arrival.

    Compare r_reverse(s) with r_forward(t_max-s), and k_reverse(s) with
    -k_forward(t_max-s). Reverse samples are linearly interpolated to the
    reversed forward sample times when needed. Position agreement uses the
    Euclidean error in meters; wavevector agreement uses
    ||error|| <= wavevector_atol + wavevector_rtol * ||expected_k|| (rad/m).
    "Identical" therefore means numerical agreement within these tolerances.
    This diagnoses reversibility of the configured ray equations, not a full
    electromagnetic amplitude/polarization reciprocity theorem.

    Returns a dict with passed, position_passed, wavevector_passed, per-sample
    errors, maximum errors, return_miss_m, comparison_time_s, aligned reverse
    and expected states, and both raw Diffrax solutions. A discrepancy returns
    passed=False; malformed/incomplete/nonfinite trajectories raise ValueError.
    """
    for name, value in (("frequency_hz", frequency_hz), ("t_max", t_max)):
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    for name, value in (("launch_alt_m", launch_alt_m), ("elevation_deg", elevation_deg),
                        ("azimuth_deg", azimuth_deg)):
        if not np.isfinite(value):
            raise ValueError(f"{name} must be finite")
    for name, value in (("position_tolerance_m", position_tolerance_m),
                        ("wavevector_atol", wavevector_atol),
                        ("wavevector_rtol", wavevector_rtol)):
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")

    forward = tracer(frequency_hz, launch_alt_m, elevation_deg, azimuth_deg, t_max)
    times, positions, wavevectors = _trajectory(forward, t_max, "Forward")
    if np.linalg.norm(wavevectors[-1]) == 0:
        raise ValueError("The endpoint wavevector must be nonzero for reversal")
    reverse = tracer(
        frequency_hz, launch_alt_m, elevation_deg, azimuth_deg, t_max,
        initial_position=positions[-1], initial_wavevector=-wavevectors[-1],
    )
    reverse_times, reverse_positions, reverse_wavevectors = _trajectory(reverse, t_max, "Reverse")
    if reverse_positions.shape[1] != positions.shape[1]:
        raise ValueError("Forward and reverse trajectories must have the same dimension")
    comparison_times = np.clip(t_max - times[::-1], 0., t_max)

    def align(values):
        return np.column_stack([
            np.interp(comparison_times, reverse_times, values[:, i])
            for i in range(values.shape[1])
        ])

    reverse_positions = align(reverse_positions)
    reverse_wavevectors = align(reverse_wavevectors)
    expected_positions = positions[::-1]
    expected_wavevectors = -wavevectors[::-1]
    position_error = np.linalg.norm(reverse_positions - expected_positions, axis=1)
    wavevector_error = np.linalg.norm(reverse_wavevectors - expected_wavevectors, axis=1)
    position_passed = bool(np.all(position_error <= position_tolerance_m))
    wavevector_passed = bool(np.all(
        wavevector_error <= wavevector_atol
        + wavevector_rtol * np.linalg.norm(expected_wavevectors, axis=1)
    ))
    return dict(
        passed=position_passed and wavevector_passed,
        position_passed=position_passed,
        wavevector_passed=wavevector_passed,
        max_position_error_m=float(np.max(position_error)),
        max_wavevector_error=float(np.max(wavevector_error)),
        return_miss_m=float(position_error[-1]),
        position_error_m=position_error,
        wavevector_error=wavevector_error,
        comparison_time_s=comparison_times,
        reverse_position_m=reverse_positions,
        expected_reverse_position_m=expected_positions,
        reverse_wavevector=reverse_wavevectors,
        expected_reverse_wavevector=expected_wavevectors,
        forward_solution=forward,
        reverse_solution=reverse,
    )
