"""Receiver-targeted launch search ported from haystack_26X/ionosonde."""

import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import brentq
from diffrax import RESULTS


def find_launch_solutions(
    tracer,
    frequencies_hz,
    *,
    receiver_r,
    dim=3,
    launch_alt_m=10.0,
    t_max=10e-3,
    elevation_range=(3.0, 85.0),
    n_elevation=32,
    azimuth_span=15.0,
    top_k=4,
    target_tolerance_m=1e3,
    elevation_tolerance_deg=1e-3,
    max_azimuth_corrections=3,
    local_elevation_span=5.0,
    n_local_elevation=41,
    initial_solutions=None,
    progress_callback=None,
    reuse_range_slope=False,
):
    """Find launch angles and propagation times for a fixed background.

    Parameters
    ----------
    tracer : callable
        Configured, JAX-compatible 2-D or 3-D tracer with signature
        ``tracer(f, h0, theta, phi, T)``. Bind the model returned by
        ``make_model`` to ``make_tracer`` using ``functools.partial``.
        Factory tracers from ``make_nfnc_tracer`` / ``make_wfwc_tracer``
        automatically use terminal receiver crossings and cheaper discovery rays.
        Custom tracers should use ``use_event=False`` for fixed sample times.
        Return a Diffrax-like solution with ``ts`` and ``ys[0]`` containing
        times in seconds and Cartesian positions in meters, respectively.
        Sampling resolution is set when constructing the tracer.
    frequencies_hz : array_like, shape (N,)
        Positive launch frequencies in Hz. Search proceeds in input order;
        neighboring frequencies reuse successful solutions, including across
        missing returns. All requested frequencies are searched; failures never
        terminate the frequency scan.
    receiver_r : array_like, shape (3,)
        Receiver position [east, north, altitude] in meters in the tracer's
        local coordinates. The transmitter launches at [0, 0, launch_alt_m].
        Horizontal receiver range must be nonzero.
    dim : int, optional
        Tracer dimension, 2 or 3 (default). In 2-D, positions are [s, z],
        with positive s along the transmitter-receiver bearing. Only elevation
        is solved; returned azimuth is the straight-line geographic bearing.
        The model must describe that plane; geographic slopes are not rotated
        automatically. Azimuth search/correction settings are ignored.
    launch_alt_m : float, optional
        Launch altitude in meters, strictly above receiver altitude.
    t_max : float, optional
        Maximum propagation time in seconds.
    elevation_range : tuple of float, optional
        Minimum and maximum launch elevation in degrees above horizontal.
    n_elevation : int, optional
        Maximum discovery grid size and full-resolution fallback size (at
        least two). Discovery starts with up to seven elevations and expands
        when no usable full-resolution bracket is found.
    azimuth_span : float, optional
        Allowed deviation in degrees from the direct receiver bearing.
        Azimuth is measured from east toward north, not from north.
    top_k : int, optional
        Maximum number of elevation candidates refined per sweep.
    target_tolerance_m : float, optional
        Maximum horizontal landing miss in meters for a successful result.
    elevation_tolerance_deg : float, optional
        Absolute elevation tolerance in degrees for Brent's root solver.
    max_azimuth_corrections : int, optional
        Maximum bearing corrections during each local refinement.
    local_elevation_span : float, optional
        Half-width of the local elevation search in degrees.
    n_local_elevation : int, optional
        Number of points in each local elevation sweep (at least two).
    initial_solutions : sequence of dict, optional
        One seed per frequency, with elevation_deg, azimuth_deg, and
        arrival_time_s, such as results from a nearby background.
    progress_callback : callable, optional
        Called as ``callback(index, frequency_hz, result)`` after each search.
    reuse_range_slope : bool, optional
        Use nearby traced elevations to estimate the local range derivative
        for frequency continuation. Every proposed angle is checked by tracing.

    Returns
    -------
    results : list of dict
        One result per input frequency, containing frequency_hz,
        elevation_deg, azimuth_deg, arrival_time_s, target_reached,
        horizontal_miss_m, total_miss_m, scaled_residual,
        hit_search_boundary, search_mode, coarse_min_scaled_distance,
        and search_seconds. Check target_reached before using a result:
        failed searches return the best available miss, or NaN angles/time
        and infinite miss if no descending crossing was found.
        scaled_residual and coarse_min_scaled_distance are range errors
        normalized by the horizontal receiver range.

    Notes
    -----
    Uses the first descending crossing of receiver altitude. Elevation is
    solved from along-track landing range with Brent's method, then azimuth
    is corrected from cross-track miss. No derivative through the tracer
    is required. Multiple branches may exist; this search returns one
    candidate and does not guarantee a solution at every frequency.
    Increase tracer sampling resolution to verify arrival-time accuracy.
    """
    if dim not in (2, 3):
        raise ValueError("dim must be 2 or 3")
    frequencies_hz = np.asarray(frequencies_hz, dtype=float)
    receiver_r = np.asarray(receiver_r, dtype=float)
    if frequencies_hz.ndim != 1 or frequencies_hz.size == 0 or not np.all(
        np.isfinite(frequencies_hz) & (frequencies_hz > 0)
    ):
        raise ValueError("frequencies_hz must be a nonempty finite positive 1-D array")
    if receiver_r.shape != (3,) or not np.all(np.isfinite(receiver_r)):
        raise ValueError("receiver_r must be a finite position of shape (3,)")
    receiver_range = float(np.linalg.norm(receiver_r[:2]))
    if receiver_range <= 0:
        raise ValueError("receiver_r must have nonzero horizontal range")
    if not np.isfinite(launch_alt_m) or launch_alt_m <= receiver_r[2]:
        raise ValueError("launch_alt_m must be above receiver altitude")
    for name, value in (
        ("t_max", t_max), ("target_tolerance_m", target_tolerance_m),
        ("elevation_tolerance_deg", elevation_tolerance_deg),
        ("local_elevation_span", local_elevation_span),
    ):
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if not np.isfinite(azimuth_span) or not 0 <= azimuth_span <= 180:
        raise ValueError("azimuth_span must be between 0 and 180 degrees")
    for name, value, minimum in (
        ("n_elevation", n_elevation, 2), ("top_k", top_k, 1),
        ("n_local_elevation", n_local_elevation, 2),
        ("max_azimuth_corrections", max_azimuth_corrections, 0),
    ):
        if not isinstance(value, (int, np.integer)) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    elevation_range = np.asarray(elevation_range, dtype=float)
    if elevation_range.shape != (2,) or not np.all(np.isfinite(elevation_range)) or not (
        0 < elevation_range[0] < elevation_range[1] < 90
    ):
        raise ValueError("elevation_range must satisfy 0 < min < max < 90")
    if initial_solutions is not None and len(initial_solutions) != len(frequencies_hz):
        raise ValueError("initial_solutions must have one entry per frequency")

    elev_min, elev_max = elevation_range
    geometric_azimuth = float(np.rad2deg(np.arctan2(receiver_r[1], receiver_r[0])))
    horizontal_scale_m = receiver_range
    t_min = 0.0
    receiver_jax = jnp.asarray(receiver_r)
    bearing = receiver_jax[:2] / receiver_range

    terminal_tracer = getattr(tracer, "landing", None)

    def landing_one(frequency_hz, elevation, azimuth, discovery=False):
        if terminal_tracer is not None:
            sol = terminal_tracer(
                frequency_hz, launch_alt_m, elevation, azimuth, t_max,
                float(receiver_r[2]), discovery=discovery,
            )
            position = sol.ys[0][0]
            horizontal = (position[:2] if dim == 3 else position[0] * bearing)
            valid = (sol.result == RESULTS.event_occurred) & jnp.all(jnp.isfinite(position))
            along = jnp.dot(horizontal, bearing) - receiver_range
            cross = horizontal[0] * bearing[1] - horizontal[1] * bearing[0]
            return (valid, jnp.where(valid, along, jnp.nan),
                    jnp.where(valid, cross, jnp.nan),
                    jnp.where(valid, sol.ts[0], jnp.nan))
        sol = tracer(frequency_hz, launch_alt_m, elevation, azimuth, t_max)
        positions = sol.ys[0]
        if positions.ndim != 2 or positions.shape[1] != dim or positions.shape[0] < 2:
            raise ValueError(f"tracer must return at least two {dim}-D position samples")
        if dim == 2:
            positions = jnp.stack((positions[:, 0] * bearing[0],
                                   positions[:, 0] * bearing[1], positions[:, 1]), axis=1)
        if sol.ts.ndim != 1 or sol.ts.shape[0] != positions.shape[0]:
            raise ValueError("tracer times must match its position samples")
        altitude = positions[:, 2]
        crossed = (
            jnp.isfinite(sol.ts[:-1]) & jnp.isfinite(sol.ts[1:])
            & jnp.all(jnp.isfinite(positions[:-1]), axis=1)
            & jnp.all(jnp.isfinite(positions[1:]), axis=1)
            & (altitude[:-1] > receiver_jax[2])
            & (altitude[1:] <= receiver_jax[2])
        )
        valid = jnp.any(crossed)
        index = jnp.argmax(crossed)
        z0, z1 = altitude[index], altitude[index + 1]
        fraction = (z0 - receiver_jax[2]) / jnp.where(z0 == z1, 1., z0 - z1)
        landing = positions[index] + fraction * (positions[index + 1] - positions[index])
        arrival = sol.ts[index] + fraction * (sol.ts[index + 1] - sol.ts[index])
        along = jnp.dot(landing[:2], bearing) - receiver_range
        cross = landing[0] * bearing[1] - landing[1] * bearing[0]
        return (
            valid, jnp.where(valid, along, jnp.nan),
            jnp.where(valid, cross, jnp.nan), jnp.where(valid, arrival, jnp.nan),
        )

    landing_single = jax.jit(landing_one)
    landing_batch = jax.jit(jax.vmap(landing_one, in_axes=(None, 0, None)))
    discovery_batch = jax.jit(jax.vmap(
        lambda f, angle, azimuth: landing_one(f, angle, azimuth, discovery=True),
        in_axes=(None, 0, None),
    ))
    elevations = jnp.linspace(elev_min, elev_max, n_elevation)

    # Cache compact landing results, never full trajectories. Reset per frequency.
    landing_cache = {}

    def landing_cached(frequency_hz, elevation, azimuth):
        key = (float(elevation), float(azimuth))
        if key not in landing_cache:
            landing_cache[key] = np.asarray(
                landing_single(jnp.asarray(frequency_hz, dtype=float),
                               jnp.asarray(elevation, dtype=float),
                               jnp.asarray(azimuth, dtype=float), jnp.asarray(False)), dtype=float
            )
        return landing_cache[key]

    def evaluate(frequency_hz, elevation, azimuth):
        sample = landing_cached(frequency_hz, elevation, azimuth)
        valid = bool(sample[0])
        values = sample[1:]
        if not valid or not np.all(np.isfinite(values)):
            return None
        horizontal_miss = float(np.hypot(values[0], values[1]))
        return {
            "target_reached": horizontal_miss <= target_tolerance_m,
            "elevation_deg": float(elevation),
            "azimuth_deg": float(azimuth),
            "arrival_time_s": float(values[2]),
            "horizontal_miss_m": horizontal_miss,
            "total_miss_m": horizontal_miss,
            "scaled_residual": horizontal_miss / horizontal_scale_m,
            "hit_search_boundary": bool(
                elevation <= elev_min + 0.05
                or elevation >= elev_max - 0.05
                or abs(azimuth - geometric_azimuth)
                >= azimuth_span - 0.05
                or values[2] <= t_min * 1.05
                or values[2] >= t_max * 0.999
            ),
            "_range_error_m": float(values[0]),
            "_cross_error_m": float(values[1]),
        }

    def elevation_candidates(
        frequency_hz,
        azimuth,
        preferred_elevation=None,
        elevation_grid=None,
    ):
        if elevation_grid is None:
            # Nested grids reuse discovery samples and retain the original dense
            # full-resolution fallback when cheap rays miss a narrow branch.
            samples = {}
            counts = sorted(set([min(7, n_elevation), min(13, n_elevation), n_elevation]))
            for count in counts:
                grid = np.linspace(elev_min, elev_max, count)
                missing = [angle for angle in grid if float(angle) not in samples]
                if missing:
                    if terminal_tracer is not None:
                        # Discovery and validation share one scalar executable;
                        # only their integration step sizes differ at runtime.
                        batch = np.asarray([
                            landing_single(jnp.asarray(frequency_hz, dtype=float),
                                           jnp.asarray(angle, dtype=float),
                                           jnp.asarray(azimuth, dtype=float), jnp.asarray(True))
                            for angle in missing
                        ], dtype=float)
                    else:
                        batch = np.asarray(discovery_batch(
                            frequency_hz, jnp.asarray(missing), azimuth
                        ), dtype=float).T
                    samples.update((float(angle), value) for angle, value in zip(missing, batch))
                angles = sorted(samples)
                values = np.asarray([samples[angle] for angle in angles])
                valid = values[:, 0].astype(bool) & np.isfinite(values[:, 1])
                promising = set()
                for i in range(len(angles) - 1):
                    if valid[i] and valid[i + 1] and values[i, 1] * values[i + 1, 1] <= 0:
                        promising.update((angles[i], angles[i + 1]))
                if promising:
                    roots, coarse_min = elevation_candidates(
                        frequency_hz, azimuth, preferred_elevation,
                        jnp.asarray(sorted(promising)),
                    )
                    # Only accept roots after validation with fine integrations.
                    if roots and any(
                        (sample := landing_cached(frequency_hz, root, azimuth))[0]
                        and abs(sample[1]) <= target_tolerance_m for root in roots
                    ):
                        return roots, coarse_min
            elevation_grid = elevations
        elevation_grid_np = np.asarray(elevation_grid)
        if terminal_tracer is not None:
            # Small fine brackets share the scalar executable used by Brent.
            # Each ray can terminate independently, including beside escapes.
            values = np.asarray([
                landing_cached(frequency_hz, angle, azimuth)
                for angle in elevation_grid_np
            ])
            valid, range_errors, cross_errors, landing_times = values.T
            valid = valid.astype(bool)
        else:
            valid, range_errors, cross_errors, landing_times = landing_batch(
                frequency_hz, elevation_grid, azimuth
            )
        valid = np.asarray(valid)
        range_errors = np.asarray(range_errors)
        landing_times = np.asarray(landing_times)
        cross_errors = np.asarray(cross_errors)
        for angle, ok, along, cross, arrival in zip(
            elevation_grid_np, valid, range_errors, cross_errors, landing_times
        ):
            landing_cache[(float(angle), float(azimuth))] = np.array(
                [ok, along, cross, arrival], dtype=float
            )
        finite = valid & np.isfinite(range_errors) & np.isfinite(landing_times)
        coarse_min = (
            float(np.min(np.abs(range_errors[finite])) / horizontal_scale_m)
            if np.any(finite) else np.nan
        )
        acceptable = finite & (np.hypot(range_errors, cross_errors) <= target_tolerance_m)
        if np.any(acceptable):
            indices = np.flatnonzero(acceptable)
            best_index = indices[np.argmin(np.hypot(
                range_errors[indices], cross_errors[indices]
            ))]
            return [float(elevation_grid_np[best_index])], coarse_min
        brackets = []
        for left in range(len(elevation_grid_np) - 1):
            right = left + 1
            if finite[left] and finite[right] and (
                range_errors[left] == 0.0
                or range_errors[left] * range_errors[right] < 0.0
            ):
                midpoint = 0.5 * (
                    elevation_grid_np[left] + elevation_grid_np[right]
                )
                priority = (
                    abs(midpoint - preferred_elevation)
                    if preferred_elevation is not None else left
                )
                brackets.append((priority, left, right))
        brackets.sort()

        exact = np.flatnonzero(finite & (range_errors == 0.0))
        if preferred_elevation is not None:
            exact = sorted(exact, key=lambda i: abs(elevation_grid_np[i] - preferred_elevation))
        roots = [float(elevation_grid_np[i]) for i in exact[:top_k]]
        for _, left, right in brackets:
            if len(roots) >= top_k:
                break
            if range_errors[left] == 0.0:
                continue

            def range_error(elevation):
                return float(np.asarray(
                    landing_cached(frequency_hz, elevation, azimuth)[1]
                ))

            try:
                root = brentq(
                    range_error,
                    float(elevation_grid_np[left]),
                    float(elevation_grid_np[right]),
                    xtol=elevation_tolerance_deg,
                    maxiter=50,
                )
            except (ValueError, RuntimeError):
                # Opposite-signed finite endpoints do not guarantee a real
                # root: between them the ray can switch propagation branch,
                # penetrate the ionosphere, or fail to return before t_max.
                # Brent then encounters NaN. Reject that discontinuous
                # bracket; the nearest valid coarse rays below provide the
                # safe fallback candidates.
                continue
            roots.append(root)
            if len(roots) >= top_k:
                break
        if not roots and np.any(finite):
            ranked = np.flatnonzero(finite)[
                np.argsort(np.abs(range_errors[finite]))
            ][:top_k]
            roots = [float(elevation_grid_np[index]) for index in ranked]
        return roots, coarse_min

    receiver_range = float(np.linalg.norm(np.asarray(receiver_r[:2])))

    def local_elevation_grid(center):
        lower = max(elev_min, float(center) - local_elevation_span)
        upper = min(elev_max, float(center) + local_elevation_span)
        return jnp.linspace(lower, upper, n_local_elevation)

    range_slope = None  # metres per degree on the last successful branch
    local_radius = min(0.5, local_elevation_span)

    def corrected_elevation(hit):
        if range_slope is not None:
            offset = -hit["_range_error_m"] / range_slope
            angle = hit["elevation_deg"] + offset
            if abs(offset) <= local_radius and elev_min <= angle <= elev_max:
                return angle
        return hit["elevation_deg"]

    def forward_refine(frequency_hz, elevation, azimuth):
        if dim == 2:
            azimuth = geometric_azimuth
        current = evaluate(frequency_hz, elevation, azimuth)
        best = current
        if best is not None and best["target_reached"]:
            return best
        if reuse_range_slope and current is not None:
            angle = corrected_elevation(current)
            if angle != elevation:
                trial = evaluate(frequency_hz, angle, azimuth)
                if trial is not None and trial["target_reached"]:
                    return trial
        # First lock onto the nearby elevation branch. After each azimuth
        # correction, repeat a fine local range solve instead of returning to
        # the sparse global grid. This retains narrow reflection branches.
        for correction_index in range(max_azimuth_corrections + 1):
            # Try a small bracket before paying for the dense branch search.
            lower = max(elev_min, elevation - local_radius)
            upper = min(elev_max, elevation + local_radius)
            small_grid = jnp.asarray([lower, elevation, upper])
            roots, _ = elevation_candidates(
                frequency_hz, azimuth, preferred_elevation=elevation,
                elevation_grid=small_grid,
            )
            candidates = [evaluate(frequency_hz, root, azimuth) for root in roots]
            candidates = [item for item in candidates if item is not None]
            if candidates:
                candidate = min(candidates, key=lambda item: item["total_miss_m"])
                if candidate["target_reached"]:
                    return candidate
            # A valid along-track root can still need an azimuth correction.
            along_solved = any(
                abs(item["_range_error_m"]) <= target_tolerance_m
                for item in candidates
            )
            if not along_solved:
                roots, _ = elevation_candidates(
                    frequency_hz,
                    azimuth,
                    preferred_elevation=elevation,
                    elevation_grid=local_elevation_grid(elevation),
                )
                candidates = [
                    evaluate(frequency_hz, root, azimuth) for root in roots
                ]
                candidates = [item for item in candidates if item is not None]
            if candidates:
                current = min(
                    candidates, key=lambda item: item["total_miss_m"]
                )
                if best is None or current["total_miss_m"] < best["total_miss_m"]:
                    best = current
                elevation = current["elevation_deg"]
            else:
                break
            if current["target_reached"]:
                break
            if dim == 2 or correction_index == max_azimuth_corrections:
                break
            # Small-angle correction: cross-track miss / target range is the
            # landing-bearing error in radians. Sign follows cross_error's
            # east/north cross-product convention.
            correction_deg = np.rad2deg(
                np.arctan2(current["_cross_error_m"], receiver_range)
            )
            next_azimuth = float(np.clip(
                current["azimuth_deg"] + correction_deg,
                geometric_azimuth - azimuth_span,
                geometric_azimuth + azimuth_span,
            ))
            if abs(next_azimuth - azimuth) < 1e-10:
                break
            azimuth = next_azimuth
        return best

    results = []
    previous = None
    history = []
    for frequency_index, frequency_hz in enumerate(
        np.asarray(frequencies_hz, dtype=float)
    ):
        started = time.perf_counter()
        landing_cache.clear()
        result = None
        coarse_min = np.nan
        mode = "coarse"

        continuation_physical = []
        if len(history) >= 2:
            older, latest = history[-2:]
            spacing = latest["frequency_hz"] - older["frequency_hz"]
            if spacing != 0:
                factor = (frequency_hz - latest["frequency_hz"]) / spacing
                continuation_physical.append([
                    latest["elevation_deg"] + factor * (latest["elevation_deg"] - older["elevation_deg"]),
                    latest["azimuth_deg"] + factor * (latest["azimuth_deg"] - older["azimuth_deg"]),
                    latest["arrival_time_s"],
                ])
        if previous is not None:
            continuation_physical.append([
                previous["elevation_deg"],
                previous["azimuth_deg"],
                previous["arrival_time_s"],
            ])
        if initial_solutions is not None:
            initial = initial_solutions[frequency_index]
            if np.all(np.isfinite([
                initial["elevation_deg"],
                initial["azimuth_deg"],
                initial["arrival_time_s"],
            ])):
                continuation_physical.append([
                    initial["elevation_deg"],
                    initial["azimuth_deg"],
                    initial["arrival_time_s"],
                ])
        if continuation_physical:
            continuation_angles = []
            for physical in continuation_physical:
                # Preserve the previous full solution, but also reuse only
                # its elevation while resetting to the direct receiver
                # bearing. Frequency-dependent azimuth bending can otherwise
                # move a narrow reflection branch outside the local search.
                continuation_angles.append((physical[0], physical[1]))
                continuation_angles.append(
                    (physical[0], geometric_azimuth)
                )
            # Avoid tracing duplicate seeds when the previous solution was
            # already on the geometric bearing.
            continuation_angles = list(dict.fromkeys(
                (round(float(elevation), 8), round(float(azimuth), 8))
                for elevation, azimuth in continuation_angles
            ))
            candidates = []
            for elevation, azimuth in continuation_angles:
                if not elev_min <= elevation <= elev_max:
                    continue
                if abs(azimuth - geometric_azimuth) > azimuth_span:
                    continue
                candidate = forward_refine(
                    frequency_hz, elevation, azimuth
                )
                if candidate is not None:
                    candidates.append(candidate)
                    if candidate["target_reached"]:
                        break
            if candidates:
                result = min(candidates, key=lambda item: item["total_miss_m"])
            mode = "continuation"

        if result is None or not result["target_reached"]:
            roots, coarse_min = elevation_candidates(
                frequency_hz, geometric_azimuth
            )
            candidates = []
            for root in roots:
                candidate = forward_refine(frequency_hz, root, geometric_azimuth)
                if candidate is not None:
                    candidates.append(candidate)
                    if candidate["target_reached"]:
                        break
            if candidates:
                fallback = min(
                    candidates, key=lambda item: item["total_miss_m"]
                )
                if result is None or (
                    fallback["total_miss_m"] < result["total_miss_m"]
                ):
                    result = fallback
            mode = "coarse" if previous is None else "continuation+coarse"

        if result is None:
            result = {
                "target_reached": False,
                "elevation_deg": np.nan,
                "azimuth_deg": np.nan,
                "arrival_time_s": np.nan,
                "horizontal_miss_m": np.inf,
                "total_miss_m": np.inf,
                "scaled_residual": np.inf,
                "hit_search_boundary": False,
            }
        result["frequency_hz"] = float(frequency_hz)
        history_point = result
        if reuse_range_slope:
            if result["target_reached"]:
                # A hit may still have a signed range error within tolerance.
                # Extrapolate from estimated zero-miss elevations so that this
                # error does not accumulate across a dense frequency sweep.
                angle = result["elevation_deg"]
                nearby = [(el, sample[1]) for (el, az), sample in landing_cache.items()
                          if az == result["azimuth_deg"] and sample[0]
                          and elevation_tolerance_deg < abs(el - angle) <= local_radius]
                if nearby:
                    el, along = min(nearby, key=lambda point: abs(point[0] - angle))
                    slope = (along - result["_range_error_m"]) / (el - angle)
                    range_slope = slope if np.isfinite(slope) and slope != 0 else None
                elif mode != "continuation":
                    range_slope = None
                history_point = dict(result, elevation_deg=corrected_elevation(result))
            else:
                range_slope = None
        result.pop("_range_error_m", None)
        result.pop("_cross_error_m", None)
        result["search_mode"] = mode
        result["coarse_min_scaled_distance"] = coarse_min
        result["search_seconds"] = time.perf_counter() - started
        results.append(result)
        if progress_callback is not None:
            progress_callback(
                frequency_index,
                float(frequency_hz),
                result,
            )
        if result["target_reached"]:
            previous = result
            history.append(history_point)
            history = history[-2:]
        # A missing return is not evidence of cutoff. Keep the last successful
        # branch as a seed and search every requested frequency, including gaps.

    return results
