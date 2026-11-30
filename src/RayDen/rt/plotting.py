"""Frequency-colored ray plots adapted from haystack_26X/ionosonde."""
import numpy as np


def plot_ray_trajectories(
    tracer, frequencies_hz, solutions, *, receiver_r,
    launch_alt_m=10., t_max=10e-3, include_failed=False,
    ax=None, cmap="viridis", rx_label="Receiver", tx_label="Transmitter"
):
    """Trace and plot launch-search solutions, colored by frequency.

    Parameters
    ----------
    tracer : callable
        Configured 2-D or 3-D tracer with signature (f, h0, elevation, azimuth, T),
        as passed to find_launch_solutions. This function retraces each ray;
        use the same background and launch/time settings as the search.
    frequencies_hz : array_like, shape (N,)
        Launch frequencies in Hz, aligned with solutions.
    solutions : sequence of dict
        Results from find_launch_solutions, with elevation_deg, azimuth_deg,
        and target_reached. Nonfinite angles are skipped.
    receiver_r : array_like, shape (3,)
        Receiver [east, north, altitude] in meters in the tracer frame.
    launch_alt_m : float, optional
        Launch altitude in meters.
    t_max : float, optional
        Maximum trace duration in seconds. Paths stop at the first descending
        crossing of receiver altitude, with the crossing interpolated.
    include_failed : bool, optional
        Show finite failed solutions as faint dashed rays. Default False.
    ax : matplotlib.axes.Axes, optional
        Existing axes. A new figure is created if omitted.
    cmap : str, optional
        Matplotlib colormap name, default viridis.

    Returns
    -------
    figure, axes, ray_paths
        Matplotlib figure and axes plus a list of dictionaries containing
        frequency_hz, target_reached, time_s, position_m, along_track_km,
        cross_track_km, altitude_km, east_km, and north_km for each plotted ray. Does not call
        show or save. Install RayDen[plotting] to enable plotting.
    """
    return _plot_ray_trajectories(
        tracer, frequencies_hz, solutions, receiver_r=receiver_r,
        launch_alt_m=launch_alt_m, t_max=t_max, include_failed=include_failed,
        ax=ax, cmap=cmap, rx_label=rx_label, tx_label=tx_label,
    )


def plot_horizontal_ray_trajectories(
    tracer, frequencies_hz, solutions, *, receiver_r,
    launch_alt_m=10., t_max=10e-3, include_failed=False,
    ax=None, cmap="viridis", rx_label="Receiver", tx_label="Transmitter"
):
    """Plot the rays from above: east versus north, in kilometers.

    Accepts the same arguments as plot_ray_trajectories and returns
    (figure, axes, ray_paths). Rays are retraced, colored by frequency, and
    clipped at their first descending crossing of receiver altitude. Failed
    solutions are omitted unless include_failed=True; nonfinite angles are
    always skipped. A 2D [along-track, altitude] ray is projected into the
    TX–RX bearing, so it appears as a straight horizontal-plane path.

    The transmitter is at [east,north]=[0,0]; receiver_r uses the same local
    Cartesian frame in meters. Equal axis scales preserve horizontal geometry.
    ray_paths includes position_m, east_km, north_km, time_s, along_track_km,
    cross_track_km, and altitude_km. Does not show or save the figure.
    """
    return _plot_ray_trajectories(
        tracer, frequencies_hz, solutions, receiver_r=receiver_r,
        launch_alt_m=launch_alt_m, t_max=t_max, include_failed=include_failed,
        ax=ax, cmap=cmap, rx_label=rx_label, tx_label=tx_label, horizontal=True,
    )


def _plot_ray_trajectories(
    tracer, frequencies_hz, solutions, *, receiver_r,
    launch_alt_m=10., t_max=10e-3, include_failed=False,
    ax=None, cmap="viridis", rx_label="Receiver", tx_label="Transmitter",
    horizontal=False,
):
    """Shared tracing, landing interpolation, and rendering for both views."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable

    frequencies_hz = np.asarray(frequencies_hz, dtype=float)
    receiver_r = np.asarray(receiver_r, dtype=float)
    if frequencies_hz.ndim != 1 or not frequencies_hz.size or not np.all(
        np.isfinite(frequencies_hz) & (frequencies_hz > 0)
    ):
        raise ValueError("frequencies_hz must be a nonempty finite positive 1-D array")
    if len(solutions) != len(frequencies_hz):
        raise ValueError("solutions must have one entry per frequency")
    if receiver_r.shape != (3,) or not np.all(np.isfinite(receiver_r)):
        raise ValueError("receiver_r must have three finite coordinates")
    receiver_range_m = np.linalg.norm(receiver_r[:2])
    if receiver_range_m == 0:
        raise ValueError("receiver_r must have nonzero horizontal range")
    if not np.isfinite(t_max) or t_max <= 0 or not np.isfinite(launch_alt_m):
        raise ValueError("t_max must be positive and launch_alt_m finite")
    bearing = receiver_r[:2] / receiver_range_m
    elevations = np.array([s["elevation_deg"] for s in solutions])
    azimuths = np.array([s["azimuth_deg"] for s in solutions])
    reached = np.array([s["target_reached"] for s in solutions], dtype=bool)
    norm = Normalize(
        vmin=float(frequencies_hz.min() / 1e6),
        vmax=float(frequencies_hz.max() / 1e6),
    )
    colormap = plt.get_cmap(cmap)

    if ax is None:
        _, ax = plt.subplots(figsize=(10, 5.5))

    ray_paths = []
    for index, (frequency_hz, elevation, azimuth, target_reached) in enumerate(
        zip(frequencies_hz, elevations, azimuths, reached)
    ):
        if (
            not np.all(np.isfinite([frequency_hz, elevation, azimuth]))
            or (not include_failed and not target_reached)
        ):
            continue

        solution = tracer(
            frequency_hz,
            launch_alt_m,
            elevation,
            azimuth,
            t_max,
        )
        positions = np.asarray(solution.ys[0])
        times = np.asarray(solution.ts)
        if positions.ndim != 2 or positions.shape[1] not in (2, 3):
            raise ValueError("tracer must return 2-D or 3-D positions")
        if positions.shape[1] == 2:
            positions = np.column_stack((positions[:, 0] * bearing[0],
                                          positions[:, 0] * bearing[1], positions[:, 1]))
        finite = (
            np.all(np.isfinite(positions), axis=1)
            & np.isfinite(times)
        )
        positions = positions[finite]
        times = times[finite]
        if len(positions) < 2:
            continue

        crossings = np.flatnonzero(
            (positions[:-1, 2] > receiver_r[2])
            & (positions[1:, 2] <= receiver_r[2])
        )
        if crossings.size:
            i = int(crossings[0])
            fraction = (positions[i, 2] - receiver_r[2]) / (positions[i, 2] - positions[i+1, 2])
            landing = positions[i] + fraction * (positions[i+1] - positions[i])
            landing_time = times[i] + fraction * (times[i+1] - times[i])
            positions = np.vstack((positions[:i+1], landing))
            times = np.append(times[:i+1], landing_time)

        along_track_km = positions[:, :2] @ bearing / 1e3
        cross_track_km = (
            positions[:, 0] * bearing[1]
            - positions[:, 1] * bearing[0]
        ) / 1e3
        altitude_km = positions[:, 2] / 1e3
        color = colormap(norm(frequency_hz / 1e6))
        ax.plot(
            positions[:, 0] / 1e3 if horizontal else along_track_km,
            positions[:, 1] / 1e3 if horizontal else altitude_km,
            color=color,
            linewidth=1.5 if target_reached else 1.0,
            alpha=0.9 if target_reached else 0.35,
            linestyle="-" if target_reached else "--",
        )
        ray_paths.append({
            "frequency_hz": frequency_hz,
            "target_reached": target_reached,
            "time_s": times,
            "position_m": positions,
            "east_km": positions[:, 0] / 1e3,
            "north_km": positions[:, 1] / 1e3,
            "along_track_km": along_track_km,
            "cross_track_km": cross_track_km,
            "altitude_km": altitude_km,
        })

    receiver_x = receiver_r[0] / 1e3 if horizontal else receiver_range_m / 1e3
    receiver_y = receiver_r[1] / 1e3 if horizontal else receiver_r[2] / 1e3
    ax.scatter(0.0, 0.0, color="black", marker="^", zorder=4)
    ax.scatter(receiver_x, receiver_y, color="tab:red", marker="v", zorder=4)
    if horizontal:
        ax.annotate(tx_label, (0., 0.), xytext=(5, 5), textcoords="offset points", ha="left")
        ax.annotate(rx_label, (receiver_x, receiver_y), xytext=(-5, 5),
                    textcoords="offset points", ha="right")
        ax.set(xlabel="East (km)", ylabel="North (km)",
               title="Horizontal ray trajectories")
        ax.set_aspect("equal", adjustable="box")
    else:
        ax.text(0.0, 5.0, tx_label, ha="left")
        ax.text(receiver_x, receiver_y + 5., rx_label, ha="right")
        ax.axhline(0.0, color="black", linewidth=0.7)
        ax.set(xlabel="Along-track distance (km)", ylabel="Altitude (km)",
               title="Receiver-targeted ray trajectories")
    ax.grid(alpha=0.2)

    colorbar = ax.figure.colorbar(
        ScalarMappable(norm=norm, cmap=colormap),
        ax=ax,
        pad=0.02,
    )
    colorbar.set_label("Frequency (MHz)")
    return ax.figure, ax, ray_paths
