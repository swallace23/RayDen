"""Plot shot-count scaling from RayDen benchmark JSON reports."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


BACKEND_COLORS = {"cpu": "#2166ac", "gpu": "#b44c15"}
WORKLOAD_TITLES = {
    "chapman": "Chapman oblique WFWC",
    "jicamarca": "Jicamarca vertical WFWC",
}


def load_timings(directory):
    """Collect reported times by workload, case, backend, and shot count."""
    tracing = defaultdict(lambda: defaultdict(list))
    inversion = defaultdict(lambda: defaultdict(list))
    for path in sorted(directory.rglob("*.json")):
        try:
            report = json.loads(path.read_text())
            if not isinstance(report, dict):
                continue
            if "shots_per_batch" in report:
                shots = int(report["shots_per_batch"])
                cases = report.get("cases", {"": report})
                workload = report.get("workload", "jicamarca" if "cases" in report else "chapman")
                backend = report["backend"]
                ranks = report.get("mpi_ranks", 1)
                label = f"CPU ({ranks} ranks)" if backend == "cpu" else report.get("device", "GPU")
                for case, results in cases.items():
                    timing = results["timings"].get("adaptive")
                    if timing is None:
                        continue
                    tracing[workload, case][backend, label, None, shots].append((
                        float(timing["mean_batch_wall_seconds"]),
                        float(timing["mean_wall_seconds_per_shot"]),
                    ))
            elif report.get("status") == "complete" and "timings_seconds" in report:
                timing = report["timings_seconds"]
                backend = report["backend"]
                backend = "gpu" if backend == "cuda" else backend
                dataset = path.relative_to(directory).parent.parent
                mode = report["initial_mode"]
                label = f"{mode} launch · {report['device']}"
                if dataset != Path("."):
                    label += f" · {dataset}"
                shots = int(report["requested_shots"])
                inversion["Vertical Chapman inversion"][backend, label, mode, shots].append((
                    float(timing["inversion_including_setup_and_diagnostics"]),
                    timing.get("mean_optimizer_step_after_first_per_shot"),
                ))
        except (OSError, ValueError, TypeError, KeyError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
    return tracing, inversion


def plot_panels(panels, output, title, *, inversion=False):
    """Draw shared shot-count axes and one legend for all panels."""
    num_rows = len(panels)
    fig, axes = plt.subplots(num_rows, 2, squeeze=False, sharex=True,
                             figsize=(11, 2.55 * num_rows + 1.35), layout="constrained")
    titles = ("Inversion wall time (s)", "Warm optimizer time (ms/shot)") if inversion else (
        "Batch wall time (s)", "Amortized wall time (ms/shot)",
    )
    handles = {}
    for row, (_, entries) in enumerate(panels):
        series = defaultdict(list)
        for (backend, label, method, shots), repeats in sorted(entries.items()):
            values = []
            for timings in zip(*repeats):
                valid = [value for value in timings if value is not None and math.isfinite(value) and value > 0]
                values.append(median(valid) if valid else None)
            series[backend, label, method].append((shots, values))

        for (backend, label, method), points in series.items():
            if inversion:
                name, linestyle, marker = label, "-" if method == "O" else "--", "o" if method == "O" else "s"
            else:
                name = label
                linestyle, marker = ("-", "o") if backend == "cpu" else ("--", "s")
            style = dict(color=BACKEND_COLORS.get(backend, "#56605b"), linestyle=linestyle,
                         marker=marker, linewidth=1.7, markersize=4)
            handles[name] = Line2D([], [], label=name, **style)
            for column, scale in enumerate((1, 1000)):
                coordinates = [(shots, values[column] * scale)
                               for shots, values in points if values[column] is not None]
                if coordinates:
                    axes[row, column].plot(*zip(*coordinates), **style)

        for column, axis in enumerate(axes[row]):
            axis.set(xscale="log", yscale="log")
            axis.grid(True, which="major", alpha=.25)
            if row == 0:
                axis.set_title(titles[column])
            if row == num_rows - 1:
                axis.set_xlabel("Shots per run" if inversion else "Shots per batch")
            if not axis.has_data():
                axis.text(.5, .5, "No warm iteration recorded", transform=axis.transAxes,
                          ha="center", va="center")
        if num_rows > 1:
            axes[row, 0].set_ylabel(panels[row][0])

    fig.suptitle(title)
    fig.legend(handles=handles.values(), loc="outside lower center", ncols=min(2, len(handles)),
               frameon=False, fontsize=9)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timings-dir", type=Path, default=Path("timings"))
    parser.add_argument("--output-dir", type=Path, default=Path("timings/plots"))
    args = parser.parse_args()
    try:
        tracing, inversion = load_timings(args.timings_dir)
    except ValueError as exc:
        parser.error(str(exc))
    if not tracing and not inversion:
        parser.error(f"No recognizable timing reports in {args.timings_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for workload in sorted({workload for workload, _ in tracing}):
        panels = []
        for (name, case), entries in sorted(tracing.items()):
            if name != workload:
                continue
            cpu_shots = {shots for backend, _, _, shots in entries if backend == "cpu"}
            gpu_shots = {shots for backend, _, _, shots in entries if backend == "gpu"}
            shared_shots = cpu_shots & gpu_shots
            if shared_shots:
                matched = {key: values for key, values in entries.items() if key[-1] in shared_shots}
                panels.append((case.replace("_LT_", ":00 LT · "), matched))
        if not panels:
            print(f"No shared CPU and GPU shot counts for {workload}.")
            continue
        title = WORKLOAD_TITLES.get(workload, f"{workload} WFWC")
        plot_panels(panels, args.output_dir / f"{workload}_wfwc_timing.png",
                    f"{title} · adaptive Cash–Karp")
    if inversion:
        plot_panels(list(inversion.items()), args.output_dir / "vertical_chapman_inversion_timing.png",
                    "Vertical Chapman inversion", inversion=True)


if __name__ == "__main__":
    main()
