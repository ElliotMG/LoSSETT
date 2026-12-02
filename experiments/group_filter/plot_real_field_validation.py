"""Plot real-field scalar mean drift and sampled derivative commutators."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from cc_pipeline_commutation import RADIUS


QUADRATURES = (("cell", "Cell", "tab:blue"), ("clenshaw_curtis", "Clenshaw–Curtis", "tab:orange"))
NORMALIZATIONS = (("none", "Raw", "-"), ("row", "Row-normalized", "--"))


def commutator_maxima(rows, normalization):
    key = "raw_commutators_over_rms" if normalization == "none" else "row_commutators_over_rms"
    return np.max([row[key] for row in rows], axis=0)


def underresolved(shape, radius_km, max_mass_error):
    nlat, nlon = shape
    spacing = max(np.pi / (nlat - 1), 2 * np.pi / nlon)
    return 2 * radius_km * 1000 / RADIUS / spacing < 4 or max_mass_error > 0.01


def _draw(ax, x, y, rejected, color, linestyle, offset):
    display_x = np.asarray(x) * offset
    ax.plot(display_x, y, color=color, linestyle=linestyle, linewidth=1.5)
    for radius, value, open_marker in zip(display_x, y, rejected):
        ax.plot(radius, value, marker="o", linestyle="none", markersize=5,
                markeredgecolor=color, markerfacecolor="white" if open_marker else color)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(x, [f"{radius:g}" for radius in x])
    ax.grid(True, which="major", alpha=0.25)
    ax.set_xlabel("G support radius (km)")


def _metadata(fig):
    handles = [
        Line2D([], [], color=color, linestyle=style, marker="o", markersize=5,
               label=f"{quad_label}, {norm_label}")
        for _, quad_label, color in QUADRATURES
        for _, norm_label, style in NORMALIZATIONS
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 0.07))
    fig.text(0.5, 0.025,
             "Open: G diameter < 4 grid spacings or global raw kernel-mass error > 1%. "
             "Points are offset horizontally for visibility.",
             ha="center", fontsize=9)


def plot_results(mean_data, comm_data, output_dir):
    grids = sorted(mean_data)
    if grids != sorted(comm_data):
        raise ValueError("Mean and commutator grid sets differ")
    for grid in grids:
        mean, comm = mean_data[grid], comm_data[grid]
        for key in ("grid_shape", "pressure_hPa", "velocity_file"):
            if mean[key] != comm[key]:
                raise ValueError(f"{grid}: incompatible {key}")
        if mean["pressure_hPa"] != mean_data[grids[0]]["pressure_hPa"]:
            raise ValueError("Grid pressure levels differ")

    fig_mean, axes_mean = plt.subplots(len(grids), 2, figsize=(11, 7.5), squeeze=False)
    fig_comm, axes_comm = plt.subplots(len(grids), 3, figsize=(14, 7.5), squeeze=False)
    fields = (("radial_velocity", "Radial velocity"), ("kinetic_energy", "Kinetic energy"))
    channels = ("Gradient of radial velocity", "Horizontal divergence", "Horizontal curl")
    for i, grid in enumerate(grids):
        mean, comm = mean_data[grid], comm_data[grid]
        for quad_index, (quad, _, color) in enumerate(QUADRATURES):
            for norm_index, (norm, _, style) in enumerate(NORMALIZATIONS):
                offset = (0.97, 0.99, 1.01, 1.03)[2 * quad_index + norm_index]
                for j, (field, title) in enumerate(fields):
                    rows = sorted(
                        (row for row in mean["results"] if row["field"] == field and row["quadrature"] == quad),
                        key=lambda row: row["G_radius_km"],
                    )
                    radii = [row["G_radius_km"] for row in rows]
                    key = "raw_mean_drift_over_rms" if norm == "none" else "row_mean_drift_over_rms"
                    values = [abs(row[key]) for row in rows]
                    rejected = [underresolved(mean["grid_shape"], row["G_radius_km"], row["max_kernel_mass_error"])
                                for row in rows]
                    _draw(axes_mean[i, j], radii, values, rejected, color, style, offset)
                    axes_mean[i, j].set_title(f"{grid}: {title}")
                    axes_mean[i, j].set_ylabel("|mean drift| / unfiltered field RMS")

                mass_rows = sorted(
                    (row for row in mean["results"] if row["field"] == "radial_velocity" and row["quadrature"] == quad),
                    key=lambda row: row["G_radius_km"],
                )
                if radii != [row["G_radius_km"] for row in mass_rows]:
                    raise ValueError(f"{grid}, {quad}: field radii differ")
                for j, title in enumerate(channels):
                    values = []
                    for radius in radii:
                        rows = [row for row in comm["results"]
                                if row["quadrature"] == quad and row["G_radius_km"] == radius]
                        if len(rows) != 16:
                            raise ValueError(f"{grid}, {quad}, {radius:g} km: expected 16 origins, got {len(rows)}")
                        values.append(commutator_maxima(rows, norm)[j])
                    rejected = [underresolved(mean["grid_shape"], row["G_radius_km"], row["max_kernel_mass_error"])
                                for row in mass_rows]
                    _draw(axes_comm[i, j], radii, values, rejected, color, style, offset)
                    axes_comm[i, j].set_title(f"{grid}: {title}")

    pressure = mean_data[grids[0]]["pressure_hPa"]
    fig_mean.suptitle(f"Real-field scalar G-filter global-mean drift; {pressure:g} hPa, one snapshot")
    fig_comm.suptitle(f"Real-field G-filter derivative commutators; {pressure:g} hPa, 16 non-polar origins")
    fig_comm.supylabel("Maximum sampled error / unfiltered derivative RMS", fontsize=11)
    for fig, name in ((fig_mean, "real_field_mean_drift"), (fig_comm, "real_field_commutators")):
        _metadata(fig)
        fig.tight_layout(rect=(0, 0.15, 1, 0.95))
        for extension in ("png", "pdf"):
            path = output_dir / f"{name}.{extension}"
            if path.exists():
                raise FileExistsError(path)
            fig.savefig(path, dpi=180)
            print(path)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mean-n320", type=Path, required=True)
    parser.add_argument("--mean-n640", type=Path, required=True)
    parser.add_argument("--comm-n320", type=Path, required=True)
    parser.add_argument("--comm-n640", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    mean = {grid: json.loads(path.read_text()) for grid, path in
            (("n320", args.mean_n320), ("n640", args.mean_n640))}
    comm = {grid: json.loads(path.read_text()) for grid, path in
            (("n320", args.comm_n320), ("n640", args.comm_n640))}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_results(mean, comm, args.output_dir)


if __name__ == "__main__":
    main()
