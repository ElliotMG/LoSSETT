"""Plot real-field increment-tendency, transfer-balance and kernel-matching diagnostics."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def balance_values(rows):
    values = np.array([
        [row["increment_transfer"] - row["les_transfer"],
         row["flux_divergence"] + row["endpoint_commutator"], row["left_minus_right"]]
        for row in rows
    ])
    if not np.allclose(values[:, 0] - values[:, 1], values[:, 2], rtol=1e-12, atol=1e-18):
        raise ValueError("stored balance residual is inconsistent")
    return values


def continuity_values(rows):
    values = np.array([
        [row["left_minus_right"], row["continuity_correction"], row["continuity_corrected_residual"]]
        for row in rows
    ])
    if not np.allclose(values[:, 0] - values[:, 1], values[:, 2], rtol=1e-12, atol=1e-18):
        raise ValueError("stored continuity-corrected residual is inconsistent")
    return values


def tendency_errors(rows):
    direct = np.array([row["direct_refined"] for row in rows])
    expanded = np.array([row["filtered_expansion"] for row in rows])
    peak = max(np.max(np.abs(direct)), np.max(np.abs(expanded)))
    if not np.isfinite(peak) or peak <= 0:
        raise ValueError("increment-tendency peak must be positive and finite")
    return np.abs(direct - expanded) / peak


def _origin(row):
    return row["latitude_degrees"], row["longitude_degrees"]


def _decorate(ax, origins):
    ax.set_xticks(np.arange(len(origins)), [f"{lat:g}\n{lon:g}" for lat, lon in origins], fontsize=8)
    ax.set_xlabel("Latitude / longitude (degrees)")
    for i in range(1, len(origins)):
        if origins[i][0] != origins[i - 1][0]:
            ax.axvline(i - 0.5, color="0.8", linewidth=0.8)
    ax.grid(True, axis="y", alpha=0.3)


def _save(figures, output):
    paths = [(figure, output / f"{stem}.{ext}") for figure, stem in figures for ext in ("png", "pdf")]
    for _, path in paths:
        if path.exists():
            raise FileExistsError(path)
    output.mkdir(parents=True, exist_ok=True)
    for figure, path in paths:
        figure.savefig(path, dpi=180)
        print(path)
    for figure, _ in figures:
        plt.close(figure)


def plot_results(full, identity, output):
    if identity is not None:
        for key in ("velocity_file", "grid_shape", "heat_time_H", "mollifier_radius_km_matched_at_degree_one"):
            if full[key] != identity[key]:
                raise ValueError(f"input results have incompatible {key}")
    origins = sorted({_origin(row) for row in full["results"]})
    if not origins:
        raise ValueError("no sampled origins")
    x = np.arange(len(origins))
    radius = full["mollifier_radius_km_matched_at_degree_one"]
    shape = full["grid_shape"]
    title = f"{shape[0]}×{shape[1]} grid; heat G matches {radius:g} km mollifier at degree one"

    fig, axes = plt.subplots(2, 2, figsize=(13, 7.5), sharey=True)
    for i, normalization in enumerate(("none", "row")):
        for j, label in enumerate(("same", "matched")):
            selected = sorted((row for row in full["results"] if row["normalization"] == normalization),
                              key=_origin)
            if [_origin(row) for row in selected] != origins:
                raise ValueError(f"{normalization}: missing or duplicate transfer origin")
            values = balance_values([row["comparisons"][label] for row in selected])
            ax = axes[i, j]
            for col, style, text in ((0, "o-", r"$D-\Pi$"),
                                     (1, "s--", "flux divergence + endpoint term"),
                                     (2, "^-.", "left − right")):
                ax.plot(x, values[:, col], style, markersize=4, linewidth=1.3, label=text)
            ax.axhline(0, color="0.4", linewidth=0.7)
            ax.set_title(f"{label.capitalize()} filter; {'raw' if normalization == 'none' else 'row-normalized'}")
            _decorate(ax, origins)
    fig.suptitle(f"Real-field full-transfer comparison, 200 hPa\n{title}", fontsize=13)
    fig.supylabel(r"Signed transfer or residual (m$^2$ s$^{-3}$)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.04))
    fig.text(0.5, 0.012, "Residual includes continuity, finite-difference and quadrature errors; not a pure filter error.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0.025, 0.10, 1, 0.91))

    figures = [(fig, "full_transfer_balance")]
    comparisons = [row["comparisons"][label] for row in full["results"] for label in ("same", "matched")]
    has_continuity = [key in item for item in comparisons
                      for key in ("continuity_correction", "continuity_corrected_residual")]
    if any(has_continuity) and not all(has_continuity):
        raise ValueError("continuity diagnostics are missing from some comparisons")
    if all(has_continuity):
        fig3, axes3 = plt.subplots(2, 2, figsize=(13, 7.5), sharey=True)
        for i, normalization in enumerate(("none", "row")):
            for j, label in enumerate(("same", "matched")):
                selected = sorted((row for row in full["results"] if row["normalization"] == normalization),
                                  key=_origin)
                values = continuity_values([row["comparisons"][label] for row in selected])
                ax = axes3[i, j]
                for col, style, text in ((0, "o-", "uncorrected residual"),
                                         (1, "s--", "continuity correction"),
                                         (2, "^-.", "corrected residual")):
                    ax.plot(x, values[:, col], style, markersize=4, linewidth=1.3, label=text)
                ax.axhline(0, color="0.4", linewidth=0.7)
                ax.set_title(f"{label.capitalize()} filter; {'raw' if normalization == 'none' else 'row-normalized'}")
                _decorate(ax, origins)
        fig3.suptitle(f"Real-field continuity contribution, 200 hPa\n{title}", fontsize=13)
        fig3.supylabel(r"Signed contribution or residual (m$^2$ s$^{-3}$)")
        fig3.legend(*axes3[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False,
                    bbox_to_anchor=(0.5, 0.04))
        fig3.text(0.5, 0.012, "Corrected residual still includes discretization and reference-state errors.",
                  ha="center", fontsize=9)
        fig3.tight_layout(rect=(0.025, 0.10, 1, 0.91))
        figures.append((fig3, "continuity_correction"))

    if identity is None:
        _save(figures, output)
        return

    fig2, axes2 = plt.subplots(2, 2, figsize=(13, 8.5))
    for j, label in enumerate(("H", "G")):
        ax = axes2[0, j]
        for level in identity["pressure_hPa"]:
            selected = sorted((row for row in identity["increment_tendency"]
                               if row["filter"] == label and row["pressure_hPa"] == level), key=_origin)
            if [_origin(row) for row in selected] != origins:
                raise ValueError(f"{label}, {level:g} hPa: missing or duplicate tendency origin")
            values = np.ma.masked_equal(tendency_errors(selected), 0)
            ax.plot(x, values, "o-", markersize=4, linewidth=1.2, label=f"{level:g} hPa")
        ax.set_yscale("log")
        ax.set_title(f"{label}: explicit fibers vs filtered expansion")
        ax.set_ylabel("|difference| / sampled peak |X|")
        _decorate(ax, origins)
        ax.legend(frameon=False, fontsize=9)
    for j, channel in enumerate(("Velocity", "Nonlinear acceleration")):
        ax = axes2[1, j]
        for normalization, style in (("none", "o-"), ("row", "s--")):
            selected = sorted((row for row in identity["matching"] if row["normalization"] == normalization),
                              key=_origin)
            if [_origin(row) for row in selected] != origins:
                raise ValueError(f"{normalization}: missing or duplicate matching origin")
            values = np.array([row["G_minus_H_twice_over_input_rms"][j] for row in selected])
            ax.plot(x, np.ma.masked_equal(values, 0), style, markersize=4, linewidth=1.2,
                    label="Raw" if normalization == "none" else "Row-normalized")
        ax.set_yscale("log")
        ax.set_title(f"{channel}: discrete G versus H(H), 200 hPa")
        ax.set_ylabel("Vector difference / global input RMS")
        _decorate(ax, origins)
        ax.legend(frameon=False, fontsize=9)
    fig2.suptitle(f"Real-field increment identity and filter matching\n{title}", fontsize=13)
    fig2.text(0.5, 0.01,
              "Exact-zero differences are omitted on logarithmic axes; explicit fibers use 512 angles.",
              ha="center", fontsize=9)
    fig2.tight_layout(rect=(0, 0.05, 1, 0.87))

    figures.append((fig2, "increment_identity_and_matching"))
    _save(figures, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", type=Path, required=True)
    parser.add_argument("--identity", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    identity = None if args.identity is None else json.loads(args.identity.read_text())
    plot_results(json.loads(args.full.read_text()), identity, args.output_dir)


if __name__ == "__main__":
    main()
