"""Decompose the matched MONC identity and compare vertical reconstructions."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import BarycentricInterpolator

from experiments.cartesian.monc_discretization_checks import (
    _project_result, _rms, collocate, evaluate, load_monc, remove_nyquist, resize_horizontal,
)
from lossett.calc.cartesian_filter import mollifier_kernel


def decompose(result):
    """Split D_G - Pi_H using independently evaluated identity terms."""
    matched = result["matched"]
    transport = matched["flux_divergence"] - matched["flux_product_defect"] + matched["endpoint"]
    correction = matched["continuity_correction"]
    difference = matched["transfer"] - matched["les"]
    return {
        "D_G": matched["transfer"],
        "pi_H": matched["les"],
        "difference": difference,
        "transport": transport,
        "continuity": correction,
        "transport_plus_continuity": transport + correction,
        "residual": difference - transport - correction,
        "raw_flux_divergence": matched["flux_divergence"] - matched["flux_product_defect"],
        "endpoint": matched["endpoint"],
        "finite_difference_residual": matched["residual"],
        "chi": result["chi"],
    }


def held_out_predictions(levels, heights):
    """Predict three interior held-out levels using 2, 4 or 6 other levels."""
    levels = np.asarray(levels)
    heights = np.asarray(heights, dtype=float)
    if levels.shape[0] != 7 or heights.shape != (7,) or np.any(np.diff(heights) <= 0):
        raise ValueError("seven strictly increasing heights and matching levels are required")
    results = {}
    for count in (2, 4, 6):
        errors = []
        for target in (2, 3, 4):
            if count == 2:
                nodes = [target - 1, target + 1]
            elif count == 4:
                nodes = [target - 2, target - 1, target + 1, target + 2]
            else:
                nodes = [idx for idx in range(7) if idx != target]
            interpolator = BarycentricInterpolator(heights[nodes], levels[nodes], axis=0)
            errors.append(interpolator(heights[target]) - levels[target])
        errors = np.stack(errors)
        results[str(count)] = {
            "rms_by_component_m_per_s": [
                _rms(errors[..., component]) for component in range(3)
            ],
            "max_abs_by_component_m_per_s": [
                float(np.max(np.abs(errors[..., component]))) for component in range(3)
            ],
        }
    return results


def summarize(fields, baseline):
    return {
        key: {
            "mean": float(np.mean(value)),
            "rms": _rms(value),
            "max_abs": float(np.max(np.abs(value))),
            "change_from_baseline_rms": _rms(value - baseline[key]),
        }
        for key, value in fields.items()
    }


def run(velocity_file, reference_file, time, height, support_radius):
    u, v, w, rho, heights, spacing, native = load_monc(
        velocity_file, reference_file, time, height
    )
    shape = u.shape[1:]
    dz = float(heights[1] - heights[0])
    H = remove_nyquist(mollifier_kernel(shape, spacing, support_radius))
    pad_shape = tuple(3 * n for n in shape)
    H_pad = resize_horizontal(H, pad_shape) * (np.prod(shape) / np.prod(pad_shape))
    pad_spacing = tuple(d / 3 for d in spacing)
    fields = {}
    withheld = {}
    frame_velocity = np.zeros(3)
    for method in ("average", "fourier"):
        levels = np.stack([collocate(u[i], v[i], w[i], method) for i in range(7)])
        withheld[method] = held_out_predictions(levels, heights)
        padded = np.stack([resize_horizontal(level, pad_shape) for level in levels])
        for width in (3, 5, 7):
            name = f"{method}_{width}"
            print(f"Evaluating {name}", flush=True)
            result = evaluate(padded, rho, dz, pad_spacing, H_pad, vertical=width)
            fields[name] = decompose(_project_result(result, shape))
        if method == "average":
            frame_velocity = np.mean(levels[3], axis=(0, 1))
            frame_velocity[2] = 0.
            print("Evaluating average_3_comoving", flush=True)
            result = evaluate(padded - frame_velocity, rho, dz, pad_spacing, H_pad, vertical=3)
            fields["average_3_comoving"] = decompose(_project_result(result, shape))
    baseline = fields["average_3"]
    summary = {
        "velocity_file": str(velocity_file), "reference_file": str(reference_file),
        "time_s": float(time), "height_m": float(heights[3]), "levels_m": heights.tolist(),
        "spacing_m": list(spacing), "shape": list(shape), "rho_kg_m3": float(rho[3]),
        "H_support_radius_m": float(support_radius),
        "comoving_frame_velocity_m_per_s": frame_velocity.tolist(),
        "native_continuity_rms_per_s": _rms(native[3]),
        "method": "Matched G=H*H; spectral horizontal derivatives, threefold padded "
                  "products projected to original non-Nyquist modes. Product-rule "
                  "flux derivatives are those of each local polynomial reconstruction. "
                  "Transport is the full matched flux divergence: div_rho(B) plus the "
                  "horizontal commutator-flux divergence, evaluated as an endpoint expression. "
                  "Continuity is the explicit R_chi for the reconstructed field. "
                  "The partition is representation-dependent "
                  "and algebraic closure does not validate the reconstruction. "
                  "Withheld-level interpolation errors do not directly measure derivative accuracy.",
        "withheld_level_heights_m": heights[[2, 3, 4]].tolist(),
        "withheld_predictions": withheld,
        "variants": {name: summarize(value, baseline) for name, value in fields.items()},
    }
    return summary, fields


def save_plots(summary, fields, output):
    extent = (0, summary["shape"][1] * summary["spacing_m"][1] / 1000,
              0, summary["shape"][0] * summary["spacing_m"][0] / 1000)
    quantities = (
        ("D_G", r"$D_G^\rho$"), ("pi_H", r"$\Pi_H$"), ("difference", r"$D_G^\rho-\Pi_H$"),
        ("transport", r"Full matched flux divergence $\nabla_\rho\cdot J_{G,H}$"),
        ("continuity", r"Continuity contribution $R_\chi$"),
        ("transport_plus_continuity", r"$\nabla_\rho\cdot J_{G,H}+R_\chi$"),
    )
    for variant, frame, suffix in (("average_3", "original frame", ""),
                                   ("average_3_comoving", "mean-wind frame", "_comoving")):
        fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharex=True, sharey=True, layout="constrained")
        for index, (ax, (key, title)) in enumerate(zip(axes.flat, quantities)):
            value = fields[variant][key]
            limit = float(np.max(np.abs(value)))
            image = ax.imshow(value, origin="lower", extent=extent, cmap="RdBu_r", vmin=-limit, vmax=limit)
            ax.set_title(f"{title}\nRMS {_rms(value):.2e}, mean {np.mean(value):.2e}")
            if index >= 3:
                ax.set_xlabel("y (km)")
            if index % 3 == 0:
                ax.set_ylabel("x (km)")
            fig.colorbar(image, ax=ax, label=r"m$^2$ s$^{-3}$", shrink=0.85)
        fig.suptitle(f"Matched identity, face-average and 3-level reconstruction, {frame}\n"
                     "Each panel has its own colour scale; product-rule flux derivative")
        fig.savefig(output / f"transport_continuity_maps{suffix}.png", dpi=180)
        fig.savefig(output / f"transport_continuity_maps{suffix}.pdf")
        plt.close(fig)

    labels = ("average_3", "average_5", "average_7", "average_3_comoving",
              "fourier_3", "fourier_5", "fourier_7")
    titles = ("Face 3", "Face 5", "Face 7", "Face 3\ncomoving", "Fourier 3", "Fourier 5", "Fourier 7")
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True, layout="constrained")
    groups = ((("transport", "Flux divergence"), ("continuity", r"$R_\chi$")),
              (("D_G", r"$D_G^\rho$"), ("pi_H", r"$\Pi_H$"),
               ("difference", r"$D_G^\rho-\Pi_H$")))
    for row, metric in enumerate(("rms", "change_from_baseline_rms")):
        for column, group in enumerate(groups):
            ax = axes[row, column]
            for key, title in group:
                ax.plot(range(len(labels)), [summary["variants"][name][key][metric] for name in labels],
                        marker="o", label=title)
            ax.set_xticks(range(len(labels)), titles, rotation=30)
            ax.set_ylabel(r"RMS (m$^2$ s$^{-3}$)")
            ax.set_title("Field RMS" if row == 0 else "RMS difference from Face 3")
            ax.grid(alpha=0.3)
            ax.legend()
    fig.suptitle("Sensitivity to reconstruction and horizontal collocation")
    fig.savefig(output / "reconstruction_sensitivity.png", dpi=180)
    fig.savefig(output / "reconstruction_sensitivity.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--velocity-file", required=True, type=Path)
    parser.add_argument("--reference-file", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--time", type=float, default=21600.)
    parser.add_argument("--height", type=float, default=980.)
    parser.add_argument("--support-radius", type=float, default=800.)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    summary, fields = run(args.velocity_file, args.reference_file, args.time,
                          args.height, args.support_radius)
    args.output_dir.mkdir(parents=True)
    with (args.output_dir / "results.json").open("x") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    np.savez_compressed(output := args.output_dir / "fields.npz", **{
        f"{name}_{key}": value for name, variant in fields.items() for key, value in variant.items()
    })
    save_plots(summary, fields, args.output_dir)
    print(f"Wrote {args.output_dir}; fields: {output}", flush=True)


if __name__ == "__main__":
    main()
