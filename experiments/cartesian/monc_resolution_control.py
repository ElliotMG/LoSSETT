"""Compare vertical spacings on the same fine-resolution MONC snapshot."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from experiments.cartesian.monc_discretization_checks import (
    _project_result, _rms, _time_dimension, collocate, evaluate, remove_nyquist,
    resize_horizontal,
)
from experiments.cartesian.monc_identity_pilot import _native_continuity
from experiments.cartesian.monc_transport_decomposition import decompose, held_out_predictions, summarize
from lossett.calc.cartesian_filter import filter_horizontal, mollifier_kernel


def stencil(profiles, center, stride):
    """Extract seven profiles at equally spaced integer offsets."""
    if stride < 1:
        raise ValueError("stride must be positive")
    return np.stack([profiles[center + stride * offset] for offset in range(-3, 4)])


def load_profiles(velocity_file, reference_file, time, height, strides, horizontal_size):
    with xr.open_dataset(velocity_file, decode_timedelta=False) as data, \
            xr.open_dataset(reference_file, decode_timedelta=False) as reference:
        time_dim = _time_dimension(data, "u", ("x", "y", "zn"))
        if any(_time_dimension(data, name, dims) != time_dim for name, dims in (
            ("v", ("x", "y", "zn")), ("w", ("x", "y", "z")),
        )):
            raise ValueError("velocity fields must share a time dimension")
        reference_time_dim = _time_dimension(reference, "rho", ("z",))
        if _time_dimension(reference, "rhon", ("zn",)) != reference_time_dim:
            raise ValueError("reference densities must share a time dimension")
        frame = data.sel({time_dim: time})
        ref = reference.sel({reference_time_dim: time})
        source_dtypes = {name: str(frame[name].dtype) for name in ("u", "v", "w")}
        z = np.asarray(data.z.values, dtype=float)
        zn = np.asarray(data.zn.values, dtype=float)
        center = int(np.argmin(np.abs(zn - height)))
        dz = float(zn[1] - zn[0])
        if dz <= 0 or not np.allclose(np.diff(zn), dz):
            raise ValueError("scalar levels must be uniformly spaced and increasing")
        offsets = sorted({stride * offset for stride in strides for offset in range(-3, 4)})
        indices = np.array([center + offset for offset in offsets])
        if indices.min() < 0 or indices.max() >= len(zn):
            raise ValueError("selected vertical stencils extend beyond the scalar levels")
        lower = np.searchsorted(z, zn[indices], side="right") - 1
        if np.any(lower < 0) or np.any(lower + 1 >= len(z)):
            raise ValueError("selected scalar levels require surrounding w levels")
        if not np.allclose(zn[indices], (z[lower] + z[lower + 1]) / 2):
            raise ValueError("expected scalar levels midway between w levels")
        w_indices = np.unique(np.concatenate((lower, lower + 1)))
        w_lookup = {int(index): i for i, index in enumerate(w_indices)}
        u = np.asarray(frame.u.isel(zn=indices).transpose("zn", "x", "y").values, dtype=float)
        v = np.asarray(frame.v.isel(zn=indices).transpose("zn", "x", "y").values, dtype=float)
        w = np.asarray(frame.w.isel(z=w_indices).transpose("z", "x", "y").values, dtype=float)
        rho_z = np.asarray(ref.rho.isel(z=w_indices).values, dtype=float)
        rho = np.asarray(ref.rhon.isel(zn=indices).values, dtype=float)
        options = {k.decode().strip(): v.decode().strip() for k, v in data.options_database.values}
        spacing = float(options["dxx"]), float(options["dyy"])
    if not all(np.all(np.isfinite(a)) for a in (u, v, w, rho_z, rho)):
        raise ValueError("MONC data and reference densities must be finite")
    if np.any(rho_z <= 0) or np.any(rho <= 0):
        raise ValueError("reference densities must be positive")
    native_shape = u.shape[1:]
    if not 3 <= horizontal_size <= min(native_shape):
        raise ValueError("horizontal size must fit within both native grid dimensions")
    if native_shape[0] != native_shape[1]:
        raise ValueError("this comparison currently requires a square native horizontal grid")
    shape = (horizontal_size, horizontal_size)
    if any(n % horizontal_size for n in native_shape):
        raise ValueError("horizontal size must divide the native dimensions")
    profiles = {}
    densities = {}
    native_chi = None
    for i, (offset, iz) in enumerate(zip(offsets, lower)):
        lo, hi = w_lookup[int(iz)], w_lookup[int(iz + 1)]
        if offset == 0:
            native_chi = _native_continuity(
                u[i:i + 1], v[i:i + 1], w[[lo, hi]], rho_z[[lo, hi]], rho[i:i + 1],
                spacing, np.array([z[iz + 1] - z[iz]]),
            )[0]
        velocity = collocate(u[i], v[i], (w[lo] + w[hi]) / 2, "average")
        profiles[offset] = resize_horizontal(velocity, shape) if shape != native_shape else velocity
        densities[offset] = rho[i]
    if native_chi is None:
        raise ValueError("stencils must include their center")
    reduced_spacing = tuple(d * n / horizontal_size for d, n in zip(spacing, native_shape))
    return profiles, densities, dz, reduced_spacing, native_shape, float(zn[center]), native_chi, source_dtypes


def run(velocity_file, reference_file, time, height, support_radius, horizontal_size, strides):
    profiles, densities, dz, spacing, native_shape, actual_height, native_chi, source_dtypes = load_profiles(
        velocity_file, reference_file, time, height, strides, horizontal_size,
    )
    shape = profiles[0].shape[:2]
    H = remove_nyquist(mollifier_kernel(shape, spacing, support_radius))
    pad_shape = tuple(3 * n for n in shape)
    H_pad = resize_horizontal(H, pad_shape) / 9
    pad_spacing = tuple(d / 3 for d in spacing)
    frame_velocity = np.mean(profiles[0], axis=(0, 1))
    frame_velocity[2] = 0.
    padded_profiles = {
        offset: resize_horizontal(profile - frame_velocity, pad_shape)
        for offset, profile in profiles.items()
    }
    response = resize_horizontal(filter_horizontal(padded_profiles[0], H_pad), shape)
    expected = filter_horizontal(profiles[0] - frame_velocity, H)
    response_error = float(np.max(np.abs(response - remove_nyquist(expected))))
    if response_error > 1e-10:
        raise ArithmeticError(f"padding changed the retained filter response by {response_error:g}")

    fields = {}
    heldout = {}
    for stride in strides:
        levels = stencil(padded_profiles, 0, stride)
        rho = stencil(densities, 0, stride)
        widths = (3, 5, 7) if stride == 1 else (3,)
        for width in widths:
            name = f"stride_{stride}_width_{width}"
            print(f"Evaluating {name}", flush=True)
            result = evaluate(levels, rho, dz * stride, pad_spacing, H_pad, vertical=width)
            fields[name] = decompose(_project_result(result, shape))
        height_grid = actual_height + np.arange(-3, 4) * dz * stride
        heldout[str(stride)] = held_out_predictions(stencil(profiles, 0, stride), height_grid)
    baseline = fields["stride_1_width_3"]
    summary = {
        "velocity_file": str(velocity_file), "reference_file": str(reference_file),
        "time_s": float(time), "height_m": actual_height,
        "native_shape": list(native_shape), "analysis_shape": list(shape),
        "source_velocity_dtypes": source_dtypes,
        "horizontal_spacing_m": list(spacing), "native_vertical_spacing_m": dz,
        "strides": list(strides), "H_support_radius_m": float(support_radius),
        "rho_kg_m3": float(densities[0]),
        "comoving_frame_velocity_m_per_s": frame_velocity.tolist(),
        "native_continuity_rms_per_s": _rms(native_chi),
        "padded_filter_response_max_difference_m_per_s": response_error,
        "method": "The same collocated native snapshot and reference density are used "
                  "at every stride. Horizontal Fourier projection precedes analysis "
                  "when the analysis grid is smaller than the native grid; the fixed "
                  "discrete H is defined on the analysis grid and G=H*H. Threefold "
                  "horizontal padding suppresses product aliasing on retained modes. "
                  "Vertical stencils sample the same field at multiples of the native "
                  "spacing; the finest derivative is a proxy, not ground truth. "
                  "All cases use one constant mean-horizontal-wind frame. "
                  "Input values are promoted to float64; source precision cannot be recovered.",
        "withheld_predictions": heldout,
        "variants": {name: summarize(value, baseline) for name, value in fields.items()},
    }
    return summary, fields


def save_plots(summary, fields, output):
    baseline = fields["stride_1_width_3"]
    coarse = fields[f"stride_{max(summary['strides'])}_width_3"]
    extent = (0, summary["analysis_shape"][1] * summary["horizontal_spacing_m"][1] / 1000,
              0, summary["analysis_shape"][0] * summary["horizontal_spacing_m"][0] / 1000)
    maps = (
        (baseline["D_G"], r"$D_G^\rho$"),
        (baseline["pi_H"], r"$\Pi_H$"),
        (baseline["difference"], r"$D_G^\rho-\Pi_H$"),
        (baseline["transport"], r"$\nabla_\rho\cdot J_{G,H}$"),
        (baseline["continuity"], r"$R_\chi$"),
        (coarse["difference"] - baseline["difference"], "Coarsest minus finest difference"),
    )
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharex=True, sharey=True, layout="constrained")
    for index, (ax, (value, title)) in enumerate(zip(axes.flat, maps)):
        limit = float(np.max(np.abs(value)))
        image = ax.imshow(value, origin="lower", extent=extent, cmap="RdBu_r", vmin=-limit, vmax=limit)
        ax.set_title(f"{title}\nRMS {_rms(value):.2e}")
        if index >= 3:
            ax.set_xlabel("y (km)")
        if index % 3 == 0:
            ax.set_ylabel("x (km)")
        fig.colorbar(image, ax=ax, label=r"m$^2$ s$^{-3}$", shrink=0.85)
    fig.suptitle("Same fine MONC field: mean-wind frame; individual colour scales")
    fig.savefig(output / "matched_terms_and_vertical_sensitivity.png", dpi=180)
    fig.savefig(output / "matched_terms_and_vertical_sensitivity.pdf")
    plt.close(fig)

    names = [f"stride_{stride}_width_3" for stride in summary["strides"]]
    dz = summary["native_vertical_spacing_m"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for ax, metric in zip(axes, ("rms", "change_from_baseline_rms")):
        for key, label in (("D_G", r"$D_G^\rho$"), ("pi_H", r"$\Pi_H$"),
                           ("difference", r"$D_G^\rho-\Pi_H$"),
                           ("continuity", r"$R_\chi$")):
            ax.plot([dz * stride for stride in summary["strides"]],
                    [summary["variants"][name][key][metric] for name in names],
                    marker="o", label=label)
        ax.set_xscale("log", base=2)
        ax.set_xticks([dz * stride for stride in summary["strides"]],
                      [f"{dz * stride:g}" for stride in summary["strides"]])
        ax.set_xlabel("Vertical stencil spacing (m)")
        ax.set_ylabel(r"RMS (m$^2$ s$^{-3}$)")
        ax.set_title("Field RMS" if metric == "rms" else "RMS difference from finest")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle("Same field and horizontal filter; three-point vertical derivatives")
    fig.savefig(output / "vertical_resolution_comparison.png", dpi=180)
    fig.savefig(output / "vertical_resolution_comparison.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--velocity-file", required=True, type=Path)
    parser.add_argument("--reference-file", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--time", type=float, default=21600.)
    parser.add_argument("--height", type=float, default=1000.)
    parser.add_argument("--support-radius", type=float, default=800.)
    parser.add_argument("--horizontal-size", type=int, default=256)
    parser.add_argument("--strides", nargs="+", type=int, default=[1, 2, 4, 8])
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    if not args.strides or args.strides[0] != 1 or sorted(set(args.strides)) != args.strides:
        raise ValueError("strides must start at one and be distinct positive increasing integers")
    summary, fields = run(args.velocity_file, args.reference_file, args.time, args.height,
                          args.support_radius, args.horizontal_size, args.strides)
    args.output_dir.mkdir(parents=True)
    with (args.output_dir / "results.json").open("x") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    np.savez_compressed(args.output_dir / "fields.npz", **{
        f"{name}_{key}": value for name, variant in fields.items() for key, value in variant.items()
    })
    save_plots(summary, fields, args.output_dir)
    print(f"Wrote {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
