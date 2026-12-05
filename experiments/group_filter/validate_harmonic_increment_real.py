"""Compare harmonic increments with independent pairwise sums at real-field origins."""

import argparse
import json
import os
from pathlib import Path
import socket
import time

import numpy as np
import xarray as xr

from experiments.group_filter.benchmark_fft_map import COMPONENTS
from experiments.group_filter.fft_increment_split import reconstruct_increment
from experiments.group_filter.harmonic_derivatives import spectral_shell_fields
from lossett.calc.compute_group_increments import _solid_angles
from lossett.calc.group_increments import _group_increment_shell, _validate_group_targets, hydrostatic_radius
from lossett.filtering.group_kernels import mollifier_fiber_moments_quadrature
from tools.benchmark_real_fields import standard_atmosphere


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--harmonic", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--chunk-size", type=int, default=16384)
    parser.add_argument("--origin", type=float, nargs=2, action="append", metavar=("LAT", "LON"),
                        help="sample origin in degrees; may be supplied more than once")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.chunk_size < 1:
        raise ValueError("chunk size must be positive")
    start = time.perf_counter()
    with xr.open_dataset(args.input, decode_timedelta=False) as source, xr.open_dataset(args.harmonic) as result:
        field = source.sel(pressure=[150., 200., 250.]).isel(time=0).load()
        if (Path(result.attrs["source"]).resolve() != args.input.resolve()
                or np.datetime64(result.attrs["time_utc"], "ns") != np.datetime64(field.time.values, "ns")
                or result.attrs["pressure_pa"] != 20000.
                or result.attrs["horizontal_derivatives"] != "spectral"):
            raise ValueError("harmonic output uses a different input, time, pressure or derivative")
        for coordinate in ("latitude", "longitude"):
            np.testing.assert_array_equal(field[coordinate].values, result[coordinate].values)
        lmax = int(result.attrs["input_projection_lmax"])
        if "increment_output_projection_lmax" in result.attrs:
            output_lmax = result.attrs["increment_output_projection_lmax"]
        else:
            output_lmax = result.attrs["output_projection_lmax"]
        if output_lmax != lmax:
            raise ValueError("expected harmonic moments through the input degree")
        support = float(result.attrs["g_support_radius_m"])
        harmonic = result.transfer.sel(formulation="increment").values
    latitude, longitude = np.deg2rad(field.latitude.values), np.deg2rad(field.longitude.values)
    pressure = np.asarray(field.pressure.values, dtype=float) * 100
    density, height, gravity = standard_atmosphere(pressure)
    radii = hydrostatic_radius(pressure, density, gravity, 6371000. + height[0])
    arrays = [np.asarray(field[name].transpose("pressure", "latitude", "longitude"), dtype=float)
              for name in ("u", "v", "w")]
    shells = [spectral_shell_fields(latitude, longitude, *(value[i] for value in arrays),
                                    radius=radii[i], lmax=lmax) for i in range(3)]
    weights = _solid_angles(latitude, longitude).ravel()
    flat = [(direction.reshape(-1, 3), velocity.reshape(-1, 3), grad.reshape(-1, 3, 3), gradw.reshape(-1, 3))
            for direction, velocity, grad, gradw in shells]
    for direction, velocity, grad, gradw in flat:
        _validate_group_targets(direction, velocity, grad, gradw, weights)
    scale = support / (4 * radii[1])
    records = []
    origins = args.origin or ((-34.5, -70.875), (0., 0.), (45., -45.),
                              (87., 0.), (-90., 0.), (90., 0.))
    for target_lat, target_lon in origins:
        if not np.isfinite(target_lat) or not np.isfinite(target_lon) or abs(target_lat) > 90:
            raise ValueError("sample origins must be finite and latitude must be between -90 and 90 degrees")
        row = int(np.argmin(np.abs(latitude - np.deg2rad(target_lat))))
        delta = np.angle(np.exp(1j * (longitude - np.deg2rad(target_lon))))
        col = int(np.argmin(np.abs(delta)))
        origin = shells[0][0][row, col]
        direction = flat[0][0]
        selected = np.flatnonzero(direction @ origin >= np.cos(min(4 * scale, np.pi)) - 64 * np.finfo(float).eps)
        if not len(selected):
            raise ValueError("no grid points inside filter support")
        levels = [None, None, None]
        for start_index in range(0, len(selected), args.chunk_size):
            indices = selected[start_index:start_index + args.chunk_size]
            mu = np.clip(direction[indices] @ origin, -1, 1)
            fiber_moments = mollifier_fiber_moments_quadrature(mu, scale)
            for level, (direction, velocity, grad, gradw) in enumerate(flat):
                value = _group_increment_shell(
                    origin, shells[level][1][row, col], direction[indices], velocity[indices], grad[indices],
                    gradw[indices], weights[indices], radius=radii[level], heat_time=None, mollifier_scale=scale,
                    atmosphere="deep", fiber_tolerance=1e-9, fiber_moments=fiber_moments,
                    targets_validated=True, decomposition=True)
                if levels[level] is None:
                    levels[level] = value
                else:
                    for name, item in value.items():
                        levels[level][name] += item
        if any(abs(value["kernel_mass"] - 1) > 1e-2 for value in levels):
            raise ValueError("pairwise quadrature under-resolves the increment kernel")
        raw = np.array([[value["horizontal"], value["structure"], value["vertical_flux"],
                         *value["mixed_moment"], value["kernel_mass"]] for value in levels])
        split = np.array([[value["horizontal_isotropic"], value["horizontal_mixed"],
                           value["structure_horizontal"], value["structure_vertical"],
                           value["vertical_flux_normal"], value["vertical_flux_mixed"]] for value in levels])
        pairwise = reconstruct_increment(
            origin, np.stack([shell[1][row, col] for shell in shells]), pressure, radii, raw, split,
            coordinate_type="pressure", fluid="anelastic", reference_density=density, gravity=gravity)
        records.append({"latitude_degrees": float(np.rad2deg(latitude[row])),
                        "longitude_degrees": float(np.rad2deg(longitude[col])),
                        "selected_targets": len(selected), "pairwise": pairwise.tolist(),
                        "harmonic": harmonic[row, col].tolist(),
                        "difference": (harmonic[row, col] - pairwise).tolist(),
                        "pairwise_kernel_mass": float(raw[1, 6])})
        print(f"validated {records[-1]['latitude_degrees']:.3f}, {records[-1]['longitude_degrees']:.3f}",
              flush=True)
    output = {"input": str(args.input), "harmonic": str(args.harmonic), "lmax": lmax,
              "g_support_m": support, "component_order": list(COMPONENTS), "origins": records,
              "elapsed_seconds": time.perf_counter() - start, "host": socket.gethostname(),
              "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
              "note": "The input projection and spectral derivatives match; pairwise uses physical-space "
                      "kernel-moment quadrature, cell quadrature and native-grid products; harmonic uses "
                      "dealiased projected products."}
    with args.output.open("x") as stream:
        json.dump(output, stream, indent=2)
        stream.write("\n")
    print(json.dumps(output, indent=2), flush=True)


if __name__ == "__main__":
    main()
