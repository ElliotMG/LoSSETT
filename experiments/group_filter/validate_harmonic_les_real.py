"""Compare harmonic LES with independent pairwise sums at real-field origins."""

import argparse
import json
import os
from pathlib import Path
import socket
import time

import numpy as np
import xarray as xr

from experiments.group_filter.benchmark_fft_map import COMPONENTS
from experiments.group_filter.harmonic_derivatives import spectral_shell_fields
from lossett.calc.compute_group_increments import _solid_angles
from lossett.calc.group_filter import _group_filter_samples, les_transfer_decomposition
from lossett.calc.group_increments import full_velocity_gradient, hydrostatic_radius
from lossett.filtering.group_kernels import mollifier_les_fiber_moments
from tools.benchmark_real_fields import standard_atmosphere


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--harmonic", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--chunk-size", type=int, default=8192)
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
        support = float(result.attrs["g_support_radius_m"])
        harmonic = result.transfer.sel(formulation="les").values
    latitude, longitude = np.deg2rad(field.latitude.values), np.deg2rad(field.longitude.values)
    pressure = np.asarray(field.pressure.values, dtype=float) * 100
    density, height, gravity = standard_atmosphere(pressure)
    radii = hydrostatic_radius(pressure, density, gravity, 6371000. + height[0])
    arrays = [np.asarray(field[name].transpose("pressure", "latitude", "longitude"), dtype=float)
              for name in ("u", "v", "w")]
    shells = [spectral_shell_fields(latitude, longitude, *(value[i] for value in arrays),
                                    radius=radii[i], lmax=lmax) for i in range(3)]
    direction, velocity, horizontal, gradw = shells[1]
    radial = np.gradient(np.stack([shell[1] for shell in shells]), pressure, axis=0, edge_order=2)[1]
    radial *= -density[1] * gravity
    gradient = full_velocity_gradient(direction, velocity, horizontal, gradw, radial, radii[1])
    strain = (gradient + np.swapaxes(gradient, -1, -2)) / 2
    product = velocity[..., :, None] * velocity[..., None, :]
    weights = _solid_angles(latitude, longitude).ravel()
    direction, velocity, product, strain = (item.reshape((-1,) + item.shape[2:])
                                            for item in (direction, velocity, product, strain))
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
        origin = shells[1][0][row, col]
        selected = np.flatnonzero(direction @ origin >= np.cos(2 * scale) - 64 * np.finfo(float).eps)
        if not len(selected):
            raise ValueError("no grid points inside LES filter support")
        filtered = None
        filtered_strain = np.zeros((3, 3))
        for start_index in range(0, len(selected), args.chunk_size):
            indices = selected[start_index:start_index + args.chunk_size]
            moments = mollifier_les_fiber_moments(np.clip(direction[indices] @ origin, -1, 1), scale)
            samples = _group_filter_samples(origin, direction[indices], velocity[indices], product[indices],
                                            weights[indices], *moments)
            strain_samples = _group_filter_samples(origin, direction[indices], velocity[indices], strain[indices],
                                                   weights[indices], *moments)
            if filtered is None:
                filtered = samples
            else:
                for name, value in samples.items():
                    filtered[name] += value
            filtered_strain += strain_samples["tensor"]
        if abs(filtered["kernel_mass"] - 1) > 1e-2:
            raise ValueError("pairwise quadrature under-resolves the LES kernel")
        stress = filtered["tensor"] - np.outer(filtered["vector"], filtered["vector"])
        parts = les_transfer_decomposition(stress, filtered_strain, origin)
        pairwise = np.array([-np.sum(stress * filtered_strain),
                             *(parts[name] for name in COMPONENTS[1:])])
        records.append({"latitude_degrees": float(np.rad2deg(latitude[row])),
                        "longitude_degrees": float(np.rad2deg(longitude[col])),
                        "selected_targets": len(selected), "pairwise": pairwise.tolist(),
                        "harmonic": harmonic[row, col].tolist(),
                        "difference": (harmonic[row, col] - pairwise).tolist(),
                        "pairwise_kernel_mass": float(filtered["kernel_mass"])})
        print(f"validated {records[-1]['latitude_degrees']:.3f}, {records[-1]['longitude_degrees']:.3f}",
              flush=True)
    output = {"input": str(args.input), "harmonic": str(args.harmonic), "lmax": lmax,
              "g_support_m": support, "component_order": list(COMPONENTS), "origins": records,
              "elapsed_seconds": time.perf_counter() - start, "host": socket.gethostname(),
              "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
              "note": "The input projection and spectral derivatives match. Pairwise filters the input "
                      "strain directly, while harmonic differentiates the filtered vector; cell quadrature "
                      "and native-grid products also differ from harmonic dealiased projected products."}
    with args.output.open("x") as stream:
        json.dump(output, stream, indent=2)
        stream.write("\n")
    print(json.dumps(output, indent=2), flush=True)


if __name__ == "__main__":
    main()
