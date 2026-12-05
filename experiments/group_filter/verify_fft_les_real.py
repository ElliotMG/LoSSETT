"""Verify sampled real-data FFT LES moments and transfers against pairwise results."""

import argparse
import json
from pathlib import Path

import numpy as np
import xarray as xr

from experiments.group_filter.disk_group_fft import build_kernels
from experiments.group_filter.fft_les_filter import evaluate_les_row, prepare_les_fields, reconstruct_les
from lossett.calc.compute_group_increments import _solid_angles
from lossett.calc.group_filter import group_filter_shell
from lossett.calc.group_increments import hydrostatic_radius, latlon_shell_fields
from tools.benchmark_real_fields import standard_atmosphere


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    with xr.open_dataset(args.input, decode_timedelta=False) as dataset:
        field = dataset.sel(pressure=[150., 200., 250.]).isel(time=0).load()
    pressure = np.asarray(field.pressure.values, dtype=float) * 100
    density, height, gravity = standard_atmosphere(pressure)
    radii = hydrostatic_radius(pressure, density, gravity, 6371000. + height[0])
    latitude = np.deg2rad(field.latitude.values)
    longitude = np.deg2rad(field.longitude.values)
    arrays = [np.asarray(field[name].transpose("pressure", "latitude", "longitude"), dtype=float)
              for name in ("u", "v", "w")]
    shells = [latlon_shell_fields(latitude, longitude, *(array[level] for array in arrays),
                                  radius=radii[level]) for level in range(3)]
    points = shells[0][0]
    weights = _solid_angles(latitude, longitude)
    nlat, nlon = len(latitude), len(longitude)
    scale = 1_000_000 / (4 * radii[1])
    rows = (0, 1, nlat // 2, nlat - 2, nlat - 1)
    cols = (0, nlon // 4, nlon - 1)
    needed_rows = sorted({max(0, min(nlat - 1, row + offset))
                          for row in rows for offset in (-1, 0, 1)})
    spectra = [prepare_les_fields(latitude, longitude, shell[1], weights) for shell in shells]
    vectors = np.zeros((3, nlat, nlon, 3))
    tensors = np.zeros((nlat, nlon, 3, 3))
    masses = np.zeros((nlat, nlon))
    max_vector_error = max_tensor_error = max_mass_error = 0.
    for row in needed_rows:
        targets, kernels = build_kernels(latitude, nlon, row, scale, filter_kind="les")
        for level, fields in enumerate(spectra):
            vector, tensor, mass = evaluate_les_row(fields, row, targets, kernels)
            vectors[level, row] = vector
            if level == 1:
                tensors[row], masses[row] = tensor, mass
            if row not in rows:
                continue
            for col in cols:
                origin = points[row, col]
                velocity = shells[level][1].reshape(-1, 3)
                reference = group_filter_shell(
                    origin, points.reshape(-1, 3), velocity,
                    velocity[:, :, None] * velocity[:, None, :], weights.ravel(),
                    mollifier_scale=scale, quadrature_tolerance=0.01, normalization="none")
                np.testing.assert_allclose(vector[col], reference["vector"], rtol=2e-8, atol=1e-10)
                np.testing.assert_allclose(tensor[col], reference["tensor"], rtol=2e-8, atol=1e-9)
                np.testing.assert_allclose(mass[col], reference["kernel_mass"], rtol=0, atol=1e-12)
                max_vector_error = max(max_vector_error, float(np.max(np.abs(vector[col] - reference["vector"]))))
                max_tensor_error = max(max_tensor_error, float(np.max(np.abs(tensor[col] - reference["tensor"]))))
                max_mass_error = max(max_mass_error, abs(float(mass[col] - reference["kernel_mass"])))
        print(f"row {row}: FFT LES filtering complete", flush=True)
    transfers = reconstruct_les(latitude, longitude, radii, pressure, density, gravity, vectors, tensors)
    component_error = np.zeros(5)
    with xr.open_dataset(args.reference) as reference:
        np.testing.assert_allclose(field.latitude.values, reference.latitude.values, rtol=0, atol=1e-10)
        np.testing.assert_allclose(field.longitude.values, reference.longitude.values, rtol=0, atol=1e-10)
        if (np.datetime64(field.time.values, "ns") != np.datetime64(reference.attrs["time_utc"], "ns")
                or reference.attrs["pressure_pa"] != pressure[1]
                or reference.attrs["g_support_radius_m"] != 1_000_000
                or reference.attrs["normalization"] != "none"
                or args.input.resolve() != Path(reference.attrs["source"]).resolve()):
            raise ValueError("reference metadata does not match the sampled FFT workload")
        expected = reference.transfer.sel(formulation="les").values
        expected_mass = reference.kernel_mass.sel(formulation="les").values
        for row in rows:
            for col in cols:
                # The reference stores one pole value at every longitude.
                value = transfers[row, 0] if row in (0, nlat - 1) else transfers[row, col]
                np.testing.assert_allclose(value, expected[row, col], rtol=2e-8, atol=1e-14)
                np.testing.assert_allclose(masses[row, col], expected_mass[row, col], rtol=0, atol=1e-12)
                component_error = np.maximum(component_error, np.abs(value - expected[row, col]))
    result = {"rows": list(rows), "columns": list(cols), "support_km": 1000,
              "max_vector_absolute_difference": max_vector_error,
              "max_tensor_absolute_difference": max_tensor_error,
              "max_mass_absolute_difference": max_mass_error,
              "max_transfer_absolute_difference_by_component": component_error.tolist(),
              "scope": "Sampled origins; FFT LES moments versus direct pairwise filters and "
                       "reconstructed transfers versus the independent pairwise full map."}
    with args.output.open("x") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
