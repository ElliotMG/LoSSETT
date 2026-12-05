"""Compare FFT quadratures against harmonic filtered fields on selected rings."""

import argparse
import json
import os
from pathlib import Path
import socket
import time

import ducc0
import numpy as np
import xarray as xr

from experiments.group_filter.disk_group_fft import build_kernels
from experiments.group_filter.fft_les_filter import evaluate_les_row, prepare_les_fields
from experiments.group_filter.harmonic_vector_filter import _basis
from lossett.calc.compute_group_increments import _solid_angles
from lossett.calc.group_increments import hydrostatic_radius
from tools.benchmark_real_fields import standard_atmosphere


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--harmonic", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    start = time.perf_counter()
    with xr.open_dataset(args.input) as source, xr.open_dataset(args.harmonic) as harmonic:
        if args.input.resolve() != Path(harmonic.attrs["source"]).resolve():
            raise ValueError("harmonic output uses a different input")
        for coordinate in ("latitude", "longitude"):
            np.testing.assert_array_equal(source[coordinate].values, harmonic[coordinate].values)
        if (np.datetime64(source.time.values[0], "ns") != np.datetime64(harmonic.attrs["time_utc"], "ns")
                or harmonic.attrs["pressure_pa"] != 20000.):
            raise ValueError("harmonic output uses a different snapshot or pressure")
        latitude, longitude = np.deg2rad(source.latitude.values), np.deg2rad(source.longitude.values)
        field = source.sel(pressure=200.).isel(time=0).load()
        wind = [field[name].transpose("latitude", "longitude").values for name in ("u", "v", "w")]
        reference_vector = harmonic.filtered_velocity.sel(pressure=200.).transpose(
            "latitude", "longitude", "cartesian").values
        reference_tensor = harmonic.filtered_velocity_product.transpose(
            "latitude", "longitude", "cartesian", "cartesian_column").values
        support = float(harmonic.attrs["g_support_radius_m"])
    if not all(np.isfinite(value).all() for value in (*wind, reference_vector, reference_tensor)):
        raise ValueError("input and reference fields must be finite")
    pressure = np.array([15000., 20000., 25000.])
    density, height, gravity = standard_atmosphere(pressure)
    radii = hydrostatic_radius(pressure, density, gravity, 6371000. + height[0])
    scale = support / (4 * radii[1])
    theta, east, normal = _basis(latitude, longitude)
    velocity = wind[0][..., None] * east - wind[1][..., None] * theta + wind[2][..., None] * normal
    shape = (len(latitude), len(longitude))
    weights = {"cell": _solid_angles(latitude, longitude),
               "clenshaw_curtis": np.broadcast_to(
                   ducc0.sht.get_gridweights("CC", len(latitude))[::-1, None] / len(longitude), shape)}
    fields = {name: prepare_les_fields(latitude, longitude, velocity, weight)
              for name, weight in weights.items()}
    requested = (-90., -87., -45., 0., 45., 87., 90.)
    rows = sorted({int(np.argmin(np.abs(latitude - np.deg2rad(value)))) for value in requested})
    results = []
    for row in rows:
        targets, kernels = build_kernels(latitude, len(longitude), row, scale, filter_kind="les")
        calculated = {name: evaluate_les_row(value, row, targets, kernels)
                      for name, value in fields.items()}
        record = {"latitude_degrees": float(np.rad2deg(latitude[row]))}
        for name, (vector, tensor, mass) in calculated.items():
            record[name] = {
                "max_vector_abs_vs_harmonic_m_s": float(np.max(np.abs(vector - reference_vector[row]))),
                "max_tensor_abs_vs_harmonic_m2_s2": float(np.max(np.abs(tensor - reference_tensor[row]))),
                "max_mass_abs_deviation": float(np.max(np.abs(mass - 1))),
            }
        record["cell_vs_cc"] = {
            "max_vector_abs_m_s": float(np.max(np.abs(calculated["cell"][0] - calculated["clenshaw_curtis"][0]))),
            "max_tensor_abs_m2_s2": float(np.max(np.abs(calculated["cell"][1] - calculated["clenshaw_curtis"][1]))),
        }
        results.append(record)
    output = {"source": str(args.input), "harmonic": str(args.harmonic),
              "g_support_m": support, "rows": results, "elapsed_seconds": time.perf_counter() - start,
              "host": socket.gethostname(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
              "note": "The two FFT quadratures use identical native-grid inputs; differences from the harmonic "
                      "field additionally include spectral projection and native-grid product aliasing."}
    with args.output.open("x") as stream:
        json.dump(output, stream, indent=2)
        stream.write("\n")
    print(json.dumps(output, indent=2), flush=True)


if __name__ == "__main__":
    main()
