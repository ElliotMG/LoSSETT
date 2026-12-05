"""Recompute real harmonic LES on a nested grid with fixed input bandwidth."""

import argparse
import json
import os
from pathlib import Path
import socket
import time

import numpy as np
import xarray as xr

from experiments.group_filter.harmonic_les_filter import calculate_les
from experiments.group_filter.harmonic_vector_filter import _filter_spin
from lossett.calc.group_increments import hydrostatic_radius
from tools.benchmark_real_fields import standard_atmosphere


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--harmonic", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--factor", type=int, default=2)
    args = parser.parse_args()
    if args.factor < 2:
        raise ValueError("refinement factor must be at least two")
    if args.output.exists():
        raise FileExistsError(args.output)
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
        reference = result.transfer.values
        reference_vector = result.filtered_velocity.values
        reference_tensor = result.filtered_velocity_product.values
    lat, lon = np.deg2rad(field.latitude.values), np.deg2rad(field.longitude.values)
    fine_lat = np.linspace(-np.pi / 2, np.pi / 2, args.factor * (len(lat) - 1) + 1)
    fine_lon = lon[0] + np.arange(args.factor * len(lon)) * 2 * np.pi / (args.factor * len(lon))
    fine_grid, unity = (fine_lat, fine_lon), np.ones(lmax + 1)
    fields = [np.asarray(field[name].transpose("pressure", "latitude", "longitude"), dtype=float)
              for name in ("u", "v", "w")]
    refined = [[], [], []]
    for level in range(3):
        tangent = _filter_spin(np.stack((-fields[1][level], fields[0][level])), 1, unity,
                               lat, lon, lmax, 1, output_grid=fine_grid)
        radial = _filter_spin(fields[2][level][None], 0, unity, lat, lon, lmax, 1, output_grid=fine_grid)[0]
        for collection, value in zip(refined, (tangent[1], -tangent[0], radial)):
            collection.append(value)
    pressure = np.asarray(field.pressure.values, dtype=float) * 100
    density, height, gravity = standard_atmosphere(pressure)
    radii = hydrostatic_radius(pressure, density, gravity, 6371000. + height[0])
    transfer, vector, tensor = calculate_les(
        fine_lat, fine_lon, radii, pressure, density, gravity, *(np.stack(item) for item in refined),
        support / (4 * radii[1]), lmax=lmax)
    differences = {"transfer": transfer[::args.factor, ::args.factor] - reference,
                   "filtered_velocity": vector[:, ::args.factor, ::args.factor] - reference_vector,
                   "filtered_tensor": tensor[::args.factor, ::args.factor] - reference_tensor}
    if not all(np.isfinite(value).all() for value in differences.values()):
        raise ArithmeticError("nonfinite nested-grid difference")
    metrics = {name: {"max_abs": float(np.max(np.abs(value))), "rms": float(np.sqrt(np.mean(value**2)))}
               for name, value in differences.items()}
    metrics["transfer_by_component_max_abs"] = np.max(np.abs(differences["transfer"]), axis=(0, 1)).tolist()
    output = {"input": str(args.input), "harmonic": str(args.harmonic), "lmax": lmax,
              "factor": args.factor, "coarse_grid_shape": [len(lat), len(lon)],
              "refined_grid_shape": [len(fine_lat), len(fine_lon)], "g_support_m": support,
              "metrics": metrics, "elapsed_seconds": time.perf_counter() - start,
              "host": socket.gethostname(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
              "note": "The original velocity is projected at a fixed bandlimit and resynthesized "
                      "on the nested grid; this is not an increase in input information."}
    with args.output.open("x") as stream:
        json.dump(output, stream, indent=2)
        stream.write("\n")
    print(json.dumps(output, indent=2), flush=True)


if __name__ == "__main__":
    main()
