"""Compare derivative stencils on the same band-limited filtered real field."""

import argparse
import json
import os
from pathlib import Path
import socket
import time

import numpy as np
import xarray as xr

from experiments.group_filter.harmonic_derivatives import spectral_shell_fields
from experiments.group_filter.harmonic_vector_filter import _basis, _filter_spin
from lossett.calc.group_increments import full_velocity_gradient, latlon_shell_fields


def study(latitude, longitude, vector, lmax, factor):
    latitude, longitude = np.asarray(latitude), np.asarray(longitude)
    if factor not in (1, 2, 4):
        raise ValueError("refinement factor must be 1, 2 or 4")
    theta, east, normal = _basis(latitude, longitude)
    tangent_theta = np.sum(vector * theta, axis=-1)
    tangent_east = np.sum(vector * east, axis=-1)
    radial = np.sum(vector * normal, axis=-1)
    target_lat = np.linspace(-np.pi / 2, np.pi / 2, factor * (len(latitude) - 1) + 1)
    target_lon = longitude[0] + np.arange(factor * len(longitude)) * 2 * np.pi / (factor * len(longitude))
    target_grid = (target_lat, target_lon)
    unity = np.ones(lmax + 1)
    tangent = _filter_spin(np.stack((tangent_theta, tangent_east)), 1, unity,
                           latitude, longitude, lmax, 1, output_grid=target_grid)
    radial = _filter_spin(radial[None], 0, unity, latitude, longitude, lmax, 1, output_grid=target_grid)[0]
    northward, eastward = -tangent[0], tangent[1]
    spectral = spectral_shell_fields(target_lat, target_lon, eastward, northward, radial, radius=1., lmax=lmax)
    finite = latlon_shell_fields(target_lat, target_lon, eastward, northward, radial, radius=1.)
    exact = full_velocity_gradient(*spectral, np.zeros_like(spectral[1]), 1.)
    numerical = full_velocity_gradient(*finite, np.zeros_like(finite[1]), 1.)
    difference = numerical - exact
    nested = difference[::factor, ::factor]
    nested_maximum = np.max(np.abs(nested), axis=(-2, -1))
    row, col = np.unravel_index(np.argmax(nested_maximum), nested_maximum.shape)
    return {
        "factor": factor, "grid_shape": [len(target_lat), len(target_lon)], "lmax": lmax,
        "nested_max_abs": float(nested_maximum[row, col]),
        "nested_rms": float(np.sqrt(np.mean(nested**2))),
        "nested_worst_latitude_degrees": float(np.rad2deg(latitude[row])),
        "nested_worst_longitude_degrees": float(np.rad2deg(longitude[col])),
        "nested_nonpolar_max_abs": float(np.max(np.abs(nested[1:-1]))),
        "nested_spectral_max_abs": float(np.max(np.abs(exact[::factor, ::factor]))),
        "note": "horizontal Cartesian velocity-gradient components on the unit sphere; "
                "nested statistics use precisely the original grid nodes",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--factor", type=int, choices=(1, 2, 4), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    start = time.perf_counter()
    with xr.open_dataset(args.input) as dataset:
        latitude = np.deg2rad(dataset.latitude.values)
        longitude = np.deg2rad(dataset.longitude.values)
        vector = dataset.filtered_velocity.sel(pressure=200.).values
        lmax = int(dataset.attrs["input_projection_lmax"])
    result = study(latitude, longitude, vector, lmax, args.factor)
    result.update({"input": str(args.input), "elapsed_seconds": time.perf_counter() - start,
                   "host": socket.gethostname(), "slurm_job_id": os.environ.get("SLURM_JOB_ID")})
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
