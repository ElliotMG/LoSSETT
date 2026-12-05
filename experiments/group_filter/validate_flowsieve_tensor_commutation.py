"""Test FlowSieve tensor-divergence commutation on manufactured fields.

The supplied FlowSieve executable must use the matched compact mollifier and
enable its horizontal tensor Helmholtz output. Each run needs a fresh directory
on a filesystem supporting parallel NetCDF writes.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import xarray as xr

from experiments.group_filter.harmonic_vector_filter import _response


RADIUS = 6_371_000.0
SUPPORT = 10_000_000.0
CASES = ("isotropic", "spheroidal", "toroidal")


def manufactured(case, latitude, longitude):
    """Return tensor potentials, divergence potentials and exact divergence."""
    lat, lon = np.meshgrid(latitude, longitude, indexing="ij")
    s, c = np.sin(lat), np.cos(lat)
    zeros = np.zeros_like(lat)
    if case == "isotropic":
        return (100*s, zeros, zeros, 100*s, zeros, zeros, 100*c/RADIUS, 1)
    if case == "spheroidal":
        return (100*s*s, -50*c*c, zeros, 150*c*c, zeros,
                zeros, -300*s*c/RADIUS, 2)
    if case == "toroidal":
        wave = np.sin(2*lon)
        return (zeros, zeros, 100*c*c*wave, zeros, -200*c*c*wave,
                -400*s*c*wave/RADIUS, -400*c*np.cos(2*lon)/RADIUS, 2)
    raise ValueError(f"unknown case: {case}")


def create_input(case, step, path):
    if not np.isfinite(step) or step <= 0:
        raise ValueError("step must be positive and finite")
    nlon, nlat = round(360 / step), round(180 / step)
    if not np.isclose(nlon*step, 360) or not np.isclose(nlat*step, 180):
        raise ValueError("step must divide both 180 and 360 degrees")
    lat = np.linspace(-90, 90, nlat + 1)[1:-1]
    lon = np.arange(nlon) * step
    fields = manufactured(case, np.deg2rad(lat), np.deg2rad(lon))
    fr, fp, ft, phi, psi, _, v, _ = fields
    values = {"uiuj_F_r": fr, "uiuj_F_Phi": fp, "uiuj_F_Psi": ft,
              "Phi": phi, "Psi": psi, "u_lat": v}
    data = xr.Dataset(
        {name: (("time", "depth", "latitude", "longitude"), field[None, None])
         for name, field in values.items()},
        coords={"time": [0.], "depth": [0.], "latitude": lat, "longitude": lon},
        attrs={"description": f"{case} tensor and its analytic covariant divergence"},
    )
    data.to_netcdf(path, mode="x", encoding={name: {"_FillValue": 1e100} for name in values})


def central_difference(values, spacing, axis):
    if axis == 1:
        return (np.roll(values, 2, axis=1) - 8*np.roll(values, 1, axis=1)
                + 8*np.roll(values, -1, axis=1) - np.roll(values, -2, axis=1)) / (12*spacing)
    result = np.full_like(values, np.nan)
    result[2:-2] = (values[:-4] - 8*values[1:-3] + 8*values[3:-1] - values[4:]) / (12*spacing)
    return result


def measure(path, case, latitude_limit=75):
    with xr.open_dataset(path) as opened:
        data = opened.load()
    lat, lon = np.deg2rad(data.latitude.values), np.deg2rad(data.longitude.values)
    if len(lat) < 7 or len(lon) < 5:
        raise ValueError("grid too small for fourth-order differences")
    dlat, dlon = lat[1]-lat[0], lon[1]-lon[0]
    np.testing.assert_allclose(np.diff(lat), dlat, rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(np.diff(lon), dlon, rtol=1e-8, atol=1e-12)

    def field(name):
        return np.asarray(data[name].isel(time=0, depth=0))

    ee, en, nn = field("coarse_uu"), field("coarse_uv"), field("coarse_vv")
    cos = np.cos(lat)[:, None]
    tan = np.tan(lat)[:, None]
    div_e = (central_difference(ee, dlon, 1)/cos + central_difference(en, dlat, 0)
             - 2*tan*en)/RADIUS
    div_n = (central_difference(en, dlon, 1)/cos + central_difference(nn, dlat, 0)
             + tan*(ee-nn))/RADIUS
    filtered_e = field("u_lon_tor") + field("u_lon_pot")
    filtered_n = field("u_lat_tor") + field("u_lat_pot")
    _, _, _, _, _, exact_e, exact_n, degree = manufactured(case, lat, lon)
    multiplier = _response(SUPPORT/(4*RADIUS), degree, "les")[degree]
    if not np.isfinite(latitude_limit) or not 0 < latitude_limit < 90:
        raise ValueError("latitude limit must be between 0 and 90 degrees")
    mask = np.abs(np.rad2deg(lat)) <= latitude_limit
    if np.flatnonzero(mask)[0] < 2 or np.flatnonzero(mask)[-1] >= len(lat)-2:
        raise ValueError("comparison latitude range lacks a full difference stencil")
    weights = np.cos(lat[mask])[:, None] * np.ones(len(lon))

    def vector_rms(east, north):
        if not np.isfinite(east[mask]).all() or not np.isfinite(north[mask]).all():
            raise ValueError("nonfinite data in comparison region")
        return float(np.sqrt(np.sum(weights*(east[mask]**2 + north[mask]**2))/weights.sum()))

    signal = vector_rms(multiplier*exact_e, multiplier*exact_n)
    if signal <= 0:
        raise ValueError("manufactured filtered divergence has zero RMS")
    return {
        "analytic_filtered_divergence_rms": signal,
        "divergence_after_tensor_filter_error_rms": vector_rms(
            div_e-multiplier*exact_e, div_n-multiplier*exact_n),
        "filtered_divergence_error_rms": vector_rms(
            filtered_e-multiplier*exact_e, filtered_n-multiplier*exact_n),
        "commutator_rms": vector_rms(div_e-filtered_e, div_n-filtered_n),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--step-degrees", type=float, required=True)
    parser.add_argument("--flowsieve", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-relative-error", type=float,
                        help="fail if commutator RMS exceeds this fraction of the analytic signal RMS")
    args = parser.parse_args()
    if (args.max_relative_error is not None and
            (not np.isfinite(args.max_relative_error) or args.max_relative_error < 0)):
        parser.error("--max-relative-error must be nonnegative and finite")
    executable = args.flowsieve.resolve(strict=True)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    directory = args.output_dir.resolve()
    create_input(args.case, args.step_degrees, directory / "input.nc")
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", UCX_TLS="self,sm")
    command = [str(executable), "--Helmholtz_input_file", "input.nc",
               "--velocity_input_file", "input.nc", "--uiuj_Helmholtz_input_file", "input.nc",
               "--vel_field", "u_lat", "--filter_scales", str(int(SUPPORT))]
    with (directory / "flowsieve.log").open("x") as log:
        subprocess.run(command, cwd=directory, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    output = directory / "filter_10000km.nc"
    result = measure(output, args.case)
    interior = measure(output, args.case, latitude_limit=30)
    result.update(case=args.case, step_degrees=args.step_degrees, g_support_m=SUPPORT,
                  latitude_range_degrees=[-75, 75], interior_30_degrees=interior)
    result["relative_commutator_rms"] = result["commutator_rms"] / result["analytic_filtered_divergence_rms"]
    result["max_relative_error"] = args.max_relative_error
    with (directory / "commutator.json").open("x") as output:
        json.dump(result, output, indent=2)
        output.write("\n")
    print(json.dumps(result, indent=2))
    if args.max_relative_error is not None and result["relative_commutator_rms"] > args.max_relative_error:
        raise SystemExit("tensor-divergence commutator exceeds the requested relative tolerance")


if __name__ == "__main__":
    main()
