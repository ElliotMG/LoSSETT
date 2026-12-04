#!/usr/bin/env python3
"""Convert the DYAMOND total-only full-map benchmark to NetCDF or Zarr."""

import argparse
import json
from pathlib import Path

import numpy as np
import xarray as xr

from lossett.calc.group_increments import hydrostatic_radius
from lossett.calc.transfer_output import paired_transfer_dataset, write_transfer_dataset
from tools.benchmark_real_fields import standard_atmosphere


PRESSURE_HPA = np.array([150., 200., 250.])


def load_benchmark_dataset(path, metrics_path):
    """Convert one completed, full-grid benchmark with its archived metrics."""
    path, metrics_path = Path(path), Path(metrics_path)
    with metrics_path.open() as file:
        info = json.load(file)
    with np.load(path, allow_pickle=False) as data:
        values = data["values"]
        mass = data["mass"]
        latitude = data["latitude"]
        longitude = data["longitude"]
        timestamp = np.datetime64(data["time"], "ns")
        support_km = float(data["support_km"])
        source = str(data["source"])
        mode = str(data["mode"])
    if (mode != "total_only" or info["mode"] != mode or info["source"] != source
            or info["support_km"] != support_km or np.datetime64(info["time_utc"], "ns") != timestamp
            or info["grid_shape"] != [len(latitude), len(longitude)]
            or info["row_start"] != 0 or info["row_stop"] != len(latitude)):
        raise ValueError("benchmark map and metrics metadata are inconsistent or incomplete")
    if (info["grid"] not in ("n320", "n640", "n1280") or support_km != 1000
            or timestamp != np.datetime64("2020-09-01T00:00:00", "ns")):
        raise ValueError("map is outside the documented DYAMOND total-only benchmark setup")
    if values.shape != (2, len(latitude), len(longitude)) or mass.shape != values.shape:
        raise ValueError("benchmark map shape is inconsistent with its grid")
    if not np.isfinite(mass).all() or np.max(np.abs(mass - 1)) > 0.01:
        raise ValueError("benchmark kernel mass failed the original 1% tolerance")

    input_attrs = {}
    with xr.open_dataset(source, decode_timedelta=False) as velocity:
        if (np.datetime64(velocity.time.values[0], "ns") != timestamp
                or not np.allclose(velocity.latitude.values, latitude, rtol=0, atol=1e-10)
                or not np.allclose(velocity.longitude.values, longitude, rtol=0, atol=1e-10)
                or not np.isin(PRESSURE_HPA, velocity.pressure.values).all()):
            raise ValueError("velocity source coordinates do not match benchmark metadata")
        for name in ("u", "v", "w"):
            if name not in velocity or set(velocity[name].dims) != {"time", "pressure", "latitude", "longitude"}:
                raise ValueError(f"velocity source does not contain expected {name} field")
        for name in ("pressure", "u", "v", "w"):
            if "units" in velocity[name].attrs:
                input_attrs[f"input_{name}_units"] = str(velocity[name].attrs["units"])
        for key in ("source_file", "filter", "filter_response", "filter_pass_degree", "filter_stop_degree",
                    "pole_treatment", "spherical_transform_library", "native_source_archive", "caveat"):
            if key in velocity.attrs:
                value = velocity.attrs[key]
                input_attrs[f"input_{key}"] = value.item() if isinstance(value, np.generic) else value

    pressure = PRESSURE_HPA * 100
    density, height, gravity = standard_atmosphere(pressure)
    radii = hydrostatic_radius(pressure, density, gravity, 6_371_000. + height[0])
    angular_scale = support_km * 1000 / (4 * radii[1])
    setup = {
        "velocity_source": source,
        "benchmark_map_source": str(path.resolve()),
        "benchmark_metrics_source": str(metrics_path.resolve()),
        "input_grid": info["grid"],
        "calculation_provenance": (
            "Setup reconstructed from the DYAMOND benchmark workflow; exact calculation code revision "
            "was not recorded in the original benchmark files."
        ),
        "diagnostic": "coherent spherical group increments and LES stress-gradient transfer",
        "normalization": "none",
        "fluid": "anelastic",
        "atmosphere_geometry": "deep spherical atmosphere",
        "velocity_convention": (
            "u, v, w interpreted as eastward, northward and physical radial velocity on pressure levels; "
            "upstream archive diagnostic conventions not independently verified"
        ),
        "pressure_surface_approximation": "pressure-level fields treated as reference-radius shell fields",
        "reference_atmosphere": "US Standard Atmosphere below 20 km",
        "gravity_m_s-2": float(gravity),
        "vertical_reconstruction": "three pressure levels; second-order finite differences and hydrostatic conversion",
        "horizontal_derivatives": "finite differences with dedicated pole treatment",
        "quadrature": "spherical cell solid angles and compact-support group fiber moments",
        "quadrature_mass_tolerance": 0.01,
        "pair_backend": "cached latitude-ring geometry and Numba pairwise accumulation",
        "filter_support_definition": "great-circle radius on the central reference shell",
        "output_components": "total only",
        **input_attrs,
    }
    dataset = paired_transfer_dataset(
        values=values[..., None], kernel_mass=mass, latitude=latitude, longitude=longitude,
        time=timestamp, pressure_pa=pressure[1], radius_m=radii[1], mollifier_scale=angular_scale,
        components=("total",), setup=setup,
    )
    dataset = dataset.assign_coords(stencil=np.arange(3))
    dataset["stencil_pressure"] = ("stencil", pressure)
    dataset["stencil_radius"] = ("stencil", radii)
    dataset["reference_density"] = ("stencil", density)
    dataset.stencil_pressure.attrs.update(long_name="pressure levels used in vertical reconstruction", units="Pa")
    dataset.stencil_radius.attrs.update(long_name="reference shell radii used in vertical reconstruction", units="m")
    dataset.reference_density.attrs.update(long_name="reference density at vertical reconstruction levels", units="kg m-3")
    return dataset


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("map", type=Path, help="completed total-only benchmark .npz")
    parser.add_argument("metrics", type=Path, help="matching benchmark .json")
    parser.add_argument("--output", type=Path, nargs="+", required=True, help="new .nc and/or .zarr paths")
    args = parser.parse_args(argv)
    if len(set(args.output)) != len(args.output):
        raise ValueError("output paths must be distinct")
    for path in args.output:
        if path.suffix not in (".nc", ".zarr"):
            raise ValueError(f"unsupported output: {path}")
        if path.exists():
            raise FileExistsError(f"output already exists: {path}")
    dataset = load_benchmark_dataset(args.map, args.metrics)
    for path in args.output:
        write_transfer_dataset(dataset, path)
        with (xr.open_dataset(path) if path.suffix == ".nc" else xr.open_zarr(path)) as saved:
            xr.testing.assert_identical(saved.load(), dataset)
        print(f"Wrote and verified {path}", flush=True)


if __name__ == "__main__":
    main()
