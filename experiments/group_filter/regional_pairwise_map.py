"""Produce a regional subset of a globally filtered, decomposed pairwise map.

The calculator module is supplied separately on PYTHONPATH and must expose
CombinedMapCalculator, as in the existing combined optimisation pilot.
"""

import argparse
import importlib
from pathlib import Path
import time

import numpy as np
import xarray as xr


COMPONENTS = ("total", "horizontal_isotropic", "horizontal_deviatoric", "vertical_normal", "mixed")
FORMULATIONS = ("increment", "les")
BLOCKS = 8


def region_indices(latitude, longitude):
    latitude = np.asarray(latitude)
    signed_longitude = (np.asarray(longitude) + 180) % 360 - 180
    rows = np.flatnonzero((latitude >= 30 - 1e-10) & (latitude <= 70 + 1e-10))
    cols = np.flatnonzero((signed_longitude >= -130 - 1e-10) & (signed_longitude <= 30 + 1e-10))
    cols = cols[np.argsort(signed_longitude[cols])]
    if not len(rows) or not len(cols):
        raise ValueError("the grid has no points in the requested region")
    return rows, cols, signed_longitude[cols]


def calculate(calc, rows, cols):
    values = np.empty((2, len(rows), len(cols), len(COMPONENTS)))
    masses = np.empty((2, len(rows), len(cols)))
    for i, row_value in enumerate(rows):
        row = int(row_value)
        for j, col_value in enumerate(cols):
            col = int(col_value)
            for method_index, method in enumerate((calc.increment_at, calc.les_at)):
                value, mass = method(row, col, decomposition=True)
                if (value.shape != (5,) or not np.isfinite(value).all() or not np.isfinite(mass)
                        or abs(mass - 1) > calc.quadrature_tolerance
                        or not np.isclose(value[0], value[1:].sum(), rtol=1e-10, atol=1e-14)):
                    raise ArithmeticError(f"invalid result at row {row}, column {col}, method {method_index}")
                values[method_index, i, j] = value
                masses[method_index, i, j] = mass
        print(f"row {row}: {i + 1}/{len(rows)}", flush=True)
    return values, masses


def run(args):
    from_module = importlib.import_module(args.calculator_module)
    calc = from_module.CombinedMapCalculator(args.input, 1000.)
    latitude = np.rad2deg(calc.latitude)
    longitude = np.rad2deg(calc.longitude)
    rows, cols, signed_lon = region_indices(latitude, longitude)
    rows = np.array_split(rows, BLOCKS)[args.block]
    if args.smoke:
        rows, cols, signed_lon = rows[:1], cols[:3], signed_lon[:3]
    if len(rows) == 0:
        raise ValueError("block has no latitude rows")
    with xr.open_dataset(args.reference) as reference:
        np.testing.assert_allclose(latitude[rows], reference.latitude.values[rows], rtol=0, atol=1e-10)
        np.testing.assert_allclose(longitude[cols], reference.longitude.values[cols], rtol=0, atol=1e-10)
        if (reference.attrs["input_grid"] != "n1280" or reference.attrs["normalization"] != "none"
                or Path(reference.attrs["velocity_source"]).resolve() != args.input.resolve()
                or not np.isclose(float(reference.g_support_radius_m.values[0, 0]), 1_000_000.,
                                  rtol=0, atol=1e-6)
                or float(reference.pressure.values[0]) != 20_000.
                or np.datetime64(reference.time.values[0], "ns") != np.datetime64(calc.field.time.values, "ns")):
            raise ValueError("reference metadata does not match the regional workload")
        selector = dict(time=0, pressure=0, mollifier_scale=0, latitude=rows, longitude=cols)
        expected = reference.transfer.isel(component=0, **selector).values
        expected_mass = reference.kernel_mass.isel(**selector).values
    start = time.perf_counter()
    values, masses = calculate(calc, rows, cols)
    np.testing.assert_allclose(values[..., 0], expected, rtol=2e-8, atol=1e-14)
    np.testing.assert_allclose(masses, expected_mass, rtol=0, atol=1e-12)
    output = args.output_dir / ("smoke.nc" if args.smoke else f"part_{args.block:02d}.nc")
    dataset = xr.Dataset(
        {"transfer": (("formulation", "latitude", "longitude", "component"), values,
                      {"units": "m2 s-3", "sign_convention": "positive is downscale"}),
         "kernel_mass": (("formulation", "latitude", "longitude"), masses, {"units": "1"})},
        coords={"formulation": list(FORMULATIONS), "latitude": latitude[rows], "longitude": signed_lon,
                "component": list(COMPONENTS)},
        attrs={"source": str(args.input.resolve()), "reference": str(args.reference.resolve()),
               "time_utc": str(calc.field.time.values), "pressure_pa": 20_000.,
               "g_support_radius_m": 1_000_000., "normalization": "none",
               "domain": "30-70 N, 130 W-30 E; output origins only; global filter support",
               "vertical_reconstruction": "150/200/250 hPa; standard atmosphere; pressure surfaces as reference-radius shells",
               "component_comparison": "increment and LES components are not generally termwise equivalent",
               "calculator_module": args.calculator_module,
               "max_total_difference_vs_reference": float(np.max(np.abs(values[..., 0] - expected))),
               "max_mass_difference_vs_reference": float(np.max(np.abs(masses - expected_mass))),
               "compute_wall_seconds": time.perf_counter() - start},
    )
    dataset.latitude.attrs["units"] = "degrees_north"
    dataset.longitude.attrs["units"] = "degrees_east"
    dataset.to_netcdf(output, mode="x")
    with xr.open_dataset(output) as saved:
        np.testing.assert_array_equal(saved.transfer.values, values)
        np.testing.assert_array_equal(saved.kernel_mass.values, masses)
    print(f"Validated and wrote {output}", flush=True)


def assemble(args):
    output = args.output_dir / "n1280_200hpa_1000km_decomposed.nc"
    if output.exists():
        raise FileExistsError(output)
    pieces = []
    for block in range(BLOCKS):
        with xr.open_dataset(args.output_dir / f"part_{block:02d}.nc") as part:
            pieces.append(part.load())
    for part in pieces[1:]:
        for coord in ("longitude", "formulation", "component"):
            np.testing.assert_array_equal(part[coord].values, pieces[0][coord].values)
        for attr in ("source", "reference", "time_utc", "pressure_pa", "g_support_radius_m",
                     "normalization", "calculator_module"):
            if part.attrs[attr] != pieces[0].attrs[attr]:
                raise ValueError(f"block metadata differs: {attr}")
    result = xr.concat(pieces, dim="latitude", combine_attrs="override")
    with xr.open_dataset(args.input) as source:
        expected_rows, _, _ = region_indices(source.latitude.values, source.longitude.values)
        np.testing.assert_allclose(result.latitude.values, source.latitude.values[expected_rows],
                                   rtol=0, atol=1e-10)
    if np.any(np.diff(result.latitude.values) <= 0):
        raise ValueError("latitude blocks overlap or are out of order")
    for name in ("max_total_difference_vs_reference", "max_mass_difference_vs_reference"):
        result.attrs[name] = max(part.attrs[name] for part in pieces)
    result.attrs["compute_wall_seconds_sum_across_blocks"] = sum(
        part.attrs["compute_wall_seconds"] for part in pieces)
    del result.attrs["compute_wall_seconds"]
    result.to_netcdf(output, mode="x")
    with xr.open_dataset(output) as saved:
        np.testing.assert_array_equal(saved.transfer.values, result.transfer.values)
        np.testing.assert_array_equal(saved.kernel_mass.values, result.kernel_mass.values)
    print(f"Verified and wrote {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--calculator-module", default="combined_map_pilot")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--block", type=int, choices=range(BLOCKS))
    group.add_argument("--assemble", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke and args.assemble:
        parser.error("--smoke requires --block")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / ("smoke.nc" if args.smoke else
                                "n1280_200hpa_1000km_decomposed.nc" if args.assemble else
                                f"part_{args.block:02d}.nc")
    if output.exists():
        raise FileExistsError(output)
    assemble(args) if args.assemble else run(args)


if __name__ == "__main__":
    main()
