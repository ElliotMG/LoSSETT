"""Compute and assemble one regional n1280 snapshot at three G support radii."""

import argparse
import gc
import importlib
from pathlib import Path
import time

import numpy as np
import xarray as xr

from experiments.group_filter.preprocess_n1280_month import snapshot_and_archive
from experiments.group_filter.regional_pairwise_map import BLOCKS, COMPONENTS, FORMULATIONS, calculate, region_indices


SUPPORT_KM = (250., 500., 1000.)


def block(args):
    expected_time, _ = snapshot_and_archive(args.index, Path("."))
    output = args.root / "parts" / f"{expected_time:%Y%m%dT%H%MZ}" / (
        "smoke.nc" if args.smoke else f"part_{args.block:02d}.nc")
    if output.exists():
        raise FileExistsError(output)
    calculator = importlib.import_module(args.calculator_module)
    original_module = importlib.import_module(args.original_module)
    with xr.open_dataset(args.input) as source:
        rows, cols, longitude = region_indices(source.latitude.values, source.longitude.values)
        latitude = source.latitude.values
        if (len(latitude) != 1921 or len(source.longitude) != 2560
                or np.datetime64(source.time.values[0], "ns") != np.datetime64(expected_time, "ns")):
            raise ValueError("unexpected n1280 grid or snapshot time")
        input_attrs = {key: source.attrs[key] for key in ("filter", "filter_response", "filter_pass_degree",
                                                           "filter_stop_degree", "pole_treatment")
                       if key in source.attrs}
    rows = np.array_split(rows, BLOCKS)[args.block]
    if args.smoke:
        rows, cols, longitude = rows[:1], cols[:3], longitude[:3]
    if not len(rows):
        raise ValueError("block has no latitude rows")
    values, masses, errors, mass_errors = [], [], [], []
    start = time.perf_counter()
    for support in SUPPORT_KM:
        calc = calculator.CombinedMapCalculator(args.input, support)
        np.testing.assert_allclose(np.rad2deg(calc.latitude[rows]), latitude[rows], rtol=0, atol=1e-10)
        result, mass = calculate(calc, rows, cols)
        pressure, radii, density = calc.pressure.copy(), calc.radii.copy(), calc.density.copy()
        gravity = float(calc.gravity)
        del calc
        gc.collect()
        original = original_module.MeasuredMapCalculator(args.input, support)
        max_error = max_mass_error = 0.
        for i in sorted({0, len(rows) // 2, len(rows) - 1}):
            for j in sorted({0, len(cols) // 2, len(cols) - 1}):
                for m, method in enumerate((original.increment_at, original.les_at)):
                    reference, reference_mass = method(int(rows[i]), int(cols[j]), decomposition=True)
                    np.testing.assert_allclose(result[m, i, j], reference, rtol=2e-8, atol=1e-14)
                    np.testing.assert_allclose(mass[m, i, j], reference_mass, rtol=0, atol=1e-12)
                    max_error = max(max_error, float(np.max(np.abs(result[m, i, j] - reference))))
                    max_mass_error = max(max_mass_error, abs(float(mass[m, i, j] - reference_mass)))
        del original
        gc.collect()
        values.append(result)
        masses.append(mass)
        errors.append(max_error)
        mass_errors.append(max_mass_error)
        print(f"validated support {support:g} km", flush=True)
    dataset = xr.Dataset(
        {"transfer": (("g_support_radius", "formulation", "latitude", "longitude", "component"),
                      np.stack(values), {"units": "m2 s-3", "sign_convention": "positive is downscale"}),
         "kernel_mass": (("g_support_radius", "formulation", "latitude", "longitude"),
                         np.stack(masses), {"units": "1"}),
         "stencil_pressure": (("stencil",), pressure, {"units": "Pa"}),
         "stencil_radius": (("stencil",), radii, {"units": "m"}),
         "reference_density": (("stencil",), density, {"units": "kg m-3"}),
         "max_sampled_transfer_difference": (("g_support_radius",), errors, {"units": "m2 s-3"}),
         "max_sampled_mass_difference": (("g_support_radius",), mass_errors, {"units": "1"})},
        coords={"g_support_radius": np.asarray(SUPPORT_KM) * 1000, "formulation": list(FORMULATIONS),
                "latitude": latitude[rows], "longitude": longitude, "component": list(COMPONENTS),
                "stencil": np.arange(3), "time": np.datetime64(expected_time, "ns")},
        attrs={"source": str(args.input.resolve()), "pressure_pa": 20_000.,
               "gravity_m_s-2": gravity, "normalization": "none",
               "filter_definition": "central SO(3) compact matched mollifier pair, G = H * H",
               "h_support_radius": "half the G support radius",
               "domain": "30-70 N, 130 W-30 E; output origins only; global filter support",
               "vertical_reconstruction": "150/200/250 hPa; standard atmosphere; pressure surfaces as reference-radius shells",
               "component_comparison": "increment and LES components are not generally termwise equivalent",
               "sample_validation": "up to nine origins per block and support against original pairwise calculator",
               "calculator_module": args.calculator_module, "original_module": args.original_module,
               "compute_wall_seconds": time.perf_counter() - start, **{f"input_{k}": v for k, v in input_attrs.items()}},
    )
    dataset.g_support_radius.attrs["units"] = "m"
    dataset.latitude.attrs["units"] = "degrees_north"
    dataset.longitude.attrs["units"] = "degrees_east"
    output.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_netcdf(output, mode="x")
    with xr.open_dataset(output) as saved:
        np.testing.assert_array_equal(saved.transfer.values, dataset.transfer.values)
        np.testing.assert_array_equal(saved.kernel_mass.values, dataset.kernel_mass.values)
    print(f"Verified and wrote {output}", flush=True)


def assemble(args):
    expected_time, _ = snapshot_and_archive(args.index, Path("."))
    tag = f"{expected_time:%Y%m%dT%H%MZ}"
    output = args.root / "netcdf" / f"{tag}_n1280_decomposed.nc"
    if output.exists():
        raise FileExistsError(output)
    pieces = []
    for index in range(BLOCKS):
        with xr.open_dataset(args.root / "parts" / tag / f"part_{index:02d}.nc") as part:
            pieces.append(part.load())
    for part in pieces:
        if np.datetime64(part.time.values, "ns") != np.datetime64(expected_time, "ns"):
            raise ValueError("block has the wrong time")
        for coord in ("g_support_radius", "longitude", "formulation", "component", "stencil"):
            np.testing.assert_array_equal(part[coord].values, pieces[0][coord].values)
        for name in ("source", "pressure_pa", "normalization", "calculator_module", "original_module"):
            if part.attrs[name] != pieces[0].attrs[name]:
                raise ValueError(f"block metadata differs: {name}")
        for name in ("stencil_pressure", "stencil_radius", "reference_density"):
            np.testing.assert_array_equal(part[name].values, pieces[0][name].values)
    result = xr.concat(pieces, dim="latitude", data_vars="minimal", coords="minimal",
                       compat="override", combine_attrs="override")
    for name in ("max_sampled_transfer_difference", "max_sampled_mass_difference"):
        result[name] = xr.concat([part[name] for part in pieces], dim="block").max("block")
    with xr.open_dataset(args.input) as source:
        rows, _, longitude = region_indices(source.latitude.values, source.longitude.values)
        np.testing.assert_allclose(result.latitude.values, source.latitude.values[rows], rtol=0, atol=1e-10)
        np.testing.assert_allclose(result.longitude.values, longitude, rtol=0, atol=1e-10)
    if np.any(np.diff(result.latitude.values) <= 0):
        raise ValueError("latitude blocks overlap or are out of order")
    if args.reference_map is not None:
        with xr.open_dataset(args.reference_map) as reference:
            for coord in ("latitude", "longitude"):
                np.testing.assert_allclose(result[coord].values, reference[coord].values, rtol=0, atol=1e-10)
            for coord in ("formulation", "component"):
                np.testing.assert_array_equal(result[coord].values, reference[coord].values)
            if (np.datetime64(reference.attrs["time_utc"], "ns") != np.datetime64(expected_time, "ns")
                    or not np.isclose(reference.attrs["g_support_radius_m"], 1_000_000., rtol=0, atol=1e-6)
                    or Path(reference.attrs["source"]).resolve() != args.input.resolve()):
                raise ValueError("reference map metadata does not match the assembled snapshot")
            comparison = result.sel(g_support_radius=1_000_000.)
            np.testing.assert_allclose(comparison.transfer.values, reference.transfer.values, rtol=2e-8, atol=1e-14)
            np.testing.assert_allclose(comparison.kernel_mass.values, reference.kernel_mass.values,
                                       rtol=0, atol=1e-12)
            result.attrs["reference_1000km_full_map"] = str(args.reference_map.resolve())
            result.attrs["max_1000km_difference_vs_reference"] = float(
                np.max(np.abs(comparison.transfer.values - reference.transfer.values)))
    result.attrs["compute_wall_seconds_sum_across_blocks"] = sum(
        part.attrs["compute_wall_seconds"] for part in pieces)
    del result.attrs["compute_wall_seconds"]
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_netcdf(output, mode="x")
    with xr.open_dataset(output) as saved:
        np.testing.assert_array_equal(saved.transfer.values, result.transfer.values)
        np.testing.assert_array_equal(saved.kernel_mass.values, result.kernel_mass.values)
    print(f"Verified and wrote {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, required=True)
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--input", type=Path)
    input_group.add_argument("--coarse-root", type=Path)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--calculator-module", default="combined_map_pilot")
    parser.add_argument("--original-module", default="les_row_cache_pilot")
    parser.add_argument("--reference-map", type=Path, help="optional full 1000 km reference for assembly")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--block", type=int, choices=range(BLOCKS))
    group.add_argument("--assemble", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if (args.smoke and args.assemble) or (args.reference_map is not None and not args.assemble):
        parser.error("--smoke requires --block; --reference-map requires --assemble")
    if args.coarse_root is not None:
        timestamp, _ = snapshot_and_archive(args.index, Path("."))
        args.input = args.coarse_root / f"{timestamp:%Y%m%dT%H%MZ}" / "filtered_n1280.nc"
    if args.assemble:
        assemble(args)
    else:
        block(args)


if __name__ == "__main__":
    main()
