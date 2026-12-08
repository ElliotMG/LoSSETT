"""Summarize mixed and remaining transfers in an existing input-bandwidth sweep."""

import argparse
import json
from pathlib import Path

import numpy as np
import xarray as xr

from experiments.group_filter.harmonic_fixed_field_convergence import difference_metrics


NON_MIXED = ("horizontal_isotropic", "horizontal_deviatoric", "vertical_normal")


def single_shell(dataset):
    """Select the sole time and level in a sweep output."""
    if dataset.sizes.get("time") != 1 or dataset.sizes.get("level") != 1:
        raise ValueError("sweep output must have exactly one time and level")
    return dataset.transfer.isel(time=0, level=0)


def summarize_components(actual, reference):
    """Return area-weighted differences and reference RMS for total, mixed and non-mixed."""
    actual, reference = xr.align(actual, reference, join="exact")
    for name in ("time", "level", "scale"):
        if name in actual.coords or name in reference.coords:
            if name not in actual.coords or name not in reference.coords or not actual[name].equals(reference[name]):
                raise ValueError(f"transfer maps have different {name} coordinates")

    def grouped(field):
        field = field.transpose("formulation", "latitude", "longitude", "component")
        total = field.sel(component="total", drop=True).values
        mixed = field.sel(component="mixed", drop=True).values
        rest = field.sel(component=list(NON_MIXED)).sum(dim="component", skipna=False).values
        if not all(np.isfinite(value).all() for value in (total, mixed, rest)):
            raise ArithmeticError("nonfinite transfer component")
        if not np.allclose(total, mixed + rest, rtol=2e-8, atol=1e-14):
            raise ValueError("transfer component closure failed")
        return np.stack((total, mixed, rest), axis=-1)

    values, baseline = grouped(actual), grouped(reference)
    latitude_degrees = np.asarray(reference.latitude.values)
    if not all(mask.any() for mask in (
        np.abs(latitude_degrees) <= 30,
        (np.abs(latitude_degrees) > 30) & (np.abs(latitude_degrees) <= 60),
        np.abs(latitude_degrees) > 60,
    )):
        raise ValueError("latitude grid must contain each reported latitude band")
    latitude = np.deg2rad(latitude_degrees)
    longitude = np.deg2rad(reference.longitude.values)
    return {
        "difference": difference_metrics(values, baseline, latitude, longitude),
        "reference_signal": difference_metrics(baseline, np.zeros_like(baseline), latitude, longitude),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True, help="completed input-bandwidth sweep")
    parser.add_argument("--output", type=Path, required=True, help="new JSON report")
    args = parser.parse_args()
    root = args.input_dir.resolve(strict=True)
    with (root / "summary.json").open() as stream:
        source = json.load(stream)
    degrees, supports = source["input_lmax"], source["support_km"]
    if len(degrees) < 2 or any(a >= b for a, b in zip(degrees, degrees[1:])):
        raise ValueError("input-bandwidth summary requires increasing degrees")
    with xr.open_dataset(root / f"output_{degrees[-1]}" / "transfer.nc") as dataset:
        reference = single_shell(dataset).load()
    records = []
    for degree in degrees[:-1]:
        with xr.open_dataset(root / f"output_{degree}" / "transfer.nc") as dataset:
            actual = single_shell(dataset)
            for support in supports:
                report = summarize_components(actual.sel(scale=support * 1000),
                                              reference.sel(scale=support * 1000))
                records.append({"input_lmax": degree, "support_km": support, **report})
    summary = {
        "source_summary": str(root / "summary.json"),
        "reference_lmax": degrees[-1],
        "calculation_lmax": source["calculation_lmax"],
        "formulations": reference.formulation.values.tolist(),
        "components": ["total", "mixed", "non_mixed"],
        "non_mixed_definition": list(NON_MIXED),
        "note": "The highest input cutoff is a comparison reference, not exact truth. "
                "Component RMS differences are not additive because their maps may cancel.",
        "records": records,
    }
    with args.output.open("x") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
