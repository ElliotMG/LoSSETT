"""Verify the assembled n1280 regional NetCDF time series."""

import argparse
import json
from pathlib import Path

import numpy as np
import xarray as xr

from experiments.group_filter.preprocess_n1280_month import snapshot_and_archive
from experiments.group_filter.regional_n1280_month import SUPPORT_KM
from experiments.group_filter.regional_pairwise_map import COMPONENTS, FORMULATIONS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    report_path = args.root / "verified_month.json"
    if report_path.exists():
        raise FileExistsError(report_path)
    maximum_closure = maximum_mass_error = maximum_sample_error = 0.
    latitude = longitude = None
    for index in range(240):
        timestamp, _ = snapshot_and_archive(index, Path("."))
        path = args.root / "netcdf" / f"{timestamp:%Y%m%dT%H%MZ}_n1280_decomposed.nc"
        with xr.open_dataset(path) as data:
            if np.datetime64(data.time.values, "ns") != np.datetime64(timestamp, "ns"):
                raise ValueError(f"{path}: wrong time")
            np.testing.assert_array_equal(data.g_support_radius.values, np.asarray(SUPPORT_KM) * 1000)
            np.testing.assert_array_equal(data.formulation.values, FORMULATIONS)
            np.testing.assert_array_equal(data.component.values, COMPONENTS)
            if index == 0:
                latitude, longitude = data.latitude.values, data.longitude.values
            else:
                np.testing.assert_array_equal(data.latitude.values, latitude)
                np.testing.assert_array_equal(data.longitude.values, longitude)
            if (data.attrs["pressure_pa"] != 20_000. or data.attrs["normalization"] != "none"
                    or data.transfer.attrs["units"] != "m2 s-3"
                    or data.g_support_radius.attrs["units"] != "m"):
                raise ValueError(f"{path}: incompatible metadata")
            values, masses = data.transfer.values, data.kernel_mass.values
            if not np.isfinite(values).all() or not np.isfinite(masses).all():
                raise ValueError(f"{path}: nonfinite transfer or kernel mass")
            np.testing.assert_allclose(values[..., 0], values[..., 1:].sum(axis=-1), rtol=1e-10, atol=1e-14)
            mass_error = float(np.max(np.abs(masses - 1)))
            if mass_error > 0.01:
                raise ValueError(f"{path}: kernel mass error {mass_error} exceeds tolerance")
            maximum_closure = max(maximum_closure, float(np.max(np.abs(values[..., 0] - values[..., 1:].sum(axis=-1)))))
            maximum_mass_error = max(maximum_mass_error, mass_error)
            maximum_sample_error = max(maximum_sample_error, float(data.max_sampled_transfer_difference.max()))
        if index % 20 == 0 or index == 239:
            print(f"verified {index + 1}/240 snapshots", flush=True)
    report = {"snapshots": 240, "support_radii_km": list(SUPPORT_KM), "pressure_pa": 20_000.,
              "max_closure_absolute": maximum_closure, "max_mass_error": maximum_mass_error,
              "max_sampled_pairwise_difference": maximum_sample_error,
              "scope": "Full-domain output checks and sampled original-pairwise comparisons; "
                       "not physical validation or a terrain-boundary correction."}
    with report_path.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
