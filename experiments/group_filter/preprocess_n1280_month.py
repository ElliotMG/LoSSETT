"""Prepare three-level n1280 DYAMOND winds for one September snapshot."""

import argparse
from datetime import datetime, timedelta
from pathlib import Path
import subprocess
import sys

import netCDF4
import numpy as np
import xarray as xr


LEVELS = (150., 200., 250.)


def snapshot_and_archive(index, archive):
    if not 0 <= index < 240:
        raise ValueError("September snapshot index must be between 0 and 239")
    timestamp = datetime(2020, 9, 1) + timedelta(hours=3 * index)
    archive_time = timestamp - timedelta(hours=3)
    archive_time = archive_time.replace(hour=archive_time.hour // 12 * 12)
    source = archive / f"glm.n2560_RAL3p3_tuned.apverc_{archive_time:%Y%m%dT%H%MZ}.pp"
    return timestamp, source


def verify_collocation(native_path, collocated_path):
    with netCDF4.Dataset(native_path) as source, netCDF4.Dataset(collocated_path) as target:
        np.testing.assert_array_equal(source["pressure"][:], LEVELS)
        np.testing.assert_array_equal(target["pressure"][:], LEVELS)
        for coordinate in ("latitude", "longitude"):
            np.testing.assert_array_equal(target[coordinate][:], source[coordinate][:])
        np.testing.assert_array_equal(target["time"][:], np.atleast_1d(source["time"][...]))
        for level in range(len(LEVELS)):
            for new, old in (("u", "x_wind"), ("v", "y_wind")):
                np.testing.assert_array_equal(target[new][0, level], source[old][level])
            radial = source["upward_air_velocity"][level]
            actual = target["w"][0, level]
            for row, col in ((1000, 0), (2000, 1000), (2800, 5119)):
                expected = (radial[row - 1, (col - 1) % radial.shape[1]] + radial[row - 1, col]
                            + radial[row, (col - 1) % radial.shape[1]] + radial[row, col]) / 4
                np.testing.assert_allclose(actual[row, col], expected, atol=1e-6, rtol=1e-6)
            np.testing.assert_allclose(actual[0], np.mean(radial[0]), atol=1e-6)
            np.testing.assert_allclose(actual[-1], np.mean(radial[-1]), atol=1e-6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--conversion-tools", type=Path, required=True)
    parser.add_argument("--compare", type=Path, help="optional independent existing n1280 input")
    args = parser.parse_args()
    timestamp, source = snapshot_and_archive(args.index, args.archive)
    if not source.is_file():
        raise FileNotFoundError(source)
    tag = f"{timestamp:%Y%m%dT%H%MZ}"
    args.root.mkdir(parents=True, exist_ok=True)
    scratch = args.root / f"{tag}_native"
    output = args.root / tag
    if scratch.exists() or output.exists():
        raise FileExistsError(f"snapshot output or scratch already exists: {tag}")
    scratch.mkdir()
    native, collocated = scratch / "native.nc", scratch / "collocated.nc"
    python = sys.executable
    subprocess.run([python, str(args.conversion_tools / "convert_dyamond_winds.py"),
                    "--source", str(source), "--output", str(native),
                    "--time", timestamp.isoformat(), "--pressure", "150", "200", "250"], check=True)
    subprocess.run([python, str(args.conversion_tools / "collocate_dyamond_winds.py"),
                    "--source", str(native), "--output", str(collocated)], check=True)
    verify_collocation(native, collocated)
    tool = Path(__file__).resolve().parents[2] / "tools" / "preprocess_benchmark_fields.py"
    subprocess.run([python, str(tool), "--velocity-file", str(collocated), "--output-dir", str(output),
                    "--pressure", "150", "200", "250", "--grid", "n1280", "--threads", "1"], check=True)
    path = output / "filtered_n1280.nc"
    with xr.open_dataset(path) as result:
        np.testing.assert_array_equal(result.pressure.values, LEVELS)
        if np.datetime64(result.time.values[0], "ns") != np.datetime64(timestamp, "ns"):
            raise ValueError("unexpected filtered snapshot time")
        if (len(result.latitude) != 1921 or len(result.longitude) != 2560
                or not all(np.isfinite(result[name].values).all() for name in ("u", "v", "w"))):
            raise ValueError("invalid n1280 fields")
        if args.compare is not None:
            with xr.open_dataset(args.compare) as reference:
                np.testing.assert_array_equal(result.time.values, reference.time.values)
                for name in ("latitude", "longitude", "pressure", "u", "v", "w"):
                    np.testing.assert_allclose(result[name].values, reference[name].values, rtol=0, atol=1e-10)
    with netCDF4.Dataset(path, "r+") as data:
        data.setncattr("native_source_archive", str(source))
        data.setncattr("caveat", "Below-ground native winds were not masked before global spectral regridding; "
                         "lower-level fields can be contaminated and are not terrain corrected.")
        data.setncattr("collocation_verified", "u/v exact; sampled w interpolation and both polar rows")
    native.unlink()
    collocated.unlink()
    scratch.rmdir()
    print(f"Verified and wrote {path}", flush=True)


if __name__ == "__main__":
    main()
