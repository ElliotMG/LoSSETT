"""Time the LoSSETT horizontal Gaussian LES transfer in a fresh process."""

import argparse
import json
from pathlib import Path
import resource

import numpy as np
import xarray as xr

from benchmarks.flowsieve_horizontal import lossett_fields


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lmax", type=int, required=True)
    parser.add_argument("--filter-scale-km", type=float, required=True)
    parser.add_argument("--threads", type=int, required=True)
    args = parser.parse_args()
    metrics_path = args.output.with_suffix(".json")
    if args.output.exists() or metrics_path.exists():
        raise FileExistsError(f"output exists: {args.output} or {metrics_path}")
    with xr.open_dataset(args.input) as dataset:
        field = dataset.load()
    lat, lon = np.deg2rad(field.latitude.values), np.deg2rad(field.longitude.values)
    result, filter_time, reconstruction_time = lossett_fields(
        lat, lon, field.u.values, field.v.values, args.lmax, args.filter_scale_km * 1000, args.threads)
    xr.Dataset({name: (("latitude", "longitude"), value[1:-1]) for name, value in result.items()},
               coords={"latitude": field.latitude.values[1:-1], "longitude": field.longitude.values}).to_netcdf(
                   args.output, mode="x")
    metrics = {"filter_seconds": filter_time, "reconstruction_seconds": reconstruction_time,
               "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    with metrics_path.open("x") as stream:
        json.dump(metrics, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
