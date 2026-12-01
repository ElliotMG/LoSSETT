"""Measure rebuilding and scratch I/O for dense and sparse ring moment tables.

Run ``write`` on one compute node, then ``read`` on a different node. A different
node avoids the writer's local page cache, but does not prove that the filesystem
or storage-server caches are cold.
"""

import argparse
import hashlib
import json
import os
import socket
import time
from pathlib import Path

import numpy as np

from ring_fair_comparison import RADIUS, build_ring_table


def build_dense(x, directions, indices, supports, coefficients, nlon):
    table = np.zeros((len(supports), len(directions) // nlon, nlon, 3))
    build_ring_table(x, directions, indices, supports, coefficients, table)
    return table


def build_sparse(x, directions, indices, supports, coefficients):
    selected = np.ascontiguousarray(directions[indices])
    table = np.zeros((len(supports), 1, len(indices), 3))
    build_ring_table(x, selected, np.arange(len(indices)), supports, coefficients, table)
    return table[:, 0]


def build_tables(x, directions, indices, supports, coefficients, nlon):
    return (build_dense(x, directions, indices, supports, coefficients, nlon),
            build_sparse(x, directions, indices, supports, coefficients))


def digest(array):
    return hashlib.sha256(memoryview(np.ascontiguousarray(array)).cast("B")).hexdigest()


def write_array(path, array):
    checksum = digest(array)
    start = time.perf_counter()
    with path.open("xb") as stream:
        np.save(stream, array, allow_pickle=False)
        stream.flush()
        os.fsync(stream.fileno())
    return {"seconds": time.perf_counter() - start, "bytes": path.stat().st_size, "sha256": checksum}


def read_array(path):
    start = time.perf_counter()
    with path.open("rb") as stream:
        array = np.load(stream, allow_pickle=False)
    seconds = time.perf_counter() - start
    return array, {"seconds": seconds, "bytes": path.stat().st_size, "sha256": digest(array)}


def geometry(grid, latitude_fraction, support):
    nlat, nlon = 3 * grid // 2 + 1, 2 * grid
    lat = np.linspace(-np.pi / 2, np.pi / 2, nlat)
    lon = 2 * np.pi * np.arange(nlon) / nlon
    directions = np.empty((nlat, nlon, 3))
    directions[:, :, 0] = np.cos(lat)[:, None] * np.cos(lon)
    directions[:, :, 1] = np.cos(lat)[:, None] * np.sin(lon)
    directions[:, :, 2] = np.sin(lat)[:, None]
    directions = directions.reshape(-1, 3)
    row = int((nlat - 1) * latitude_fraction)
    x = directions[row * nlon].copy()
    indices = np.flatnonzero(directions @ x >= np.cos(support))
    return directions, x, indices, nlon, float(np.rad2deg(lat[row]))


def write_run(out, grid, latitude_fraction, source):
    out.mkdir(exist_ok=False)
    with np.load(source, allow_pickle=False) as archive:
        coefficients, supports = archive["coefficients"], archive["supports"]
        supports_km = archive["supports_km"]

    dummy = np.array([[1., 0., 0.]])
    build_tables(dummy[0], dummy, np.array([0]), supports, coefficients, 1)
    start = time.perf_counter()
    directions, x, indices, nlon, latitude = geometry(grid, latitude_fraction, supports.max())
    geometry_seconds = time.perf_counter() - start
    start = time.perf_counter()
    sparse = build_sparse(x, directions, indices, supports, coefficients)
    sparse_seconds = time.perf_counter() - start
    start = time.perf_counter()
    dense = build_dense(x, directions, indices, supports, coefficients, nlon)
    dense_seconds = time.perf_counter() - start
    np.testing.assert_array_equal(sparse, dense.reshape(len(supports), -1, 3)[:, indices])

    arrays = {"sparse": sparse, "indices": indices, "dense": dense,
              "coefficients": coefficients, "supports": supports}
    files = {name: write_array(out / f"{name}.npy", array) for name, array in arrays.items()}
    report = {
        "host": socket.gethostname(), "job_id": os.environ.get("SLURM_JOB_ID"),
        "grid": grid, "latitude_degrees": latitude, "radius_km": supports_km.tolist(),
        "source_1d": str(source), "active_pairs": len(indices), "geometry_seconds": geometry_seconds,
        "sparse_build_seconds": sparse_seconds, "dense_build_seconds": dense_seconds,
        "files": files,
        "caveats": "single ring; warm JIT; build includes allocation but not geometry or I/O",
    }
    with (out / "write.json").open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


def read_run(out):
    with (out / "write.json").open() as stream:
        written = json.load(stream)
    host = socket.gethostname()
    if host.split(".")[0] == written["host"].split(".")[0]:
        raise RuntimeError("Read must run on a different node from the writer")
    files = {}
    for name, original in written["files"].items():
        array, measured = read_array(out / f"{name}.npy")
        if measured["sha256"] != original["sha256"] or measured["bytes"] != original["bytes"]:
            raise ValueError(f"Corrupt or changed table: {name}")
        files[name] = measured
        del array
    report = {
        "host": host, "writer_host": written["host"], "job_id": os.environ.get("SLURM_JOB_ID"),
        "files": files,
        "caveats": "different compute node; filesystem/server cache state not verified; "
                   "checksum timing excluded from reads",
    }
    with (out / "read.json").open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    writer = sub.add_parser("write")
    writer.add_argument("--output", type=Path, required=True)
    writer.add_argument("--grid", type=int, required=True, choices=(320, 640, 1280, 2560))
    writer.add_argument("--latitude-fraction", type=float, default=0.25)
    writer.add_argument("--source", type=Path, required=True)
    reader = sub.add_parser("read")
    reader.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "write":
        if not 0 <= args.latitude_fraction <= 1:
            parser.error("--latitude-fraction must be between 0 and 1")
        write_run(args.output, args.grid, args.latitude_fraction, args.source)
    else:
        read_run(args.output)


if __name__ == "__main__":
    main()
