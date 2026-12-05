"""Build and validate reusable H and G longitude-FFT kernel spectra."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import time

import numpy as np
import xarray as xr

import experiments.group_filter.disk_group_fft as fft
import lossett.calc.group_increments as increments
import lossett.filtering.group_kernels as group_kernels
from lossett.calc.group_increments import hydrostatic_radius
from tools.benchmark_real_fields import standard_atmosphere


KINDS = ("increment", "les")
BLOCKS = 8


def identity(latitude, nlon, scale):
    latitude = np.asarray(latitude, dtype=np.float64)
    if latitude.ndim != 1 or len(latitude) < BLOCKS or not np.isfinite(latitude).all():
        raise ValueError("latitude must be a finite grid with at least eight rows")
    if not isinstance(nlon, int) or nlon < 4 or not np.isfinite(scale) or not 0 < scale < np.pi / 2:
        raise ValueError("invalid longitude count or angular scale")
    sources = {}
    for module in (fft, increments, group_kernels):
        source = Path(module.__file__).resolve()
        sources[source.name] = hashlib.sha256(source.read_bytes()).hexdigest()
    return {"version": 1, "latitude": latitude.tolist(), "nlon": nlon, "angular_scale": float(scale),
            "families": list(KINDS), "dtype": "complex128",
            "layout": "g, k, nine h-transport, 36 k-transport-products; numpy rfft",
            "numpy_version": np.__version__, "source_sha256": sources}


def initialize(root, latitude, nlon, scale):
    metadata = identity(latitude, nlon, scale)
    root.mkdir(parents=True, exist_ok=False)
    (root / "rows").mkdir()
    (root / "chunks").mkdir()
    with (root / "identity.json").open("x") as stream:
        json.dump(metadata, stream, indent=2)
        stream.write("\n")


def check_identity(root, latitude, nlon, scale):
    with (root / "identity.json").open() as stream:
        saved = json.load(stream)
    if saved != identity(latitude, nlon, scale):
        raise ValueError("FFT kernel cache identity does not match the requested grid, scale or code")


def row_path(root, kind, row):
    if kind not in KINDS:
        raise ValueError("unknown filter family")
    return root / "rows" / f"{kind}_{row:05d}.npz"


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def write_block(root, latitude, nlon, scale, block):
    check_identity(root, latitude, nlon, scale)
    if not 0 <= block < BLOCKS:
        raise ValueError("invalid cache block")
    report_path = root / "chunks" / f"{block:02d}.json"
    if report_path.exists():
        raise FileExistsError(report_path)
    records = []
    for row_value in np.array_split(np.arange(len(latitude)), BLOCKS)[block]:
        row = int(row_value)
        for kind in KINDS:
            path = row_path(root, kind, row)
            temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
            if path.exists() or temporary.exists():
                raise FileExistsError(path)
            start = time.perf_counter()
            targets, kernels = fft.build_kernels(latitude, nlon, row, scale, filter_kind=kind)
            build_seconds = time.perf_counter() - start
            if kernels.shape != (47, len(targets), nlon // 2 + 1) or kernels.dtype != np.complex128:
                raise ValueError(f"{path}: unexpected kernel shape or dtype")
            if not np.isfinite(kernels).all():
                raise ValueError(f"{path}: nonfinite kernel")
            start = time.perf_counter()
            with temporary.open("xb") as stream:
                np.savez(stream, target_rows=targets, kernels=kernels)
                stream.flush()
                os.fsync(stream.fileno())
            write_seconds = time.perf_counter() - start
            with np.load(temporary, allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved["target_rows"], targets)
                np.testing.assert_array_equal(saved["kernels"], kernels)
            sha256 = digest(temporary)
            os.link(temporary, path)
            temporary.unlink()
            records.append({"row": row, "kind": kind, "bytes": path.stat().st_size,
                            "sha256": sha256, "build_seconds": build_seconds,
                            "write_seconds": write_seconds})
        print(f"cache row {row}: {row_value + 1}/{len(latitude)}", flush=True)
    with report_path.open("x") as stream:
        json.dump({"block": block, "records": records}, stream, indent=2)
        stream.write("\n")


def finalize(root, latitude, nlon, scale):
    check_identity(root, latitude, nlon, scale)
    ready = root / "ready.json"
    if ready.exists():
        raise FileExistsError(ready)
    files = {}
    for block in range(BLOCKS):
        with (root / "chunks" / f"{block:02d}.json").open() as stream:
            report = json.load(stream)
        if report["block"] != block:
            raise ValueError("cache block manifest has the wrong block number")
        expected = {(kind, int(row)) for row in np.array_split(np.arange(len(latitude)), BLOCKS)[block]
                    for kind in KINDS}
        actual = {(record["kind"], record["row"]) for record in report["records"]}
        if actual != expected or len(report["records"]) != len(expected):
            raise ValueError(f"cache block {block} is incomplete or contains duplicate rows")
        for record in report["records"]:
            path = row_path(root, record["kind"], record["row"])
            if path.stat().st_size != record["bytes"] or digest(path) != record["sha256"]:
                raise ValueError(f"cache file failed verification: {path}")
            files[path.name] = {"bytes": record["bytes"], "sha256": record["sha256"]}
    with ready.open("x") as stream:
        json.dump({"files": files}, stream, indent=2)
        stream.write("\n")


class KernelCache:
    def __init__(self, root, latitude, nlon, scale):
        check_identity(root, latitude, nlon, scale)
        with (root / "ready.json").open() as stream:
            self.files = json.load(stream)["files"]
        self.root, self.latitude, self.nlon, self.scale = root, np.asarray(latitude), nlon, scale
        if len(self.files) != 2 * len(latitude):
            raise ValueError("FFT kernel cache is incomplete")

    def load(self, row, kind):
        if not 0 <= row < len(self.latitude):
            raise ValueError("invalid origin row")
        path = row_path(self.root, kind, row)
        expected = self.files[path.name]
        data = path.read_bytes()
        if len(data) != expected["bytes"] or hashlib.sha256(data).hexdigest() != expected["sha256"]:
            raise ValueError(f"FFT kernel cache checksum mismatch: {path}")
        with np.load(io.BytesIO(data), allow_pickle=False) as saved:
            targets, kernels = saved["target_rows"], saved["kernels"]
        support = 4 if kind == "increment" else 2
        expected_rows = np.flatnonzero(np.abs(self.latitude - self.latitude[row])
                                      <= min(support * self.scale, np.pi) + 1e-14)
        np.testing.assert_array_equal(targets, expected_rows)
        if (kernels.shape != (47, len(targets), self.nlon // 2 + 1)
                or kernels.dtype != np.complex128 or not np.isfinite(kernels).all()):
            raise ValueError(f"invalid FFT kernel cache contents: {path}")
        return targets, kernels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--support-km", type=float, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--initialize", action="store_true")
    action.add_argument("--block", type=int, choices=range(BLOCKS))
    action.add_argument("--finalize", action="store_true")
    args = parser.parse_args()
    if not np.isfinite(args.support_km) or args.support_km <= 0:
        raise ValueError("support must be positive and finite")
    with xr.open_dataset(args.input) as source:
        latitude = np.deg2rad(source.latitude.values)
        longitude = np.deg2rad(source.longitude.values)
        if not np.allclose(np.diff(longitude), 2 * np.pi / len(longitude), rtol=1e-8, atol=1e-12):
            raise ValueError("cache requires uniformly spaced global longitudes")
    pressure = np.array([15000., 20000., 25000.])
    density, height, gravity = standard_atmosphere(pressure)
    radii = hydrostatic_radius(pressure, density, gravity, 6371000. + height[0])
    scale = args.support_km * 1000 / (4 * radii[1])
    if args.initialize:
        initialize(args.root, latitude, len(longitude), scale)
    elif args.finalize:
        finalize(args.root, latitude, len(longitude), scale)
    else:
        write_block(args.root, latitude, len(longitude), scale, args.block)


if __name__ == "__main__":
    main()
