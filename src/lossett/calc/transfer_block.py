"""Pilot single-writer, appendable NetCDF-4 storage for paired transfer maps."""

from contextlib import contextmanager
import fcntl
import json
from pathlib import Path

import netCDF4
import numpy as np


_VARIABLE_ATTRIBUTES = {
    "velocity_source", "benchmark_map_source", "benchmark_metrics_source",
    "transfer_map_source", "input_source_file", "input_native_source_archive",
}
_EPOCH = np.datetime64("1970-01-01T00:00:00", "us")
_BLOCK = np.timedelta64(12, "h")
_SCHEMA = "lossett_paired_transfer_block_pilot_v1"


def _json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"metadata value is not JSON serializable: {type(value).__name__}")


def _json(value):
    return json.dumps(value, default=_json_value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def _configuration(dataset):
    return {name: value for name, value in dataset.attrs.items() if name not in _VARIABLE_ATTRIBUTES}


@contextmanager
def _writer_lock(path):
    # Keep the sidecar: removing a lock file can let two processes lock different inodes.
    with open(str(path) + ".lock", "a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _timestamp(value):
    timestamp = np.datetime64(value, "ns")
    if np.isnat(timestamp) or timestamp != timestamp.astype("datetime64[us]").astype("datetime64[ns]"):
        raise ValueError("time must be valid and exactly representable in microseconds")
    return timestamp.astype("datetime64[us]")


def _sample(dataset):
    if dataset.attrs.get("output_schema") != "lossett_paired_compact_transfer_v1":
        raise ValueError("expected a paired compact-transfer dataset")
    if any(dataset.sizes.get(name) != 1 for name in ("time", "pressure", "mollifier_scale")):
        raise ValueError("each append requires exactly one time, pressure and mollifier scale")
    if list(dataset.formulation.values) != ["increment", "les"]:
        raise ValueError("expected increment and LES formulations in that order")
    components = list(dataset.component.values)
    if not components or components[0] != "total" or len(set(components)) != len(components):
        raise ValueError("invalid components")
    values = np.asarray(dataset.transfer.transpose(
        "time", "pressure", "mollifier_scale", "formulation", "component", "latitude", "longitude"))
    mass = np.asarray(dataset.kernel_mass.transpose(
        "time", "pressure", "mollifier_scale", "formulation", "latitude", "longitude"))
    if (values.dtype.kind != "f" or values.dtype.itemsize > 8 or mass.dtype.kind != "f"
            or mass.dtype.itemsize > 8 or not np.isfinite(values).all() or not np.isfinite(mass).all()):
        raise ValueError("transfers and kernel masses must be finite float32 or float64")
    return values[0, 0, 0], mass[0, 0, 0]


def create_paired_block(path, template, *, block_start):
    """Create an empty 12-hour file using the template's grid and configuration.

    The covered time interval is (block_start, block_start + 12 hours].
    Existing files are never replaced. A persistent ``.lock`` sidecar enforces
    cooperative single-writer access on filesystems supporting POSIX flock.
    """
    path = Path(path)
    if path.suffix != ".nc":
        raise ValueError("block path must end in .nc")
    _sample(template)
    start = _timestamp(block_start)
    if (start - _EPOCH) % _BLOCK != np.timedelta64(0, "us"):
        raise ValueError("block start must be aligned to 00 or 12 UTC")
    config = _json(_configuration(template))
    with _writer_lock(path):
        if path.exists():
            raise FileExistsError(f"output already exists: {path}")
        with netCDF4.Dataset(path, mode="x", format="NETCDF4") as nc:
            for name in ("time", "pressure", "g_support_radius"):
                nc.createDimension(name, None)
            for name in ("formulation", "component", "latitude", "longitude"):
                nc.createDimension(name, template.sizes[name])
            nc.setncatts({
                "Conventions": "CF-1.10",
                "output_schema": _SCHEMA,
                "block_start_utc": str(start),
                "block_end_utc": str(start + _BLOCK),
                "block_interval": "(start, end]",
                "configuration_json": config,
                "sign_convention": "positive transfer is downscale",
                "completion_convention": "record_complete=1 marks a completed map; missing means incomplete",
            })
            for name, value in _configuration(template).items():
                if (name not in nc.ncattrs() and not isinstance(value, (bool, np.bool_))
                        and isinstance(value, (str, int, float, np.integer, np.floating))):
                    nc.setncattr(name, value)
            time = nc.createVariable("time", "i8", ("time",))
            time.setncatts({"standard_name": "time", "long_name": "snapshot time (UTC)",
                           "units": "microseconds since 1970-01-01 00:00:00", "calendar": "proleptic_gregorian"})
            pressure = nc.createVariable("pressure", "f8", ("pressure",))
            pressure.setncatts({"standard_name": "air_pressure", "units": "Pa", "positive": "down"})
            scale = nc.createVariable("g_support_radius", "f8", ("g_support_radius",))
            scale.setncatts({"long_name": "G great-circle support radius at the reference shell", "units": "m"})
            for name in ("latitude", "longitude"):
                coordinate = nc.createVariable(name, "f8", (name,))
                coordinate[:] = template[name].values
                coordinate.setncatts(dict(template[name].attrs))
            for name in ("formulation", "component"):
                coordinate = nc.createVariable(name, str, (name,))
                coordinate[:] = np.asarray(template[name].values, dtype=object)
            radius = nc.createVariable("shell_radius", "f8", ("pressure",))
            radius.setncatts({"long_name": "reference shell radius", "units": "m"})
            alpha = nc.createVariable("mollifier_scale", "f8", ("pressure", "g_support_radius"))
            alpha.setncatts({"long_name": "angular group mollifier parameter", "units": "rad"})
            for name, factor in (("mollifier_length_m", 0.25), ("h_support_radius_m", 0.5)):
                variable = nc.createVariable(name, "f8", ("g_support_radius",))
                variable.setncatts({"units": "m", "description": (
                    "R times the angular mollifier parameter; not an equivalent Fourier wavelength"
                    if factor == 0.25 else "H great-circle support radius")})
            grid_chunks = (min(128, template.sizes["latitude"]), min(256, template.sizes["longitude"]))
            dims = ("time", "pressure", "g_support_radius", "formulation", "component", "latitude", "longitude")
            transfer = nc.createVariable("transfer", "f8", dims, zlib=True, complevel=4,
                                         chunksizes=(1, 1, 1, 1, 1, *grid_chunks))
            transfer.setncatts({"long_name": "local kinetic-energy transfer", "units": "m2 s-3",
                                "coordinates": "shell_radius mollifier_scale mollifier_length_m h_support_radius_m"})
            dims_mass = ("time", "pressure", "g_support_radius", "formulation", "latitude", "longitude")
            mass = nc.createVariable("kernel_mass", "f8", dims_mass, zlib=True, complevel=4,
                                     chunksizes=(1, 1, 1, 1, *grid_chunks))
            mass.setncatts({"long_name": "discrete kernel quadrature mass", "units": "1",
                            "description": "G mass for increment, H mass for LES"})
            dims_record = ("time", "pressure", "g_support_radius")
            complete = nc.createVariable("record_complete", "i1", dims_record, fill_value=0)
            complete.setncatts({"long_name": "completed transfer map", "flag_values": np.array([1], dtype="i1"),
                               "flag_meanings": "complete"})
            metadata = nc.createVariable("record_metadata", str, dims_record)
            metadata.long_name = "JSON provenance and ancillary data for the individual map"


def _index(values, value):
    found = np.flatnonzero(values == value)
    if len(found) > 1:
        raise ValueError("file contains duplicate coordinate values")
    return int(found[0]) if len(found) else len(values)


def _write_payload(nc, indices, values, mass, metadata):
    t, p, s = indices
    nc.variables["transfer"][t, p, s, ...] = values
    nc.variables["kernel_mass"][t, p, s, ...] = mass
    nc.variables["record_metadata"][t, p, s] = metadata
    nc.sync()


def append_paired_block(path, dataset, *, g_support_radius_m):
    """Append one map, or retry an incomplete map; never overwrite a completed one."""
    values, mass = _sample(dataset)
    timestamp = _timestamp(dataset.time.values[0])
    pressure = float(dataset.pressure.values[0])
    radius = float(dataset.shell_radius.values[0])
    alpha = float(dataset.mollifier_scale.values[0])
    support = float(g_support_radius_m)
    if (not all(np.isfinite(v) and v > 0 for v in (pressure, radius, alpha, support))
            or alpha >= np.pi / 4 or not np.isclose(4 * radius * alpha, support, rtol=1e-12, atol=1e-6)):
        raise ValueError("G support does not match the mollifier parameter and shell radius")
    ancillary = {
        name: {"dimensions": list(variable.dims), "values": variable.values, "attributes": dict(variable.attrs)}
        for name, variable in dataset.data_vars.items() if name not in ("transfer", "kernel_mass")
    }
    metadata = _json({"attributes": dict(dataset.attrs), "ancillary_variables": ancillary})
    configuration = _json(_configuration(dataset))
    path = Path(path)
    with _writer_lock(path):
        with netCDF4.Dataset(path, mode="r+") as nc:
            nc.set_auto_mask(False)
            if nc.getncattr("output_schema") != _SCHEMA:
                raise ValueError("not a compatible transfer block")
            start = _timestamp(nc.getncattr("block_start_utc"))
            if not start < timestamp <= start + _BLOCK:
                raise ValueError("time is outside the 12-hour input block")
            if nc.getncattr("configuration_json") != configuration:
                raise ValueError("calculation configuration differs from the block")
            for name in ("latitude", "longitude", "component", "formulation"):
                if not np.array_equal(nc.variables[name][:], dataset[name].values):
                    raise ValueError(f"{name} differs from the block")
            times = np.asarray(nc.variables["time"][:])
            pressures = np.asarray(nc.variables["pressure"][:])
            scales = np.asarray(nc.variables["g_support_radius"][:])
            time_value = int((timestamp - _EPOCH) // np.timedelta64(1, "us"))
            t, p, s = _index(times, time_value), _index(pressures, pressure), _index(scales, support)
            if p < len(pressures) and nc.variables["shell_radius"][p] != radius:
                raise ValueError("reference shell radius differs for the same pressure")
            if p < len(pressures) and s < len(scales):
                existing_alpha = nc.variables["mollifier_scale"][p, s]
                if existing_alpha != netCDF4.default_fillvals["f8"] and existing_alpha != alpha:
                    raise ValueError("mollifier parameter differs for the same pressure and support")
            if t < len(times) and p < len(pressures) and s < len(scales):
                if nc.variables["record_complete"][t, p, s] == 1:
                    raise ValueError("record is already complete")
            if t == len(times):
                nc.variables["time"][t] = time_value
            if p == len(pressures):
                nc.variables["pressure"][p] = pressure
                nc.variables["shell_radius"][p] = radius
            if s == len(scales):
                nc.variables["g_support_radius"][s] = support
                nc.variables["mollifier_length_m"][s] = support / 4
                nc.variables["h_support_radius_m"][s] = support / 2
            nc.variables["mollifier_scale"][p, s] = alpha
            _write_payload(nc, (t, p, s), values, mass, metadata)
            nc.variables["record_complete"][t, p, s] = 1
            nc.sync()
