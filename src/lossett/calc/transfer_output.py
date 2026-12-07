"""Self-describing output for paired compact spherical transfer maps."""

from pathlib import Path

import numpy as np
import xarray as xr


def paired_transfer_dataset(
    *, values, kernel_mass, latitude, longitude, time, pressure_pa, radius_m,
    mollifier_scale, components, setup,
):
    """Package one pressure-shell map for both matched increment and LES filters.

    ``values`` has dimensions (method, latitude, longitude, component), in
    increment/LES order. The scale is the angular group mollifier parameter,
    with G support 4*scale and H support 2*scale.
    """
    lat = np.asarray(latitude, dtype=float)
    lon = np.asarray(longitude, dtype=float)
    values = np.asarray(values)
    mass = np.asarray(kernel_mass)
    components = tuple(components)
    if lat.ndim != 1 or lon.ndim != 1 or not lat.size or not lon.size:
        raise ValueError("latitude and longitude must be nonempty one-dimensional coordinates")
    if (not components or components[0] != "total" or len(set(components)) != len(components)
            or any(not isinstance(name, str) or not name for name in components)):
        raise ValueError("components must be unique nonempty names beginning with total")
    if values.shape != (2, lat.size, lon.size, len(components)) or mass.shape != (2, lat.size, lon.size):
        raise ValueError("values or kernel mass shape does not match the coordinates")
    if (not np.isfinite(lat).all() or not np.isfinite(lon).all()
            or not np.isfinite(values).all() or not np.isfinite(mass).all()):
        raise ValueError("coordinates, transfers and kernel masses must be finite")
    if not np.isfinite(pressure_pa) or pressure_pa <= 0 or not np.isfinite(radius_m) or radius_m <= 0:
        raise ValueError("pressure and radius must be positive and finite")
    if not np.isfinite(mollifier_scale) or not 0 < mollifier_scale < np.pi / 4:
        raise ValueError("mollifier angular scale must be positive and less than pi/4")
    timestamp = np.datetime64(time, "ns")
    if np.isnat(timestamp):
        raise ValueError("time must be a valid timestamp")
    required_setup = ("diagnostic", "normalization", "velocity_source", "calculation_provenance")
    if any(not isinstance(setup.get(name), str) or not setup[name].strip() for name in required_setup):
        raise ValueError("setup must include nonempty diagnostic, normalization, velocity source and provenance")
    attrs = {
        "Conventions": "CF-1.10",
        "title": "Paired spherical increment and LES kinetic-energy transfer",
        "output_schema": "lossett_paired_compact_transfer_v1",
        "sign_convention": "positive transfer is downscale",
        "filter": "central SO(3) compact matched mollifier pair, G = H * H",
        "component_comparison": "increment and LES components are not generally termwise equivalent",
    }
    if set(attrs).intersection(setup):
        raise ValueError("setup metadata may not overwrite schema attributes")
    attrs.update(setup)
    dimensions = ("time", "pressure", "mollifier_scale", "formulation", "component", "latitude", "longitude")
    dataset = xr.Dataset(
        data_vars={
            "transfer": (dimensions, values.transpose(0, 3, 1, 2)[None, None, None, ...]),
            "kernel_mass": (("time", "pressure", "mollifier_scale", "formulation", "latitude", "longitude"),
                            mass[None, None, None, ...]),
        },
        coords={
            "time": [timestamp], "pressure": [float(pressure_pa)],
            "mollifier_scale": [float(mollifier_scale)],
            "formulation": ["increment", "les"], "component": list(components),
            "latitude": lat, "longitude": lon,
            "shell_radius": (("pressure",), [float(radius_m)]),
            "mollifier_length_m": (("pressure", "mollifier_scale"), [[radius_m * mollifier_scale]]),
            "g_support_radius_m": (("pressure", "mollifier_scale"), [[4 * radius_m * mollifier_scale]]),
            "h_support_radius_m": (("pressure", "mollifier_scale"), [[2 * radius_m * mollifier_scale]]),
        },
        attrs=attrs,
    )
    dataset.time.attrs.update(standard_name="time", long_name="snapshot time (UTC)")
    dataset.pressure.attrs.update(standard_name="air_pressure", units="Pa", positive="down")
    dataset.latitude.attrs.update(standard_name="latitude", units="degrees_north")
    dataset.longitude.attrs.update(standard_name="longitude", units="degrees_east")
    dataset.mollifier_scale.attrs.update(
        long_name="angular group mollifier parameter", units="rad",
        description="G support angle is 4 times this parameter; H support angle is 2 times it",
    )
    dataset.shell_radius.attrs.update(long_name="reference shell radius", units="m")
    dataset.mollifier_length_m.attrs.update(
        long_name="angular mollifier parameter times reference shell radius", units="m",
        description="This is not an equivalent Fourier wavelength or a support radius.",
    )
    dataset.g_support_radius_m.attrs.update(long_name="G great-circle support radius", units="m")
    dataset.h_support_radius_m.attrs.update(long_name="H great-circle support radius", units="m")
    dataset.transfer.attrs.update(long_name="local kinetic-energy transfer", units="m2 s-3")
    dataset.kernel_mass.attrs.update(
        long_name="discrete kernel quadrature mass", units="1",
        description="G mass for increment, H mass for LES",
    )
    return dataset


def write_transfer_dataset(dataset, path):
    """Write a new NetCDF file or Zarr v2 store without replacing existing output."""
    path = Path(path)
    if path.suffix == ".nc":
        path.touch(exist_ok=False)
        succeeded = False
        try:
            encoding = {}
            for name in ("transfer", "kernel_mass"):
                if name not in dataset:
                    continue
                sizes = dataset[name].sizes
                chunks = tuple(min(sizes[dim], 128 if dim in ("latitude", "x")
                                   else 256 if dim in ("longitude", "y") else 1)
                               for dim in dataset[name].dims)
                encoding[name] = {"zlib": True, "complevel": 4, "chunksizes": chunks}
            dataset.to_netcdf(path, mode="w", engine="netcdf4", encoding=encoding)
            succeeded = True
        finally:
            if not succeeded:
                path.unlink()
    elif path.suffix == ".zarr":
        chunks = {name: min(limit, dataset.sizes[name])
                  for name, limit in (("latitude", 128), ("longitude", 256), ("x", 128), ("y", 256))
                  if name in dataset.sizes}
        dataset.chunk(chunks).to_zarr(path, mode="w-", zarr_format=2)
    else:
        raise ValueError("output must end in .nc or .zarr")
