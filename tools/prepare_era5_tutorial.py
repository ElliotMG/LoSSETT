"""Prepare one ARCO-ERA5 pressure-level snapshot for the unified CLI."""

import argparse
import json
from pathlib import Path

import fsspec
import numpy as np
import xarray as xr

from tools.benchmark_real_fields import standard_atmosphere
from tools.preprocess_benchmark_fields import _regularize_poles, filter_shell


STORE = "https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
LEVELS = [150, 200, 250]
VARIABLES = {
    "u_component_of_wind": "m s**-1",
    "v_component_of_wind": "m s**-1",
    "vertical_velocity": "Pa s**-1",
    "temperature": "K",
    "specific_humidity": "kg kg**-1",
}
RD = 287.05
GRAVITY = 9.80665


def prepare(selected):
    """Convert ERA5 pressure velocity and regularize the global polar rows."""
    for name, units in VARIABLES.items():
        if selected[name].attrs.get("units") != units:
            raise ValueError(f"{name} must have units {units!r}")
        if not np.isfinite(selected[name].values).all():
            raise ValueError(f"{name} contains nonfinite values")
    selected = selected.sortby("latitude").transpose("level", "latitude", "longitude")
    lat, lon = (np.asarray(selected[name].values, dtype=np.float64) for name in ("latitude", "longitude"))
    if (lat.shape != (721,) or lon.shape != (1440,)
            or not np.allclose(lat, np.linspace(-90, 90, 721), rtol=0, atol=1e-8)
            or not np.allclose(np.diff(lon), 0.25, rtol=0, atol=1e-8)
            or not np.array_equal(selected.level.values, LEVELS)):
        raise ValueError("expected global 0.25-degree ERA5 grid and 150/200/250 hPa levels")
    temperature = np.asarray(selected.temperature.values, dtype=np.float64)
    raw_humidity = np.asarray(selected.specific_humidity.values, dtype=np.float64)
    if np.any(temperature <= 0) or np.any(raw_humidity >= 1):
        raise ValueError("temperature or specific humidity is outside its physical range")
    minimum_humidity = float(np.min(raw_humidity))
    if minimum_humidity < -1e-5:
        raise ValueError(f"specific humidity below -1e-5 kg/kg: {minimum_humidity:g}")
    humidity_count = int(np.count_nonzero(raw_humidity < 0))
    humidity = np.maximum(raw_humidity, 0)
    virtual_temperature = temperature * (1 + (1 / 0.62198 - 1) * humidity)
    omega = np.asarray(selected.vertical_velocity.values, dtype=np.float64)
    w = -omega * RD * virtual_temperature / (
        np.asarray(LEVELS)[:, None, None] * 100 * GRAVITY)
    components = {"u": [], "v": [], "w": []}
    adjustments = []
    for east, north, radial in zip(selected.u_component_of_wind.values,
                                   selected.v_component_of_wind.values, w):
        u, v, radial, adjustment = _regularize_poles(east[::-1], north[::-1], radial[::-1],
                                                     np.deg2rad(lon))
        for key, value in zip(components, (u, v, radial)):
            components[key].append(value[::-1])
        adjustments.append(adjustment)
    density, height, gravity = standard_atmosphere(np.asarray(LEVELS) * 100)
    if gravity != GRAVITY:
        raise ValueError("standard-atmosphere and velocity-conversion gravities differ")
    timestamp = np.datetime64(selected.time.values, "ns")
    if np.isnat(timestamp):
        raise ValueError("time must not be NaT")
    return xr.Dataset(
        {**{name: (("time", "pressure", "latitude", "longitude"), np.stack(values)[None],
                   {"units": "m s-1"}) for name, values in components.items()},
         "reference_density": (("pressure",), density, {"units": "kg m-3"})},
        coords={"time": [timestamp], "pressure": ("pressure", LEVELS, {"units": "hPa"}),
                "latitude": ("latitude", lat, {"units": "degrees_north"}),
                "longitude": ("longitude", lon, {"units": "degrees_east"})},
        attrs={"source_store": STORE,
               "vertical_velocity_approximation": "w=-omega*Rd*Tv/(p*g); omits material "
               "pressure-surface height tendency and advection",
               "humidity_treatment": "negative q >= -1e-5 kg/kg clipped to zero; lower values rejected",
               "negative_humidity_count": humidity_count, "minimum_raw_humidity_kg_kg-1": minimum_humidity,
               "pole_treatment": "longitude mean of physical Cartesian velocity at each pole",
               "pole_max_adjustments_m_s-1": json.dumps(adjustments),
               "reference_density_description": "US Standard Atmosphere, not ERA5 density",
               "reference_pressure_hpa": 150., "reference_radius_m": float(6371000. + height[0]),
               "reference_gravity_m_s-2": gravity},
    )


def coarsen_for_tutorial(prepared, spacing=2.0):
    """Prepare a tutorial grid, filtering before any coarser resampling."""
    if spacing not in (0.25, 0.5, 1.0, 2.0):
        raise ValueError("grid spacing must be 0.25, 0.5, 1.0 or 2.0 degrees")
    if spacing == 0.25:
        native = prepared.copy(deep=False)
        native.attrs.update({
            "horizontal_grid_spacing_degrees": spacing,
            "horizontal_grid_preparation": "native 0.25-degree grid; no spectral taper or resampling",
        })
        return native
    step = int(spacing / 0.25)
    coarse = prepared.isel(latitude=slice(None, None, step), longitude=slice(None, None, step)).copy(deep=True)
    target = {"tutorial": (coarse.latitude.values, coarse.longitude.values)}
    for level in range(prepared.sizes["pressure"]):
        source = prepared.isel(time=0, pressure=level)
        filtered, limits, _ = filter_shell(
            *(source[name].values for name in ("u", "v", "w")),
            source.latitude.values, source.longitude.values, target,
        )
        for name, value in zip(("u", "v", "w"), filtered["tutorial"]):
            coarse[name].values[0, level] = value
    coarse.attrs.update({
        "horizontal_grid_spacing_degrees": spacing,
        "horizontal_grid_preparation": f"{spacing:g}-degree grid; spherical-harmonic cosine taper before resampling",
        "filter_pass_degree": limits["tutorial"][0],
        "filter_stop_degree": limits["tutorial"][1],
    })
    return coarse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--time", default="2020-09-01T00:00:00", help="exact UTC hour in ARCO-ERA5")
    parser.add_argument("--output", type=Path, required=True, help="new NetCDF input file")
    parser.add_argument("--raw-input", type=Path, help="reuse a previously saved ARCO-ERA5 subset")
    grid = parser.add_mutually_exclusive_group()
    grid.add_argument("--grid-spacing", type=float, choices=(0.25, 0.5, 1.0, 2.0), default=1.0,
                      help="output grid spacing in degrees (default: 1.0); 0.25 retains the native grid")
    grid.add_argument("--coarsen", action="store_const", const=2.0, dest="grid_spacing",
                      help="legacy shortcut for --grid-spacing 2.0")
    args = parser.parse_args()
    timestamp = np.datetime64(args.time, "ns")
    if np.isnat(timestamp):
        parser.error("--time must be a valid UTC time")
    if args.output.exists():
        raise FileExistsError(args.output)
    source = xr.open_zarr(fsspec.get_mapper(STORE), consolidated=True, chunks=None) \
        if args.raw_input is None else xr.open_dataset(args.raw_input)
    with source:
        if "time" in source.dims:
            selected = source[list(VARIABLES)].sel(time=timestamp, level=LEVELS).load()
        else:
            if np.datetime64(source.time.values, "ns") != timestamp:
                raise ValueError("cached data do not match the requested time")
            selected = source[list(VARIABLES)].sel(level=LEVELS).load()
    prepared = prepare(selected)
    prepared = coarsen_for_tutorial(prepared, args.grid_spacing)
    prepared.to_netcdf(args.output, mode="x")
    print(f"Prepared {args.output}; negative humidity values clipped: "
          f"{prepared.attrs['negative_humidity_count']}; "
          f"150 hPa reference radius: {prepared.attrs['reference_radius_m']:.12f} m")


if __name__ == "__main__":
    main()
