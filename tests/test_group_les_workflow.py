import numpy as np
import pytest
import xarray as xr

from lossett.calc.compute_group_les import les_dataset, main
from lossett.calc.group_increments import full_velocity_gradient, latlon_shell_fields


def radial_dataset():
    lat = np.linspace(-90., 90., 9)
    lon = np.arange(16) * 360 / 16
    radius = np.array([3., 4., 5.])
    shape = (1, len(radius), len(lat), len(lon))
    radial = np.broadcast_to(radius[None, :, None, None], shape)
    ds = xr.Dataset(
        {"u": (("time", "height", "latitude", "longitude"), np.zeros(shape)),
         "v": (("time", "height", "latitude", "longitude"), np.zeros(shape)),
         "w": (("time", "height", "latitude", "longitude"), radial)},
        coords={"time": [0], "height": radius - radius[0], "latitude": lat, "longitude": lon},
    )
    return ds, radius


def test_radial_filtered_field_has_full_curvature_and_radial_gradient():
    ds, radii = radial_dataset()
    result = les_dataset(
        ds, time_index=0, level_dim="height", coordinate_type="height", coordinate_unit="m",
        radii=radii, heat_time=0.4, normalization="row", quadrature_tolerance=1.,
    )
    np.testing.assert_allclose(result.velocity_gradient, np.broadcast_to(np.eye(3), (3, 9, 16, 3, 3)),
                               atol=2e-14)
    np.testing.assert_allclose(result.total, 0, atol=1e-13)
    assert result.total.attrs["units"] == "m2 s-3"


def test_pressure_gradient_uses_hydrostatic_conversion():
    ds, _ = radial_dataset()
    ds = ds.rename({"height": "pressure"}).assign_coords(pressure=[1000., 900., 800.])
    radii = np.array([100., 110., 120.])
    ds["w"] = xr.ones_like(ds.w) * xr.DataArray(radii, dims="pressure")
    result = les_dataset(
        ds, time_index=0, level_dim="pressure", coordinate_type="pressure", coordinate_unit="Pa",
        radii=radii, reference_density=[1., 1., 1.], gravity=10., heat_time=0.4,
        normalization="row", quadrature_tolerance=1.,
    )
    np.testing.assert_allclose(result.velocity_gradient, np.broadcast_to(np.eye(3), (3, 9, 16, 3, 3)),
                               atol=2e-13)
    with pytest.raises(ValueError, match="hydrostatic"):
        les_dataset(ds, time_index=0, level_dim="pressure", coordinate_type="pressure", coordinate_unit="Pa",
                    radii=radii + [0, 0, 1], reference_density=[1., 1., 1.], gravity=10., heat_time=0.4)


def test_exactly_degenerate_angles_remain_nan(monkeypatch):
    ds, radii = radial_dataset()

    def zero_filter(*args, **kwargs):
        return {"vector": np.zeros(3), "tensor": np.zeros((3, 3)), "kernel_mass": 1.}

    monkeypatch.setattr("lossett.calc.compute_group_les.group_filter_shell", zero_filter)
    result = les_dataset(ds, time_index=0, level_dim="height", coordinate_type="height", coordinate_unit="m",
                         radii=radii, heat_time=0.4)
    assert np.isnan(result.cos_mixed_angle).all()
    assert np.isnan(result.cos_twice_principal_angle).all()


def test_full_gradient_converges_for_solid_body_rotation():
    errors = []
    expected = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 0.]])
    for nlat in (19, 37):
        lat = np.linspace(-np.pi / 2, np.pi / 2, nlat)
        lon = np.arange(2 * (nlat - 1)) * 2 * np.pi / (2 * (nlat - 1))
        radius = 3.
        u = np.broadcast_to(radius * np.cos(lat)[:, None], (len(lat), len(lon)))
        points, velocity, horizontal, gradw = latlon_shell_fields(
            lat, lon, u, np.zeros_like(u), np.zeros_like(u), radius=radius,
        )
        derivative = np.cross([0., 0., 1.], points)
        gradient = full_velocity_gradient(points, velocity, horizontal, gradw, derivative, radius)
        errors.append(np.max(np.abs(gradient[2:-2] - expected)))
    assert errors[1] < errors[0] * 0.3
    assert errors[1] < 0.002


def test_real_filter_workflow_closes_and_preserves_orientation_factors():
    ds, radii = radial_dataset()
    lat = np.deg2rad(ds.latitude.values)
    lon = np.deg2rad(ds.longitude.values)
    ds["u"] = ds.u + xr.DataArray(np.cos(lat)[:, None] * np.ones((1, len(lon))),
                                   dims=("latitude", "longitude"))
    ds["v"] = ds.v + xr.DataArray(np.sin(lon)[None, :] * np.cos(lat)[:, None],
                                   dims=("latitude", "longitude"))
    result = les_dataset(
        ds, time_index=0, level_dim="height", coordinate_type="height", coordinate_unit="m",
        radii=radii, heat_time=0.4, normalization="row", quadrature_tolerance=1.,
    )
    parts = result.horizontal_isotropic + result.horizontal_deviatoric + result.vertical_normal + result.mixed
    np.testing.assert_allclose(parts, result.total, atol=1e-13)
    dev = (-2 * result.deviatoric_stress_magnitude * result.deviatoric_strain_magnitude
           * result.cos_twice_principal_angle)
    mixed = (-2 * result.mixed_stress_magnitude * result.mixed_strain_magnitude * result.cos_mixed_angle)
    np.testing.assert_allclose(dev, result.horizontal_deviatoric, atol=1e-13)
    np.testing.assert_allclose(mixed, result.mixed, atol=1e-13)


def test_rejects_mismatched_height_and_radii():
    ds, radii = radial_dataset()
    with pytest.raises(ValueError, match="height"):
        les_dataset(ds, time_index=0, level_dim="height", coordinate_type="height", coordinate_unit="m",
                    radii=radii + [0, 0, 1], heat_time=0.4)


def test_cli_writes_and_refuses_to_overwrite(tmp_path):
    ds, radii = radial_dataset()
    source, output = tmp_path / "velocity.nc", tmp_path / "les.zarr"
    ds.to_netcdf(source)
    args = [
        "--velocity-file", str(source), "--output", str(output), "--time-index", "0",
        "--level-dim", "height", "--coordinate-type", "height", "--coordinate-unit", "m",
        "--radii", *map(str, radii), "--heat-time", "0.4", "--normalization", "row",
        "--quadrature-tolerance", "1",
    ]
    main(args)
    with xr.open_zarr(output) as result:
        assert result.attrs["normalization"] == "row"
        assert result.velocity_gradient.dims == ("level", "latitude", "longitude", "component",
                                                 "derivative_component")
        np.testing.assert_allclose(result.velocity_gradient[1], np.broadcast_to(np.eye(3), (9, 16, 3, 3)),
                                   atol=2e-14)
    with pytest.raises(FileExistsError):
        main(args)
