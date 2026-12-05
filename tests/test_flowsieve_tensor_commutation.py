"""Check the manufactured tensor-divergence comparison independently of FlowSieve."""

import numpy as np
import pytest
import xarray as xr

from experiments.group_filter.harmonic_vector_filter import _response
from experiments.group_filter.validate_flowsieve_tensor_commutation import RADIUS, SUPPORT, measure


@pytest.mark.parametrize("case", ["isotropic", "spheroidal", "toroidal"])
def test_manufactured_tensor_divergence(case, tmp_path):
    latitude = np.arange(-89., 90., 1.)
    longitude = np.arange(0., 360., 1.)
    lat, lon = np.meshgrid(np.deg2rad(latitude), np.deg2rad(longitude), indexing="ij")
    s, c = np.sin(lat), np.cos(lat)
    zeros = np.zeros_like(lat)
    if case == "isotropic":
        response = _response(SUPPORT/(4*RADIUS), 1, "les")[1]
        ee = nn = response*100*s
        en = zeros
        east, north = zeros, response*100*c/RADIUS
    elif case == "spheroidal":
        response = _response(SUPPORT/(4*RADIUS), 2, "les")[2]
        ee = np.full_like(lat, (1-response)*100/3)
        nn = response*100*c*c + ee
        en = zeros
        east, north = zeros, -response*300*s*c/RADIUS
    else:
        response = _response(SUPPORT/(4*RADIUS), 2, "les")[2]
        ee = response*200*s*np.cos(2*lon)
        en = -response*100*(1+s*s)*np.sin(2*lon)
        nn = -ee
        east = -response*400*s*c*np.sin(2*lon)/RADIUS
        north = -response*400*c*np.cos(2*lon)/RADIUS
    fields = {"coarse_uu": ee, "coarse_uv": en, "coarse_vv": nn,
              "u_lon_tor": east, "u_lon_pot": zeros,
              "u_lat_tor": north, "u_lat_pot": zeros}
    data = xr.Dataset(
        {name: (("time", "depth", "latitude", "longitude"), field[None, None])
         for name, field in fields.items()},
        coords={"time": [0.], "depth": [0.], "latitude": latitude, "longitude": longitude},
    )
    path = tmp_path / "filtered.nc"
    data.to_netcdf(path)
    result = measure(path, case)
    assert result["filtered_divergence_error_rms"] < 1e-14
    assert result["commutator_rms"] / result["analytic_filtered_divergence_rms"] < 1e-5
