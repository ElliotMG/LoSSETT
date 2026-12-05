"""Evaluate real-field local and spectral matched-filter transfer budgets."""

import argparse
import json
import os
from pathlib import Path
import socket
import time

import numpy as np
import xarray as xr

from experiments.group_filter.harmonic_transfer_budget import _mean, calculate_budget
from experiments.group_filter.harmonic_vector_filter import _response
from lossett.calc.group_increments import hydrostatic_radius
from tools.benchmark_real_fields import standard_atmosphere


MAPS = ("increment", "les", "flux_divergence", "horizontal_flux_divergence",
        "radial_flux_divergence", "endpoint", "continuity", "residual", "continuity_defect")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--support-km", type=float, required=True)
    parser.add_argument("--lmax", type=int, required=True)
    parser.add_argument("--vertical-step-fraction", type=float, default=1.)
    args = parser.parse_args()
    report_path = args.output.with_suffix(".json")
    if args.output.exists() or report_path.exists():
        raise FileExistsError("budget output or report already exists")
    if not np.isfinite(args.support_km) or args.support_km <= 0:
        raise ValueError("support must be positive and finite")
    if not np.isfinite(args.vertical_step_fraction) or not 0 < args.vertical_step_fraction <= 1:
        raise ValueError("vertical step fraction must be in (0, 1]")
    start = time.perf_counter()
    with xr.open_dataset(args.input, decode_timedelta=False) as source:
        field = source.sel(pressure=[150., 200., 250.]).isel(time=0).load()
    with xr.open_dataset(args.reference) as reference:
        if (Path(reference.attrs["source"]).resolve() != args.input.resolve()
                or np.datetime64(reference.attrs["time_utc"], "ns") != np.datetime64(field.time.values, "ns")
                or reference.attrs["pressure_pa"] != 20000.
                or reference.attrs["g_support_radius_m"] != args.support_km * 1000):
            raise ValueError("reference does not match the input, time, pressure and support")
        for coordinate in ("latitude", "longitude"):
            np.testing.assert_array_equal(reference[coordinate].values, field[coordinate].values)
        reference_values = reference.transfer.sel(component="total", formulation=["increment", "les"]).values
        reference_lmax = int(reference.attrs["input_projection_lmax"])
    lat, lon = np.deg2rad(field.latitude.values), np.deg2rad(field.longitude.values)
    original_pressure = np.asarray(field.pressure.values, dtype=float) * 100
    density, height, gravity = standard_atmosphere(original_pressure)
    original_radii = hydrostatic_radius(original_pressure, density, gravity, 6371000. + height[0])
    arrays = [np.asarray(field[name].transpose("pressure", "latitude", "longitude"), dtype=float)
              for name in ("u", "v", "w")]
    pressure = original_pressure[1] + args.vertical_step_fraction * (original_pressure - original_pressure[1])
    if args.vertical_step_fraction != 1:
        weights = np.array([[np.prod([(value - original_pressure[k]) / (original_pressure[j] - original_pressure[k])
                                     for k in range(3) if k != j]) for j in range(3)] for value in pressure])
        arrays = [np.einsum("ij,jkl->ikl", weights, value) for value in arrays]
        density, height, gravity = standard_atmosphere(pressure)
        radii = hydrostatic_radius(pressure, density, gravity, 6371000. + height[0])
        radii += original_radii[1] - radii[1]
    else:
        radii = original_radii
    scale = args.support_km * 1000 / (4 * radii[1])
    result = calculate_budget(lat, lon, radii, pressure, density, gravity, *arrays, scale, lmax=args.lmax)
    if not all(np.isfinite(value).all() for value in result.values()):
        raise ArithmeticError("nonfinite transfer budget")
    np.testing.assert_allclose(result["weighted_spectral_work"], result["direct_filtered_nonlinear_work"],
                               rtol=2e-9, atol=1e-12)
    difference = result["increment"] - result["les"]
    stats = {key: {"mean": float(_mean(value)), "rms": float(np.sqrt(_mean(value**2))),
                   "max_abs": float(np.max(np.abs(value)))}
             for key, value in ((key, result[key]) for key in MAPS)}
    stats["increment_minus_les"] = {"mean": float(_mean(difference)),
                                     "rms": float(np.sqrt(_mean(difference**2))),
                                     "max_abs": float(np.max(np.abs(difference)))}
    for i, method in enumerate(("increment", "les")):
        delta = result[method] - reference_values[i]
        stats[f"{method}_minus_l{reference_lmax}_reference"] = {
            "rms": float(np.sqrt(_mean(delta**2))), "max_abs": float(np.max(np.abs(delta)))}
    data_vars = {key: (("latitude", "longitude"), result[key],
                       {"units": "s-1" if key == "continuity_defect" else "m2 s-3"}) for key in MAPS}
    data_vars.update({key: (("degree",), result[key], {"units": "m2 s-3"})
                      for key in ("degree_work", "sharp_lowpass_work")})
    data_vars["h_response"] = (("degree",), _response(scale, args.lmax, "les"))
    dataset = xr.Dataset(data_vars, coords={"latitude": field.latitude.values,
                                           "longitude": field.longitude.values,
                                           "degree": np.arange(args.lmax + 1)},
                         attrs={"source": str(args.input), "reference": str(args.reference),
                                "time_utc": str(field.time.values), "pressure_pa": float(pressure[1]),
                                "stencil_pressure_pa": pressure, "stencil_radii_m": radii,
                                "reference_density": density, "g_support_radius_m": args.support_km * 1000,
                                "input_lmax": args.lmax, "reference_lmax": reference_lmax,
                                "vertical_step_fraction": args.vertical_step_fraction,
                                "vertical_interpolation": ("none" if args.vertical_step_fraction == 1
                                                           else "quadratic in pressure through original three levels"),
                                "identity": "D_G - Pi_H = div_rho(B) + endpoint + continuity + residual",
                                "spectral_work_sign": "degree_work=-Re(u_l* n_l); "
                                                      "sharp_lowpass_work=-cumsum(degree_work)",
                                "caveats": "Three pressure levels and reference-radius shells; "
                                           "bandlimited input differs from high-bandwidth reference; "
                                           "finite radial stencil and projected filter moments leave residual."})
    dataset.to_netcdf(args.output, mode="x")
    with xr.open_dataset(args.output) as saved:
        for key in MAPS:
            np.testing.assert_array_equal(saved[key].values, result[key])
    report = {"input": str(args.input), "reference": str(args.reference), "support_km": args.support_km,
              "lmax": args.lmax, "reference_lmax": reference_lmax, "statistics": stats,
              "vertical_step_fraction": args.vertical_step_fraction,
              "stencil_pressure_pa": pressure.tolist(),
              "weighted_spectral_work": float(result["weighted_spectral_work"]),
              "direct_filtered_nonlinear_work": float(result["direct_filtered_nonlinear_work"]),
              "sharp_cutoff_work": {str(n): float(result["sharp_lowpass_work"][n])
                                    for n in (1, 2, 4, 10, 20, 40, 100) if n <= args.lmax},
              "elapsed_seconds": time.perf_counter() - start, "host": socket.gethostname(),
              "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
              "note": "The degree work is nonlinear shell advection, not full-volume flux. "
                      "Radial transport, continuity and the discrete residual remain explicit."}
    with report_path.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
