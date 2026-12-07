"""Compare horizontal LES transfer with an external FlowSieve executable."""

import argparse
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time

import ducc0
import numpy as np
import xarray as xr

from benchmarks.harmonic_scaling import file_hash
from experiments.group_filter.harmonic_derivatives import spectral_shell_fields
from experiments.group_filter.harmonic_vector_filter import _basis, _validate_grid, _validate_velocity
from experiments.group_filter.harmonic_vector_filter import filter_velocity, filter_velocity_product


RADIUS = 6_371_000.0
ROOT = Path(__file__).resolve().parents[1]


def prepare(field, degree, threads):
    """Project one horizontal field and construct its vector/tensor potentials."""
    lat, lon = _validate_grid(np.deg2rad(field.latitude.values), np.deg2rad(field.longitude.values),
                              degree, threads, 2)
    u, v, _ = _validate_velocity(lat, lon, np.asarray(field.u), np.asarray(field.v),
                                  np.zeros((len(lat), len(lon))))
    options = {"geometry": "CC", "nthreads": threads, "phi0": float(lon[0])}

    def analysis(values, spin, lmax):
        return ducc0.sht.analysis_2d(map=values[:, ::-1], spin=spin, lmax=lmax, **options)

    def synthesis(coefficients, spin, lmax, shape):
        return ducc0.sht.synthesis_2d(alm=coefficients, spin=spin, lmax=lmax,
                                      ntheta=shape[0], nphi=shape[1], **options)[:, ::-1]

    start = time.perf_counter()
    vector = analysis(np.stack((-v, u)), 1, degree)
    shape = (len(lat), len(lon))
    projected = synthesis(vector, 1, degree, shape)
    projection_seconds = time.perf_counter() - start
    start = time.perf_counter()
    potentials = np.zeros_like(vector)
    for m in range(degree + 1):
        ell = np.arange(max(m, 1), degree + 1)
        index = m * (2 * degree + 1 - m) // 2 + ell
        potentials[:, index] = RADIUS * vector[:, index] / np.sqrt(ell * (ell + 1))
    phi = synthesis(potentials[:1], 0, degree, shape)[0]
    psi = synthesis(potentials[1:], 0, degree, shape)[0]
    product_degree = 2 * degree
    fine = synthesis(vector, 1, degree, (product_degree + 2, 2 * product_degree + 1))
    fine_u, fine_v = fine[1], -fine[0]
    trace = analysis(((fine_u**2 + fine_v**2) / 2)[None], 0, product_degree)
    deviator = analysis(np.stack(((fine_v**2 - fine_u**2) / 2, -fine_u * fine_v)), 2, product_degree)
    count = (degree + 1) * (degree + 2) // 2
    fr, fp, ft = (np.zeros((1, count), dtype=complex) for _ in range(3))
    for m in range(degree + 1):
        ell = np.arange(m, degree + 1)
        dst = m * (2 * degree + 1 - m) // 2 + ell
        src = m * (2 * product_degree + 1 - m) // 2 + ell
        fr[0, dst] = trace[0, src]
        active = ell >= 2
        ll = ell[active]
        factor = -2 / np.sqrt((ll - 1) * ll * (ll + 1) * (ll + 2))
        fp[0, dst[active]] = factor * deviator[0, src[active]]
        ft[0, dst[active]] = factor * deviator[1, src[active]]
        fr[0, dst] += ell * (ell + 1) / 2 * fp[0, dst]
    tensors = [synthesis(coefficients, 0, degree, shape)[0] for coefficients in (fr, fp, ft)]
    potential_seconds = time.perf_counter() - start
    fields = dict(Phi=phi, Psi=psi, uiuj_F_r=tensors[0], uiuj_F_Phi=tensors[1],
                  uiuj_F_Psi=tensors[2], u_lat=-projected[0])
    if not all(np.isfinite(value).all() for value in fields.values()):
        raise ArithmeticError("nonfinite projected FlowSieve input")
    return lat, lon, projected[1], -projected[0], fields, projection_seconds, potential_seconds


def lossett_fields(lat, lon, u, v, degree, support, threads):
    scale = support / (4 * RADIUS)
    zero = np.zeros_like(u)
    start = time.perf_counter()
    filtered = filter_velocity(lat, lon, u, v, zero, scale, lmax=degree, threads=threads, kernel="gaussian")
    tensor = filter_velocity_product(lat, lon, u, v, zero, scale, lmax=degree, threads=threads, kernel="gaussian")
    filter_seconds = time.perf_counter() - start
    start = time.perf_counter()
    _, velocity, gradient, _ = spectral_shell_fields(lat, lon, *filtered, radius=RADIUS,
                                                      lmax=degree, threads=threads)
    stress = tensor - velocity[..., :, None] * velocity[..., None, :]
    transfer = -np.sum(stress * gradient, axis=(-2, -1))
    theta, east, _ = _basis(lat, lon)
    north = -theta

    def component(left, right):
        return np.einsum("...i,...ij,...j->...", left, tensor, right)

    result = {"east": np.sum(velocity * east, axis=-1), "north": np.sum(velocity * north, axis=-1),
              "uu": component(east, east), "uv": component(east, north), "vv": component(north, north),
              "horizontal_transfer": transfer}
    if not all(np.isfinite(value).all() for value in result.values()):
        raise ArithmeticError("nonfinite LoSSETT output")
    return result, filter_seconds, time.perf_counter() - start


def compare(flow, lossett, latitude_limit):
    lat = np.asarray(flow.latitude.values)
    mask = np.abs(lat) <= latitude_limit
    if not np.any(mask):
        raise ValueError("comparison latitude band contains no grid points")
    weights = np.cos(np.deg2rad(lat[mask]))[:, None] * np.ones(flow.sizes["longitude"])

    def field(name):
        return np.asarray(flow[name].isel(time=0, depth=0))

    def rms(value):
        if not np.isfinite(value[mask]).all():
            raise ValueError("nonfinite FlowSieve or LoSSETT data in comparison band")
        return float(np.sqrt(np.sum(weights * value[mask]**2) / weights.sum()))

    rho = float(flow.attrs["rho0"])
    radius = float(flow.attrs["R_earth"])
    if not np.isfinite(rho) or rho <= 0 or not np.isclose(radius, RADIUS, rtol=0, atol=1e-6):
        raise ValueError("FlowSieve density or radius is incompatible with the benchmark")
    u = field("u_lon_tor") + field("u_lon_pot")
    v = field("u_lat_tor") + field("u_lat_pot")
    uu, uv, vv = (field(name) for name in ("coarse_uu", "coarse_uv", "coarse_vv"))
    raw = field("Pi_Helm") / rho
    correction = ((uu - u*u)*v - (uv - u*v)*u) * np.tan(np.deg2rad(lat))[:, None] / radius
    fields = dict(east=u, north=v, uu=uu, uv=uv, vv=vv, horizontal_transfer=raw)
    metrics = {name: {"flowsieve_rms": rms(value), "lossett_rms": rms(lossett[name]),
                      "difference_rms": rms(value - lossett[name])} for name, value in fields.items()}
    metrics["connection_adjusted_diagnostic"] = {
        "difference_rms": rms(raw + correction - lossett["horizontal_transfer"]),
        "connection_rms": rms(correction)}
    pi_tot = field("Pi_tot") / rho
    metrics["pi_tot"] = {"flowsieve_rms": rms(pi_tot),
                         "lossett_rms": rms(lossett["horizontal_transfer"]),
                         "difference_rms": rms(pi_tot - lossett["horizontal_transfer"])}
    metrics["pi_tot_vs_pi_helm"] = {
        "difference_rms": rms(pi_tot - raw),
        "difference_after_helm_connection_adjustment_rms": rms(pi_tot - raw - correction)}
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--flowsieve", type=Path, required=True, help="external coarse_grain_helmholtz executable")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--lmax", type=int, required=True)
    parser.add_argument("--filter-scale-km", type=float, required=True,
                        help="FlowSieve Gaussian scale; its e-folding distance is half this value")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--latitude-limit", type=float, default=75.)
    args = parser.parse_args()
    if (args.lmax < 2 or args.threads < 1 or not np.isfinite(args.filter_scale_km) or args.filter_scale_km <= 0
            or not np.isfinite(args.latitude_limit) or not 0 < args.latitude_limit < 90):
        parser.error("invalid degree, thread count, support, or latitude limit")
    source, executable = args.input.resolve(strict=True), args.flowsieve.resolve(strict=True)
    if not executable.is_file() or not os.access(executable, os.X_OK):
        raise ValueError(f"FlowSieve executable is not executable: {executable}")
    directory = args.output_dir.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    with xr.open_dataset(source, decode_timedelta=False) as dataset:
        field = dataset.sel(pressure=200.).isel(time=0).transpose("latitude", "longitude").load()
    lat, lon, u, v, potentials, projection_time, potential_time = prepare(field, args.lmax, args.threads)
    coords = {"time": [0.], "depth": [0.], "latitude": field.latitude.values[1:-1],
              "longitude": field.longitude.values}
    flow_input = xr.Dataset(
        {name: (("time", "depth", "latitude", "longitude"), value[None, None, 1:-1])
         for name, value in potentials.items()}, coords=coords)
    input_path = directory / "potentials.nc"
    flow_input.to_netcdf(input_path, mode="x", encoding={name: {"_FillValue": 1e100} for name in potentials})
    xr.Dataset({"u": (("latitude", "longitude"), u), "v": (("latitude", "longitude"), v)},
               coords={"latitude": field.latitude.values, "longitude": field.longitude.values}).to_netcdf(
                   directory / "velocity.nc", mode="x")
    preparation_peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS=str(args.threads), OPENBLAS_NUM_THREADS="1")
    command = [str(executable), "--Helmholtz_input_file", str(input_path),
               "--velocity_input_file", str(input_path), "--uiuj_Helmholtz_input_file", str(input_path),
               "--vel_field", "u_lat", "--filter_scales", str(args.filter_scale_km * 1000)]
    start = time.perf_counter()
    log_path = directory / "flowsieve.log"
    with log_path.open("x") as log:
        process = subprocess.run(command, cwd=directory, env=env, stdout=log, stderr=subprocess.STDOUT)
    flow_wall = time.perf_counter() - start
    if process.returncode:
        raise RuntimeError(f"FlowSieve failed with exit code {process.returncode}; see {log_path}")
    flow_peak_rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    lossett_path = directory / "lossett.nc"
    lossett_command = [sys.executable, "-m", "benchmarks.horizontal_lossett", "--input",
                       str(directory / "velocity.nc"), "--output", str(lossett_path), "--lmax", str(args.lmax),
                       "--filter-scale-km", str(args.filter_scale_km), "--threads", str(args.threads)]
    start = time.perf_counter()
    lossett_log = directory / "lossett.log"
    with lossett_log.open("x") as log:
        process = subprocess.run(lossett_command, env=env, stdout=log, stderr=subprocess.STDOUT)
    lossett_wall = time.perf_counter() - start
    if process.returncode:
        raise RuntimeError(f"LoSSETT failed with exit code {process.returncode}; see {lossett_log}")
    with (directory / "lossett.json").open() as stream:
        lossett_metrics = json.load(stream)
    flow_path = directory / f"filter_{args.filter_scale_km:.6g}km.nc"
    with xr.open_dataset(flow_path) as flow, xr.open_dataset(lossett_path) as lossett:
        if not np.isclose(float(flow.attrs["filter_scale"]), args.filter_scale_km * 1000, rtol=1e-12):
            raise ValueError("FlowSieve output filter scale does not match the request")
        if float(flow.attrs["KERNEL_OPT"]) != 2:
            raise ValueError("FlowSieve executable must use its Gaussian kernel (KERNEL_OPT=2)")
        np.testing.assert_allclose(flow.latitude.values, coords["latitude"], rtol=0, atol=1e-10)
        np.testing.assert_allclose(flow.longitude.values, coords["longitude"], rtol=0, atol=1e-10)
        np.testing.assert_allclose(lossett.latitude.values, flow.latitude.values, rtol=0, atol=1e-10)
        np.testing.assert_allclose(lossett.longitude.values, flow.longitude.values, rtol=0, atol=1e-10)
        interior = {name: lossett[name].values for name in lossett.data_vars}
        metrics = compare(flow, interior, args.latitude_limit)
        flow_attrs = {name: float(flow.attrs[name]) for name in ("rho0", "R_earth", "KERNEL_OPT")}
    summary = {"input": str(source), "input_sha256": file_hash(source), "flowsieve": str(executable),
               "flowsieve_sha256": file_hash(executable),
               "flowsieve_output_attributes": flow_attrs, "lmax": args.lmax, "filter_scale_km": args.filter_scale_km,
               "time_utc": str(field.time.values), "pressure_hpa": 200.,
               "grid_shape": [len(lat), len(lon)], "threads": args.threads,
               "latitude_limit": args.latitude_limit, "command": command,
               "common_projection_seconds": projection_time, "flow_potential_preparation_seconds": potential_time,
               "flow_process_wall_seconds": flow_wall, "flow_peak_rss_kib": flow_peak_rss,
               "lossett_process_wall_seconds": lossett_wall, "lossett": lossett_metrics, "metrics": metrics,
               "preparation_peak_rss_kib": preparation_peak_rss,
               "orchestration_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               "host": platform.node(), "platform": platform.platform(), "python": sys.version,
               "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
               "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
               "benchmark_source_sha256": {
                   str(path.relative_to(ROOT)): file_hash(path)
                   for path in (ROOT / "benchmarks/flowsieve_horizontal.py",
                                ROOT / "benchmarks/horizontal_lossett.py",
                                ROOT / "experiments/group_filter/harmonic_vector_filter.py",
                                ROOT / "experiments/group_filter/harmonic_derivatives.py")},
               "note": "The FlowSieve process includes startup, I/O and additional native diagnostics; "
                       "it is not equivalent to LoSSETT compute time. Potentials use a harmonic helper, not "
                       "FlowSieve's native projection. FlowSieve's discrete kernel search differs slightly "
                       "from the spherical five-width cutoff used for LoSSETT. "
                       "The connection-adjusted quantity is a separate diagnostic, not native Pi_Helm."}
    with (directory / "summary.json").open("x") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
