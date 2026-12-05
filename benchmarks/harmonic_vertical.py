"""Measure vertical-stencil convergence on an analytically specified radial flow."""

import argparse
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time

import numpy as np
from scipy.integrate import quad
import xarray as xr

from benchmarks.harmonic_scaling import file_hash
from experiments.group_filter.benchmark_fft_map import COMPONENTS
from experiments.group_filter.harmonic_fixed_field_convergence import difference_metrics
from experiments.group_filter.harmonic_increment_filter import calculate_increment
from experiments.group_filter.harmonic_les_filter import calculate_les


ROOT = Path(__file__).resolve().parents[1]
PRESSURE = 2.
DENSITY = 1.3
GRAVITY = 0.8
RADIUS = 4.2
DENSITY_EXPONENT = 0.1


def analytic_transfer(latitude, longitude, scale):
    """Continuum reference for w=A(p) sin(latitude), u=v=0."""
    def integral(degree):
        def integrand(theta):
            profile = np.exp(-1 / (1 - (theta / (2 * scale))**2))
            return profile * np.sin(theta) * np.polynomial.legendre.Legendre.basis(degree)(np.cos(theta))

        return quad(integrand, 0, 2 * scale, epsabs=1e-13, epsrel=1e-13)[0]

    h = np.array([integral(degree) for degree in range(4)])
    h /= h[0]
    g = h**2
    mu = np.broadcast_to(np.sin(latitude)[:, None], (len(latitude), len(longitude)))
    p2 = (3 * mu**2 - 1) / 2
    p3 = (5 * mu**3 - 3 * mu) / 2
    amplitude = 1.
    radial_rate = -DENSITY * GRAVITY * 0.2
    log_density_rate = -DENSITY * GRAVITY * DENSITY_EXPONENT
    stress = amplitude**2 * (1 / 3 + 2 * h[2] * p2 / 3 - (h[1] * mu)**2)
    les_normal = -stress * h[1] * mu * radial_rate
    second = 1 / 3 + 2 * g[2] * p2 / 3 - 2 * g[1] * mu**2 + mu**2
    third = (3 * g[1] * mu / 5 + 2 * g[3] * p3 / 5
             - 3 * mu * (1 / 3 + 2 * g[2] * p2 / 3) + 3 * g[1] * mu**3 - mu**3)
    structure = amplitude**2 * second
    flux = amplitude**3 * third
    flux_rate = -DENSITY * GRAVITY * 3 * amplitude**2 * 0.2 * third
    vertical = -0.25 * (flux_rate + 3 * radial_rate * mu * structure + 2 * flux / RADIUS
                        + log_density_rate * (flux + amplitude * mu * structure))
    mixed = -amplitude * mu * structure / (2 * RADIUS)
    zero = np.zeros_like(mu)
    return np.stack((np.stack((vertical + mixed, zero, zero, vertical, mixed), axis=-1),
                     np.stack((les_normal, zero, zero, les_normal, zero), axis=-1)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=float, nargs="+", default=[0.4, 0.2, 0.1, 0.05],
                        help="strictly decreasing nondimensional pressure half-widths")
    parser.add_argument("--nlat", type=int, default=17)
    parser.add_argument("--nlon", type=int, default=32)
    parser.add_argument("--lmax", type=int, default=8)
    parser.add_argument("--scale", type=float, default=0.7, help="LES angular scale in radians")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if (len(args.steps) < 2 or not all(np.isfinite(h) and 0 < h < PRESSURE for h in args.steps)
            or any(a <= b for a, b in zip(args.steps, args.steps[1:]))
            or args.lmax < 3 or args.nlat < args.lmax + 2 or args.nlon < 2 * args.lmax + 1
            or not np.isfinite(args.scale) or not 0 < args.scale < np.pi / 2 or args.threads < 1):
        parser.error("invalid decreasing steps, grid, degree, scale or thread count")

    directory = args.output_dir.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    revision = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True)
    status = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"], capture_output=True, text=True)
    if revision.returncode or status.returncode:
        raise RuntimeError(f"cannot record Git provenance: {revision.stderr}{status.stderr}")
    latitude = np.linspace(-np.pi / 2, np.pi / 2, args.nlat)
    longitude = 0.37 + np.arange(args.nlon) * 2 * np.pi / args.nlon
    reference = analytic_transfer(latitude, longitude, args.scale)
    records, transfers, pressures, densities, radii_set = [], [], [], [], []
    for step in args.steps:
        offset = np.array([-step, 0., step])
        pressure = PRESSURE + offset
        density = DENSITY * np.exp(DENSITY_EXPONENT * offset)
        radii = RADIUS + (np.exp(-DENSITY_EXPONENT * offset) - 1) / (DENSITY * GRAVITY * DENSITY_EXPONENT)
        if np.any(radii <= 0):
            raise ValueError(f"step {step} produces a nonpositive radius")
        amplitude = 1 + 0.2 * offset + 0.3 * offset**2 + 0.1 * offset**3
        radial = np.broadcast_to(amplitude[:, None, None] * np.sin(latitude)[None, :, None],
                                 (3, args.nlat, args.nlon))
        zero = np.zeros_like(radial)
        started = time.perf_counter()
        increment = calculate_increment(latitude, longitude, radii, pressure, density, GRAVITY,
                                        zero, zero, radial, args.scale, lmax=args.lmax, threads=args.threads)
        increment_seconds = time.perf_counter() - started
        started = time.perf_counter()
        les = calculate_les(latitude, longitude, radii, pressure, density, GRAVITY,
                            zero, zero, radial, args.scale, lmax=args.lmax, threads=args.threads)[0]
        les_seconds = time.perf_counter() - started
        values = np.stack((increment, les))
        error = difference_metrics(values, reference, latitude, longitude)
        closure = np.max(np.abs(values[..., 0] - values[..., 1:].sum(axis=-1)), axis=(1, 2))
        records.append({"step": step, "pressure": pressure.tolist(), "density": density.tolist(),
                        "radii": radii.tolist(), "increment_seconds": increment_seconds,
                        "les_seconds": les_seconds, "closure_max_abs": closure.tolist(),
                        "difference_from_analytic": error})
        transfers.append(values)
        pressures.append(pressure)
        densities.append(density)
        radii_set.append(radii)
        print(f"pressure half-width={step:g}: transfers complete", flush=True)

    for previous, current in zip(records, records[1:]):
        previous_error = np.asarray(previous["difference_from_analytic"]["global"]["max_abs"])[:, 0]
        current_error = np.asarray(current["difference_from_analytic"]["global"]["max_abs"])[:, 0]
        current["total_max_error_order"] = [
            float(np.log(before / after) / np.log(previous["step"] / current["step"]))
            if before > 0 and after > 0 else None for before, after in zip(previous_error, current_error)
        ]
    output = directory / "transfers.nc"
    dims = ("step", "formulation", "latitude", "longitude", "component")
    xr.Dataset(
        {"transfer": (dims, np.stack(transfers)),
         "analytic_transfer": (dims[1:], reference),
         "pressure": (("step", "level"), np.stack(pressures)),
         "density": (("step", "level"), np.stack(densities)),
         "radius": (("step", "level"), np.stack(radii_set))},
        coords={"step": args.steps, "formulation": ["increment", "les"], "latitude": np.rad2deg(latitude),
                "longitude": np.rad2deg(longitude), "component": list(COMPONENTS), "level": [0, 1, 2]},
        attrs={"units": "nondimensional", "input": "w=A(p) sin(latitude), u=v=0",
               "amplitude": "A(p)=1+0.2q+0.3q^2+0.1q^3, q=p-2",
               "density_profile": "rho(p)=1.3 exp(0.1(p-2))",
               "lmax": args.lmax, "les_angular_scale": args.scale},
    ).to_netcdf(output, mode="x")
    with xr.open_dataset(output) as saved:
        np.testing.assert_array_equal(saved.transfer.values, np.stack(transfers))
        np.testing.assert_array_equal(saved.analytic_transfer.values, reference)
    files = ("benchmarks/harmonic_vertical.py", "experiments/group_filter/harmonic_increment_filter.py",
             "experiments/group_filter/harmonic_les_filter.py", "experiments/group_filter/harmonic_vector_filter.py",
             "experiments/group_filter/harmonic_derivatives.py", "src/lossett/filtering/group_kernels.py")
    summary = {
        "output": str(output), "units": "nondimensional", "grid_shape": [args.nlat, args.nlon],
        "lmax": args.lmax, "les_angular_scale": args.scale, "threads": args.threads,
        "formulations": ["increment", "les"], "components": list(COMPONENTS), "steps": records,
        "peak_rss_kib_main_process": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "git_revision": revision.stdout.strip(), "git_status": status.stdout,
        "source_sha256": {path: file_hash(ROOT / path) for path in files},
        "host": platform.node(), "platform": platform.platform(), "python": sys.version,
        "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "note": "The same continuous manufactured field is sampled at each pressure stencil. "
                "The analytic reference uses continuum radial derivatives and independent kernel quadrature. "
                "It does not establish real-atmosphere or boundary accuracy; small steps may reach an "
                "angular-quadrature or floating-point error floor.",
    }
    with (directory / "summary.json").open("x") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
