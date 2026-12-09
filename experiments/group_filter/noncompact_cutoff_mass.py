"""Measure omitted spherical endpoint mass for noncompact H kernels."""

import argparse

import numpy as np
from scipy.integrate import quad

from lossett.filtering.group_kernels import heat_fiber_moments


def cutoff_tail_fraction(kernel, effective_radius_km, multiplier, *, sphere_radius_km=6371.):
    """Return full-support H's scalar endpoint mass outside the cutoff."""
    if kernel not in ("gaussian", "heat"):
        raise ValueError("kernel must be 'gaussian' or 'heat'")
    if any(not np.isfinite(value) or value <= 0
           for value in (effective_radius_km, multiplier, sphere_radius_km)):
        raise ValueError("radii and multiplier must be positive and finite")
    scale = effective_radius_km / (2 * sphere_radius_km)
    cutoff = min(2 * scale * multiplier, np.pi)
    if cutoff == np.pi:
        return 0.
    peak_end = min(24 * scale, np.pi)

    def integrand(theta):
        if kernel == "gaussian":
            profile = np.exp(-(theta / (2 * scale))**2)
        else:
            profile = float(heat_fiber_moments(np.asarray(np.cos(theta)), scale**2)[0])
        return profile * np.sin(theta)

    def integral(start):
        points = [start, *([peak_end] if start < peak_end < np.pi else []), np.pi]
        return sum(quad(integrand, left, right, epsabs=1e-14, epsrel=1e-11, limit=200)[0]
                   for left, right in zip(points[:-1], points[1:]))

    total, tail = integral(0.), integral(cutoff)
    if not np.isfinite(total) or not np.isfinite(tail) or total <= 0 or not 0 <= tail <= total:
        raise ArithmeticError("could not resolve cutoff tail fraction")
    return tail / total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--radii-km", nargs="+", type=float, default=[400., 1000., 2000., 4000.])
    parser.add_argument("--multipliers", nargs="+", type=float, default=[2., 3., 4.])
    parser.add_argument("--sphere-radius-km", type=float, default=6371.)
    args = parser.parse_args()
    print("kernel,effective_radius_km,multiplier,omitted_mass_fraction")
    for kernel in ("gaussian", "heat"):
        for radius in args.radii_km:
            for multiplier in args.multipliers:
                tail = cutoff_tail_fraction(
                    kernel, radius, multiplier, sphere_radius_km=args.sphere_radius_km,
                )
                print(f"{kernel},{radius:g},{multiplier:g},{tail:.10g}")


if __name__ == "__main__":
    main()
