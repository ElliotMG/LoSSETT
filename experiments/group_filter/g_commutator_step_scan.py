"""Check finite-difference step convergence of the G-filter commutator scan."""

import argparse
import json
import os
import socket

import numpy as np

from g_vector_tensor_support_scan import (
    ROOT, evaluate, moment_kernels, peaks, scalar_origin_gradient,
)
from h_twice_quadrature_study import clenshaw_curtis_weights
from lossett.calc.compute_group_increments import _solid_angles


def step_sizes(degree, spacing):
    return [.02 / degree] + [spacing / factor for factor in (8, 32, 128, 512)]


def commutators(x, y, weights, splines, support, degree, steps, peak):
    _, vector, _, mass = evaluate(x, y, weights, splines, support, degree)

    def scalar(origin):
        return evaluate(origin, y, weights, splines, support, degree)[0]

    def normalized_scalar(origin):
        value = evaluate(origin, y, weights, splines, support, degree)
        return value[0] / value[3]

    return [{
        "step": step,
        "raw": float(np.linalg.norm(vector - scalar_origin_gradient(scalar, x, step)) / peak),
        "row": float(np.linalg.norm(vector / mass - scalar_origin_gradient(normalized_scalar, x, step)) / peak),
    } for step in steps]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=int, choices=(320, 640, 1280, 2560), default=320)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    out = ROOT / f"g_commutator_step_scan_{args.tag}"
    out.mkdir(exist_ok=False)
    nlat, nlon = 3 * args.grid // 2 + 1, 2 * args.grid
    lat = np.linspace(-np.pi / 2, np.pi / 2, nlat)
    lon = 2 * np.pi * np.arange(nlon) / nlon
    dlat, dlon = np.pi / (nlat - 1), 2 * np.pi / nlon
    spacing = max(dlat, dlon)
    weights = {
        "cell": _solid_angles(lat, lon),
        "clenshaw_curtis": np.broadcast_to(
            clenshaw_curtis_weights(nlat - 1)[:, None] * 2 * np.pi / nlon, (nlat, nlon)),
    }
    results = []
    for ratio in (2., 5., 10., 15.):
        splines, support = moment_kernels(ratio * spacing / 4)
        for row, phase_lat, phase_lon, degree in ((nlat - 1, 0., 0., 2), (nlat // 2, .5, .5, 4)):
            phi, lam = lat[row] + phase_lat * dlat, phase_lon * dlon
            x = np.array([np.cos(phi) * np.cos(lam), np.cos(phi) * np.sin(lam), np.sin(phi)])
            steps = step_sizes(degree, spacing)
            rows = np.flatnonzero(np.abs(lat - phi) <= support + 4 * max(steps) + 1e-9)
            y = np.stack((np.cos(lat[rows])[:, None] * np.cos(lon)[None, :],
                          np.cos(lat[rows])[:, None] * np.sin(lon)[None, :],
                          np.broadcast_to(np.sin(lat[rows])[:, None], (len(rows), nlon))),
                         axis=-1).reshape(-1, 3)
            for name, grid_weights in weights.items():
                values = commutators(x, y, grid_weights[rows].reshape(-1), splines, support,
                                     degree, steps, peaks(degree)[1])
                results.append({"radius_in_spacings": ratio, "latitude_degrees": float(np.rad2deg(phi)),
                                "phase_lon": phase_lon, "degree": degree, "quadrature": name,
                                "values": values})
        print(f"Finished G radius {ratio:g} spacings", flush=True)
    with (out / "results.json").open("x") as stream:
        json.dump({"host": socket.gethostname(), "job_id": os.environ.get("SLURM_JOB_ID"),
                   "grid": args.grid, "results": results}, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
