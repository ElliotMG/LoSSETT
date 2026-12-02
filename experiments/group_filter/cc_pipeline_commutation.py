"""Compare discrete lat-lon derivative commutators with cell and CC quadrature."""

import argparse
import json
import os
import socket
import sys

import numpy as np

from g_vector_tensor_support_scan import A, RADIUS, ROOT, moment_kernels
from h_twice_quadrature_study import clenshaw_curtis_weights
from lossett.calc.compute_group_increments import _solid_angles
from lossett.calc.group_increments import _transport, latlon_shell_fields


def direction(latitude, longitude):
    return np.array([np.cos(latitude) * np.cos(longitude),
                     np.cos(latitude) * np.sin(longitude), np.sin(latitude)])


def basis(latitude, longitude):
    east = np.array([-np.sin(longitude), np.cos(longitude), 0.])
    north = np.array([-np.sin(latitude) * np.cos(longitude),
                      -np.sin(latitude) * np.sin(longitude), np.cos(latitude)])
    return east, north


def manufactured_fields(points):
    scalar = points @ A
    gradient = A - scalar[..., None] * points
    return scalar, gradient, np.cross(points, gradient)


def field_grid(grid):
    latitude = np.linspace(-np.pi / 2, np.pi / 2, 3 * grid // 2 + 1)
    longitude = 2 * np.pi * np.arange(2 * grid) / (2 * grid)
    la, lo = np.meshgrid(latitude, longitude, indexing="ij")
    points = np.stack((np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)), axis=-1)
    east = np.stack((-np.sin(lo), np.cos(lo), np.zeros_like(lo)), axis=-1)
    north = np.stack((-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)), axis=-1)
    scalar, gradient, rotation = manufactured_fields(points)
    zero = np.zeros_like(scalar)
    _, _, _, discrete_gradient = latlon_shell_fields(latitude, longitude, zero, zero, scalar, radius=1.)

    def vector_derivative(vector):
        u = np.sum(vector * east, axis=-1)
        v = np.sum(vector * north, axis=-1)
        return latlon_shell_fields(latitude, longitude, u, v, zero, radius=1.)[2]

    grad = vector_derivative(gradient)
    rot_grad = vector_derivative(rotation)
    curl_vector = np.stack((rot_grad[..., 2, 1] - rot_grad[..., 1, 2],
                            rot_grad[..., 0, 2] - rot_grad[..., 2, 0],
                            rot_grad[..., 1, 0] - rot_grad[..., 0, 1]), axis=-1)
    return {"latitude": latitude, "longitude": longitude, "points": points, "scalar": scalar,
            "gradient": gradient, "rotation": rotation, "discrete_gradient": discrete_gradient,
            "divergence": np.trace(grad, axis1=-2, axis2=-1), "curl": np.sum(curl_vector * points, axis=-1)}


def local_derivatives(latitude, longitude, dlat, dlon, evaluate):
    east, north = basis(latitude, longitude)
    center = evaluate(direction(latitude, longitude))
    west = evaluate(direction(latitude, longitude - dlon))
    eastward = evaluate(direction(latitude, longitude + dlon))
    south = evaluate(direction(latitude - dlat, longitude))
    northward = evaluate(direction(latitude + dlat, longitude))
    gradient = (east * (eastward[0] - west[0]) / (2 * dlon * np.cos(latitude))
                + north * (northward[0] - south[0]) / (2 * dlat))
    ewest, nwest = basis(latitude, longitude - dlon)
    eeast, neast = basis(latitude, longitude + dlon)
    _, nsouth = basis(latitude - dlat, longitude)
    _, nnorth = basis(latitude + dlat, longitude)
    divergence = ((eastward[1] @ eeast - west[1] @ ewest) / (2 * dlon)
                  - np.sin(latitude) * (center[1] @ north)) / np.cos(latitude)
    divergence += (northward[1] @ nnorth - south[1] @ nsouth) / (2 * dlat)
    curl = ((eastward[2] @ neast - west[2] @ nwest) / (2 * dlon)
            + np.sin(latitude) * (center[2] @ east)) / np.cos(latitude)
    curl -= (northward[2] @ east - south[2] @ east) / (2 * dlat)
    return gradient, divergence, curl


def filter_at(x, data, weights, splines, support, *, return_mass=False):
    points = data["points"].reshape(-1, 3)
    distance = np.arccos(np.clip(points @ x, -1, 1))
    inside = distance < support
    y = points[inside]
    w = weights.ravel()[inside]
    g, h = splines[0](distance[inside]), splines[1](distance[inside])

    def scalar(name):
        return float(np.sum(w * g * data[name].ravel()[inside]))

    def vector(name):
        v = data[name].reshape(-1, 3)[inside]
        transported = _transport(v, y, np.broadcast_to(x, y.shape))
        return np.einsum("n,ni->i", w * h, transported)

    result = (scalar("scalar"), vector("gradient"), vector("rotation"),
              vector("discrete_gradient"), scalar("divergence"), scalar("curl"))
    return (*result, float(np.sum(w * g))) if return_mass else result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grids", nargs="+", type=int, default=(80, 160, 320))
    parser.add_argument("--radii-km", nargs="+", type=float, default=(1000., 4000.))
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    if any(grid < 4 for grid in args.grids):
        parser.error("grids must be at least 4")
    if any(not 0 < radius < np.pi * RADIUS / 1000 for radius in args.radii_km):
        parser.error("G radii must be positive and smaller than pi times the sphere radius")
    out = ROOT / f"cc_pipeline_commutation_{args.tag}"
    out.mkdir(exist_ok=False)
    results = []
    for radius_km in args.radii_km:
        splines, support = moment_kernels(radius_km * 1000 / (4 * RADIUS))
        for grid in args.grids:
            data = field_grid(grid)
            lat, lon = data["latitude"], data["longitude"]
            nlat, nlon = len(lat), len(lon)
            quadratures = {
                "cell": _solid_angles(lat, lon),
                "clenshaw_curtis": np.broadcast_to(
                    clenshaw_curtis_weights(nlat - 1)[:, None] * 2 * np.pi / nlon, (nlat, nlon)),
            }
            for name, weights in quadratures.items():
                for latitude in (0., np.pi / 4, np.deg2rad(80.)):
                    row = int(np.argmin(np.abs(lat - latitude)))
                    latitude, longitude = lat[row], lon[0]
                    def filtered(x):
                        return filter_at(x, data, weights, splines, support)
                    center = filtered(direction(latitude, longitude))
                    gradient, divergence, curl = local_derivatives(
                        latitude, longitude, lat[1] - lat[0], lon[1] - lon[0], filtered)
                    results.append({
                        "grid": grid, "G_radius_km": radius_km, "quadrature": name,
                        "latitude_degrees": float(np.rad2deg(latitude)),
                        "gradient_commutator": float(np.linalg.norm(center[3] - gradient)),
                        "divergence_commutator": float(abs(center[4] - divergence)),
                        "curl_commutator": float(abs(center[5] - curl)),
                    })
            print(f"Finished G radius {radius_km:g} km n{grid}", flush=True)
    with (out / "results.json").open("x") as stream:
        json.dump({"host": socket.gethostname(), "job_id": os.environ.get("SLURM_JOB_ID"),
                   "python": sys.executable, "numpy_version": np.__version__,
                   "field": "degree-one scalar, its gradient, and its ninety-degree rotation",
                   "caveats": "discrete lat-lon central differences; sampled non-polar origins; "
                              "commutator errors are absolute, on the unit sphere",
                   "results": results}, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
