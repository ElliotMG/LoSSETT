"""Compact-support, cached-ring 200 hPa increment and LES map calculations."""

import argparse
from pathlib import Path
import time

import numpy as np
import xarray as xr
from numba import njit

from lossett.calc._group_numba import _transport, accumulate_group_pairs
from lossett.calc.compute_group_increments import _solid_angles
from lossett.calc.group_filter import les_transfer_decomposition
from lossett.calc.group_increments import (
    _validate_group_targets, full_velocity_gradient, hydrostatic_radius,
    latlon_shell_fields, reconstruct_group_vertical,
    reconstruct_group_vertical_decomposition,
)
from lossett.filtering.group_kernels import mollifier_fiber_moments, mollifier_les_fiber_moments
from tools.benchmark_real_fields import standard_atmosphere


@njit(cache=True)
def increment_split(x, u, directions, velocity, grad, gradw, weights, g, h, k, curvature, indices):
    wx = np.dot(x, u)
    vx = u - wx * x
    pp = np.dot(vx, vx)
    iso = mixed = sh = sv = fn = fm = 0.
    for j in range(len(indices)):
        target = indices[j]
        y = directions[target]
        uy = velocity[target]
        wy = np.dot(y, uy)
        vy = uy - wy * y
        p = np.array(_transport(vx[0], vx[1], vx[2], x[0], x[1], x[2], y[0], y[1], y[2]))
        dw = wy - wx
        vv, vp = np.dot(vy, vy), np.dot(vy, p)
        gj, hj, kj = g[j], h[j], k[j]
        qh = gj * (vv + pp) - 2 * hj * vp
        qv = gj * dw * dw
        divergence = grad[target, 0, 0] + grad[target, 1, 1] + grad[target, 2, 2]
        hd = divergence + 2 * curvature * wx
        iv = hd * qh / 2
        mv = hd * qv - 2 * curvature * dw * (hj * vp - gj * pp)
        for a in range(3):
            mv += 2 * dw * (gj * vy[a] - hj * p[a]) * gradw[target, a]
            for b in range(3):
                projection = (1. if a == b else 0.) - y[a] * y[b]
                strain = (grad[target, a, b] + grad[target, b, a]) / 2 + curvature * wx * projection
                tensor = (gj * vy[a] * vy[b] - hj * (vy[a] * p[b] + p[a] * vy[b])
                          + kj * p[a] * p[b] + (gj - kj) * pp * projection / 2)
                iv += tensor * strain
        weight = weights[target]
        iso += weight * iv
        mixed += weight * mv
        sh += weight * qh
        sv += weight * qv
        fn += weight * dw * qv
        fm += weight * dw * qh
    return -0.25 * iso, -0.25 * mixed, sh, sv, fn, fm


@njit(cache=True)
def filter_velocity_tensor(x, directions, velocity, weights, g, h, k, indices):
    vector = np.zeros(3)
    tensor = np.zeros((3, 3))
    mass = 0.
    for j in range(len(indices)):
        target = indices[j]
        y, v = directions[target], velocity[target]
        transported = np.array(_transport(v[0], v[1], v[2], y[0], y[1], y[2], x[0], x[1], x[2]))
        vr = np.dot(transported, x)
        vh = transported - vr * x
        hh = np.dot(vh, vh)
        gj, hj, kj = g[j], h[j], k[j]
        weight = weights[target]
        mass += weight * gj
        for a in range(3):
            vector[a] += weight * (hj * vh[a] + gj * vr * x[a])
            for b in range(3):
                projection = (1. if a == b else 0.) - x[a] * x[b]
                tensor[a, b] += weight * (
                    kj * vh[a] * vh[b] + (gj - kj) * hh * projection / 2
                    + hj * vr * (vh[a] * x[b] + x[a] * vh[b])
                    + gj * vr * vr * x[a] * x[b]
                )
    return vector, tensor, mass


class MapCalculator:
    def __init__(self, path, support_km, *, pressure_levels_hpa=(150., 200., 250.), initial_radius=None):
        if not np.isfinite(support_km) or support_km <= 0:
            raise ValueError("support must be positive and finite")
        levels = np.asarray(pressure_levels_hpa, dtype=float)
        if levels.shape != (3,) or not np.isfinite(levels).all() or not np.all(np.diff(levels) > 0):
            raise ValueError("three strictly increasing finite pressure levels are required")
        with xr.open_dataset(path, decode_timedelta=False) as ds:
            self.field = ds.sel(pressure=levels).isel(time=0).load()
        self.pressure = np.asarray(self.field.pressure.values, dtype=float) * 100
        self.density, height, self.gravity = standard_atmosphere(self.pressure)
        first_radius = 6371000. + height[0] if initial_radius is None else initial_radius
        self.radii = hydrostatic_radius(self.pressure, self.density, self.gravity, first_radius)
        self.latitude = np.deg2rad(self.field.latitude.values)
        self.longitude = np.deg2rad(self.field.longitude.values)
        self.weights = _solid_angles(self.latitude, self.longitude).ravel()
        arrays = [np.asarray(self.field[n].transpose("pressure", "latitude", "longitude"), dtype=float)
                  for n in ("u", "v", "w")]
        shells = [latlon_shell_fields(self.latitude, self.longitude, *(a[i] for a in arrays),
                                      radius=self.radii[i]) for i in range(3)]
        self.points = shells[0][0]
        self.directions = self.points.reshape(-1, 3)
        self.velocities = [s[1].reshape(-1, 3) for s in shells]
        self.gradients = [s[2].reshape(-1, 3, 3) for s in shells]
        self.gradw = [s[3].reshape(-1, 3) for s in shells]
        for v, grad, gradw in zip(self.velocities, self.gradients, self.gradw):
            _validate_group_targets(self.directions, v, grad, gradw, self.weights)
        self.nlon = len(self.longitude)
        self.scale = support_km * 1000 / (4 * self.radii[1])
        self.rings = {}
        self.pole_results = {}
        self.quadrature_tolerance = 0.01

    def ring(self, row, kind):
        key = row, kind
        if key not in self.rings:
            mu = np.clip(self.directions @ self.points[row, 0], -1, 1)
            radius = 4 if kind == "G" else 2
            indices = np.flatnonzero(mu >= np.cos(radius * self.scale) - 64 * np.finfo(float).eps)
            moments = (mollifier_fiber_moments if kind == "G" else mollifier_les_fiber_moments)(
                mu[indices], self.scale
            )
            mass = self.weights[indices] @ moments[0]
            if abs(mass - 1) > self.quadrature_tolerance:
                raise ValueError(f"{kind} kernel mass at latitude row {row} is {mass}")
            self.rings[key] = indices, moments
        return self.rings[key]

    def shifted_ring(self, row, col, kind):
        indices, moments = self.ring(row, kind)
        return (indices // self.nlon) * self.nlon + (indices % self.nlon + col) % self.nlon, moments

    def filter_at(self, level, row, col):
        indices, (g, h, k) = self.shifted_ring(row, col, "H")
        return filter_velocity_tensor(self.points[row, col], self.directions, self.velocities[level],
                                      self.weights, g, h, k, indices)

    def _origin_is_pole(self, row, col):
        if not 0 <= row < len(self.latitude) or not 0 <= col < self.nlon:
            raise ValueError("origin must have a valid latitude and longitude")
        pole = np.isclose(abs(self.latitude[row]), np.pi / 2, atol=1e-14, rtol=0)
        if pole and row not in (0, len(self.latitude) - 1):
            raise ValueError("a pole must be a latitude endpoint")
        return pole

    def vertical_coordinate_and_options(self):
        return self.pressure, dict(coordinate_type="pressure", fluid="anelastic",
                                   reference_density=self.density, gravity=self.gravity)

    def radial_derivative(self, filtered):
        return np.gradient(filtered, self.pressure, axis=0, edge_order=2)[1] * (-self.density[1] * self.gravity)

    def increment_at(self, row, col, *, decomposition=True):
        self._origin_is_pole(row, col)
        origin = self.points[row, col]
        index = row * self.nlon + col
        indices, (g, h, k) = self.shifted_ring(row, col, "G")
        raw = []
        split = []
        for level in range(3):
            args = (origin, self.velocities[level][index], self.directions, self.velocities[level],
                    self.gradients[level], self.gradw[level], self.weights, g, h, k,
                    1 / self.radii[level], indices)
            raw.append(accumulate_group_pairs(*args))
            if decomposition:
                split.append(increment_split(*args))
        raw, split = np.asarray(raw), np.asarray(split)
        velocities = np.stack([v[index] for v in self.velocities])
        coordinate, options = self.vertical_coordinate_and_options()
        vertical = reconstruct_group_vertical(coordinate, self.radii, origin, velocities,
                                               raw[:, 1], raw[:, 2], raw[:, 3:6], **options)
        total = raw[1, 0] + vertical[1]
        if not decomposition:
            return np.array([total]), raw[1, 6]
        vertical_split = reconstruct_group_vertical_decomposition(
            coordinate, self.radii, origin, velocities, split[:, 2], split[:, 3],
            split[:, 4], split[:, 5], raw[:, 3:6], **options)
        increment = np.array([total, split[1, 0], split[1, 0],
                              vertical_split["vertical_normal"][1],
                              split[1, 1] + vertical_split["vertical_mixed"][1]])
        return increment, raw[1, 6]

    def les_at(self, row, col, *, decomposition=True):
        pole = self._origin_is_pole(row, col)
        origin = self.points[row, col]
        centers = [self.filter_at(level, row, col) for level in range(3)]
        def components(vector, i, j):
            lat, lon = self.latitude[i], self.longitude[j]
            east = np.array([-np.sin(lon), np.cos(lon), 0.])
            north = np.array([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)])
            return np.array([vector @ east, vector @ north, vector @ self.points[i, j]])

        filtered = np.stack([c[0] for c in centers])
        radius = self.radii[1]
        if pole:
            near = 1 if row == 0 else row - 1
            near_filtered = np.stack([self.filter_at(1, near, j)[0] for j in range(self.nlon)])
            near_w = np.sum(near_filtered * self.points[near], axis=1)
            distance = radius * np.sin(abs(self.latitude[near] - self.latitude[row]))
            harmonics = np.stack((np.cos(self.longitude), np.sin(self.longitude)), axis=0)
            dvelocity = 2 * harmonics @ near_filtered / (self.nlon * distance)
            dw = 2 * harmonics @ near_w / (self.nlon * distance)
            projector = np.diag([1., 1., 0.])
            derivative = np.zeros((3, 3))
            derivative[:, :2] = dvelocity.T
            horizontal = projector @ derivative @ projector - np.dot(filtered[1], origin) * projector / radius
            gradw = np.array([dw[0], dw[1], 0.])
        else:
            middle = [self.filter_at(1, row, (col - 1) % self.nlon),
                      self.filter_at(1, row, (col + 1) % self.nlon),
                      self.filter_at(1, row - 1, col), self.filter_at(1, row + 1, col)]
            u, v, _ = components(filtered[1], row, col)
            west = components(middle[0][0], row, (col - 1) % self.nlon)
            east_values = components(middle[1][0], row, (col + 1) % self.nlon)
            south = components(middle[2][0], row - 1, col)
            north_values = components(middle[3][0], row + 1, col)
            lat, lon = self.latitude[row], self.longitude[col]
            east = np.array([-np.sin(lon), np.cos(lon), 0.])
            north = np.array([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)])
            ed = (east_values - west) / (2 * (self.longitude[1] - self.longitude[0]))
            nd = (north_values - south) / (self.latitude[row + 1] - self.latitude[row - 1])
            ue = (ed[0] - v * np.sin(lat)) / (radius * np.cos(lat))
            ve = (ed[1] + u * np.sin(lat)) / (radius * np.cos(lat))
            un, vn = nd[:2] / radius
            horizontal = np.outer(ue * east + ve * north, east) + np.outer(un * east + vn * north, north)
            gradw = ed[2] * east / (radius * np.cos(lat)) + nd[2] * north / radius
        radial = self.radial_derivative(filtered)
        gradient = full_velocity_gradient(origin, filtered[1], horizontal, gradw, radial, radius)
        stress = (centers[1][1] + centers[1][1].T) / 2 - np.outer(filtered[1], filtered[1])
        total = -np.sum(stress * gradient)
        if not decomposition:
            return np.array([total]), centers[1][2]
        parts = les_transfer_decomposition(stress, gradient, origin)
        les = np.array([total, parts["horizontal_isotropic"],
                        parts["horizontal_deviatoric"], parts["vertical_normal"], parts["mixed"]])
        return les, centers[1][2]

    def sample(self, row, col):
        pole = self._origin_is_pole(row, col)
        if pole and row in self.pole_results:
            return self.pole_results[row]
        increment, gmass = self.increment_at(row, col)
        les, hmass = self.les_at(row, col)
        for name, result in (("increment", increment), ("LES", les)):
            if not np.isfinite(result).all() or not np.isclose(result[0], result[1:].sum(), atol=1e-14, rtol=1e-10):
                raise ArithmeticError(f"{name} decomposition does not close at {row}, {col}")
        result = increment, les, gmass, hmass
        if pole:
            self.pole_results[row] = result
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--support-km", type=float, required=True)
    parser.add_argument("--row-start", type=int, required=True)
    parser.add_argument("--row-stop", type=int, required=True)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--domain", choices=("regional", "global"), default="regional")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    calc = MapCalculator(args.source, args.support_km)
    lat = np.asarray(calc.field.latitude.values)
    lon = np.asarray(calc.field.longitude.values)
    if args.stride <= 0 or args.row_start < 0 or args.row_stop <= args.row_start:
        raise ValueError("invalid row bounds or stride")
    selected_rows = np.arange(len(lat)) if args.domain == "global" else np.flatnonzero((lat >= 30) & (lat <= 70))
    selected_cols = np.arange(len(lon)) if args.domain == "global" else np.flatnonzero((lon >= -130) & (lon <= 30))
    rows = selected_rows[args.row_start:args.row_stop:args.stride]
    cols = selected_cols[::args.stride]
    if not len(rows) or not len(cols):
        raise ValueError("empty map selection")
    values = np.empty((2, len(rows), len(cols), 5))
    mass = np.empty((2, len(rows), len(cols)))
    start = time.perf_counter()
    for i, row in enumerate(rows):
        for j, col in enumerate(cols):
            inc, les, gmass, hmass = calc.sample(row, col)
            values[:, i, j] = inc, les
            mass[:, i, j] = gmass, hmass
        print(f"row {row}: {i + 1}/{len(rows)}, {time.perf_counter() - start:.1f}s", flush=True)
    np.savez_compressed(args.output, values=values, mass=mass, latitude=lat[rows], longitude=lon[cols],
                        time=str(calc.field.time.values), pressure_hpa=200., support_km=args.support_km,
                        source=str(args.source), scale=calc.scale, domain=args.domain)


if __name__ == "__main__":
    main()
