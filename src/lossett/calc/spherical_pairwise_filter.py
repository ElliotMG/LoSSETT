"""Compact-support pairwise spherical transfer with bounded row caches."""

from collections import OrderedDict

import numpy as np

from lossett.calc._group_numba import (
    accumulate_fused, accumulate_group_pairs, filter_velocity_only, filter_velocity_tensor,
)
from lossett.calc.compute_group_increments import _solid_angles
from lossett.calc.group_filter import les_transfer_decomposition
from lossett.calc.group_increments import (
    _validate_group_targets, full_velocity_gradient, latlon_shell_fields,
    reconstruct_group_vertical, reconstruct_group_vertical_decomposition,
)
from lossett.calc.spherical_vertical_reference import validate_vertical_reference
from lossett.filtering.group_kernels import spherical_spatial_fiber_kernel


class PairwiseMap:
    """Evaluate the fused pairwise workflow on a three-level global grid.

    Gaussian and heat kernels require either ``full_support=True`` or a
    ``cutoff_multiplier`` of H's effective radius.
    """

    def __init__(self, latitude, longitude, radii, coordinate, density, gravity,
                 eastward, northward, radial, scale, *, coordinate_type, fluid,
                 atmosphere, shallow_radius=None, quadrature_tolerance=0.01,
                 kernel_relationship="matched", kernel="mollifier",
                 cutoff_multiplier=None, full_support=False):
        self.latitude, self.longitude = np.asarray(latitude, dtype=float), np.asarray(longitude, dtype=float)
        if (self.latitude.ndim != 1 or self.longitude.ndim != 1
                or not np.allclose(self.latitude, np.linspace(-np.pi / 2, np.pi / 2, len(self.latitude)),
                                   rtol=0, atol=1e-10)):
            raise ValueError("pairwise backend requires an ascending pole-to-pole latitude grid")
        self.coordinate, self.density, self.metric_radii, self.derivative_factor = validate_vertical_reference(
            radii, coordinate, density, gravity, coordinate_type=coordinate_type,
            fluid=fluid, atmosphere=atmosphere, shallow_radius=shallow_radius,
        )
        self.radii = np.asarray(radii, dtype=float)
        self.gravity, self.coordinate_type, self.fluid, self.atmosphere = gravity, coordinate_type, fluid, atmosphere
        if kernel_relationship not in ("matched", "same"):
            raise ValueError("kernel_relationship must be 'matched' or 'same'")
        self.kernel_relationship = kernel_relationship
        support_factor = 4 if kernel_relationship == "matched" else 2
        if kernel == "mollifier" and (not np.isfinite(scale) or not 0 < support_factor * scale < np.pi):
            raise ValueError("pairwise kernel support angle must be between zero and pi")
        if not np.isfinite(quadrature_tolerance) or quadrature_tolerance <= 0:
            raise ValueError("quadrature tolerance must be positive and finite")
        self.scale, self.quadrature_tolerance = scale, quadrature_tolerance
        self.kernel, self.cutoff_multiplier, self.full_support = kernel, cutoff_multiplier, full_support
        self.moment_kernels = {
            "H": spherical_spatial_fiber_kernel(
                scale, kernel=kernel, filter_kind="les",
                cutoff_multiplier=cutoff_multiplier, full_support=full_support,
            ),
        }
        self.weights = _solid_angles(self.latitude, self.longitude).ravel()
        arrays = [np.asarray(value, dtype=float) for value in (eastward, northward, radial)]
        shape = (3, len(self.latitude), len(self.longitude))
        if any(value.shape != shape or not np.isfinite(value).all() for value in arrays):
            raise ValueError("velocity fields must contain three finite latitude-longitude levels")
        shells = [latlon_shell_fields(self.latitude, self.longitude, *(value[level] for value in arrays),
                                      radius=self.metric_radii[level]) for level in range(3)]
        self.points = shells[0][0]
        self.directions = self.points.reshape(-1, 3)
        self.velocities = [shell[1].reshape(-1, 3) for shell in shells]
        self.gradients = [shell[2].reshape(-1, 3, 3) for shell in shells]
        self.gradw = [shell[3].reshape(-1, 3) for shell in shells]
        for velocity, gradient, gradw in zip(self.velocities, self.gradients, self.gradw):
            _validate_group_targets(self.directions, velocity, gradient, gradw, self.weights)
        self.nlon = len(self.longitude)
        self.rings = OrderedDict()
        self.filtered_rows = OrderedDict()

    def ring(self, row, kind):
        if kind not in ("G", "H") or not 0 <= row < len(self.latitude):
            raise ValueError("invalid pairwise ring")
        key = row, kind
        if key not in self.rings:
            mu = np.clip(self.directions @ self.points[row, 0], -1, 1)
            matched_g = kind == "G" and self.kernel_relationship == "matched"
            moment_kind = "G" if matched_g else "H"
            if moment_kind not in self.moment_kernels:
                self.moment_kernels[moment_kind] = spherical_spatial_fiber_kernel(
                    self.scale, kernel=self.kernel, filter_kind="increment",
                    cutoff_multiplier=self.cutoff_multiplier, full_support=self.full_support,
                )
            support, generator = self.moment_kernels[moment_kind]
            indices = np.flatnonzero(mu >= np.cos(support) - 64 * np.finfo(float).eps)
            unique, inverse = np.unique(mu[indices], return_inverse=True)
            moments = tuple(value[inverse] for value in generator(unique))
            mass = self.weights[indices] @ moments[0]
            if not np.isfinite(mass) or abs(mass - 1) > self.quadrature_tolerance:
                raise ValueError(f"{kind} kernel mass at latitude row {row} is {mass}")
            self.rings[key] = indices, moments
        self.rings.move_to_end(key)
        if len(self.rings) > 6:
            self.rings.popitem(last=False)
        return self.rings[key]

    def shifted_ring(self, row, col, kind):
        indices, moments = self.ring(row, kind)
        return (indices // self.nlon) * self.nlon + (indices % self.nlon + col) % self.nlon, moments

    def filter_at(self, level, row, col):
        if level == 1:
            if row not in self.filtered_rows:
                if len(self.filtered_rows) == 3:
                    self.filtered_rows.popitem(last=False)
                self.filtered_rows[row] = {}
            self.filtered_rows.move_to_end(row)
            if col in self.filtered_rows[row]:
                return self.filtered_rows[row][col]
        indices, (g, h, k) = self.shifted_ring(row, col, "H")
        args = (self.points[row, col], self.directions, self.velocities[level], self.weights, g, h)
        if level == 1:
            result = filter_velocity_tensor(*args, k, indices)
            self.filtered_rows[row][col] = result
            return result
        vector, mass = filter_velocity_only(*args, indices)
        return vector, None, mass

    def increment_at(self, row, col, *, decomposition):
        origin = self.points[row, col]
        index = row * self.nlon + col
        indices, moments = self.shifted_ring(row, col, "G")
        accumulator = accumulate_fused if decomposition else accumulate_group_pairs
        raw = np.asarray([
            accumulator(origin, self.velocities[level][index], self.directions, self.velocities[level],
                        self.gradients[level], self.gradw[level], self.weights, *moments,
                        1 / self.metric_radii[level] if self.atmosphere == "deep" else 0., indices)
            for level in range(3)
        ])
        velocities = np.stack([velocity[index] for velocity in self.velocities])
        options = dict(coordinate_type=self.coordinate_type, fluid=self.fluid, atmosphere=self.atmosphere,
                       reference_density=self.density, gravity=self.gravity)
        vertical = reconstruct_group_vertical(
            self.coordinate, self.radii, origin, velocities, raw[:, 1], raw[:, 2], raw[:, 3:6], **options,
        )
        total = raw[1, 0] + vertical[1]
        if not decomposition:
            return np.array([total]), raw[1, 6]
        vertical_split = reconstruct_group_vertical_decomposition(
            self.coordinate, self.radii, origin, velocities, raw[:, 9], raw[:, 10], raw[:, 11],
            raw[:, 12], raw[:, 3:6], **options,
        )
        return np.array([total, raw[1, 7], raw[1, 7], vertical_split["vertical_normal"][1],
                         raw[1, 8] + vertical_split["vertical_mixed"][1]]), raw[1, 6]

    def les_at(self, row, col, *, decomposition):
        origin = self.points[row, col]
        centers = [self.filter_at(level, row, col) for level in range(3)]
        filtered = np.stack([center[0] for center in centers])
        radius = self.metric_radii[1]
        pole = row in (0, len(self.latitude) - 1)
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
            def components(vector, i, j):
                lat, lon = self.latitude[i], self.longitude[j]
                east = np.array([-np.sin(lon), np.cos(lon), 0.])
                north = np.array([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)])
                return np.array([vector @ east, vector @ north, vector @ self.points[i, j]])

            neighbours = [self.filter_at(1, row, (col - 1) % self.nlon)[0],
                          self.filter_at(1, row, (col + 1) % self.nlon)[0],
                          self.filter_at(1, row - 1, col)[0], self.filter_at(1, row + 1, col)[0]]
            u, v, _ = components(filtered[1], row, col)
            west = components(neighbours[0], row, (col - 1) % self.nlon)
            east_values = components(neighbours[1], row, (col + 1) % self.nlon)
            south = components(neighbours[2], row - 1, col)
            north_values = components(neighbours[3], row + 1, col)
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
        radial = np.gradient(filtered, self.coordinate, axis=0, edge_order=2)[1] * self.derivative_factor
        gradient = full_velocity_gradient(origin, filtered[1], horizontal, gradw, radial, radius,
                                          atmosphere=self.atmosphere)
        stress = (centers[1][1] + centers[1][1].T) / 2 - np.outer(filtered[1], filtered[1])
        total = -np.sum(stress * gradient)
        if not decomposition:
            return np.array([total]), centers[1][2]
        parts = les_transfer_decomposition(stress, gradient, origin)
        return np.array([total, parts["horizontal_isotropic"], parts["horizontal_deviatoric"],
                         parts["vertical_normal"], parts["mixed"]]), centers[1][2]

    def calculate(self, formulations, *, decomposition):
        if not formulations or any(name not in ("increment", "les") for name in formulations):
            raise ValueError("formulations must contain increment and/or les")
        count = 5 if decomposition else 1
        values = np.empty((len(formulations), len(self.latitude), self.nlon, count))
        masses = np.empty((len(formulations), len(self.latitude), self.nlon))
        for row in range(len(self.latitude)):
            pole = row in (0, len(self.latitude) - 1)
            for col in range(1 if pole else self.nlon):
                for fi, formulation in enumerate(formulations):
                    method = self.increment_at if formulation == "increment" else self.les_at
                    result, mass = method(row, col, decomposition=decomposition)
                    if not np.isfinite(result).all() or not np.isfinite(mass):
                        raise ArithmeticError(f"nonfinite {formulation} result at row {row}, column {col}")
                    if decomposition and not np.isclose(result[0], result[1:].sum(), rtol=1e-10, atol=1e-14):
                        raise ArithmeticError(f"{formulation} decomposition does not close at row {row}, column {col}")
                    values[fi, row, col], masses[fi, row, col] = result, mass
            if pole:
                values[:, row, 1:] = values[:, row, :1]
                masses[:, row, 1:] = masses[:, row, :1]
        return values, masses
