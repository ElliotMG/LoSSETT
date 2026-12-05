"""Experimental longitude-FFT LES filtering and pressure-level reconstruction."""

import numpy as np

from experiments.group_filter.disk_group_fft import PAIRS
from lossett.calc.group_filter import les_transfer_decomposition
from lossett.calc.group_increments import full_velocity_gradient, latlon_shell_fields


def prepare_les_fields(latitude, longitude, velocity, weights):
    nlon = len(longitude)
    c, s = np.cos(longitude), np.sin(longitude)
    rotation = np.zeros((nlon, 3, 3))
    rotation[:, 0, 0] = rotation[:, 1, 1] = c
    rotation[:, 1, 0] = s
    rotation[:, 0, 1] = -s
    rotation[:, 2, 2] = 1.
    u = np.einsum("lpi,ylp->yli", rotation, velocity)
    radial = np.stack((np.cos(latitude), np.zeros(len(latitude)), np.sin(latitude)), axis=1)
    w = np.sum(u * radial[:, None, :], axis=-1)
    v = u - w[..., None] * radial[:, None, :]
    values = {"one": np.ones_like(w), "w": w, "w2": w * w, "v_squared": np.sum(v * v, axis=-1)}
    for j in range(3):
        values[f"v{j}"] = v[..., j]
        values[f"wv{j}"] = w * v[..., j]
    for j, k in PAIRS:
        values[f"v{j}{k}"] = v[..., j] * v[..., k]
    spectra = {name: np.fft.rfft(weights * value, axis=1) for name, value in values.items()}
    return {"radial": radial, "rotation": rotation, "spectra": spectra, "nlon": nlon}


def evaluate_les_row(fields, row, target_rows, kernels):
    spectra, nlon = fields["spectra"], fields["nlon"]

    def correlate(kernel, field):
        return np.fft.irfft(np.sum(np.conj(kernel) * spectra[field][target_rows], axis=0), n=nlon)

    g, k = kernels[:2]
    x = fields["radial"][row]
    mass, w, w2 = correlate(g, "one"), correlate(g, "w"), correlate(g, "w2")
    d = np.zeros((nlon, 3))
    dw = np.zeros_like(d)
    index = 2
    for a in range(3):
        for b in range(3):
            hk = kernels[index]
            index += 1
            d[:, a] += correlate(hk, f"v{b}")
            dw[:, a] += correlate(hk, f"wv{b}")
    quadratic = np.zeros((nlon, 3, 3))
    for a, aa in PAIRS:
        for b, bb in PAIRS:
            quadratic[:, a, aa] += correlate(kernels[index], f"v{b}{bb}")
            index += 1
        if a != aa:
            quadratic[:, aa, a] = quadratic[:, a, aa]
    projection = np.eye(3) - np.outer(x, x)
    isotropic = (correlate(g, "v_squared") - correlate(k, "v_squared")) / 2
    vector_local = d + w[:, None] * x
    tensor_local = (quadratic + isotropic[:, None, None] * projection
                    + dw[:, :, None] * x + x[:, None] * dw[:, None, :]
                    + w2[:, None, None] * np.outer(x, x))
    rotation = fields["rotation"]
    vector = np.einsum("lij,lj->li", rotation, vector_local)
    tensor = np.einsum("lia,lab,ljb->lij", rotation, tensor_local, rotation)
    return vector, tensor, mass


def reconstruct_les(latitude, longitude, radii, pressure, density, gravity, vectors, tensors, *,
                    shell_fields=latlon_shell_fields):
    """Reconstruct total and four LES parts using the pressure-level stencil."""
    latitude, longitude = np.asarray(latitude), np.asarray(longitude)
    radii, pressure, density = np.asarray(radii), np.asarray(pressure), np.asarray(density)
    vectors, tensors = np.asarray(vectors), np.asarray(tensors)
    shape = (len(latitude), len(longitude))
    if (radii.shape != (3,) or pressure.shape != (3,) or density.shape != (3,)
            or vectors.shape != (3, *shape, 3) or tensors.shape != (*shape, 3, 3)
            or not all(np.isfinite(a).all() for a in (radii, pressure, density, vectors, tensors))
            or np.any(radii <= 0) or np.any(density <= 0) or not np.isfinite(gravity) or gravity <= 0
            or not (np.all(np.diff(pressure) > 0) or np.all(np.diff(pressure) < 0))):
        raise ValueError("invalid three-level LES fields or pressure reference")
    lat, lon = np.meshgrid(latitude, longitude, indexing="ij")
    east = np.stack((-np.sin(lon), np.cos(lon), np.zeros_like(lon)), axis=-1)
    north = np.stack((-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)), axis=-1)
    normal = np.stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)), axis=-1)
    middle = vectors[1]
    u = np.sum(middle * east, axis=-1)
    v = np.sum(middle * north, axis=-1)
    w = np.sum(middle * normal, axis=-1)
    normal, middle, horizontal, gradw = shell_fields(latitude, longitude, u, v, w, radius=radii[1])
    radial = np.gradient(vectors, pressure, axis=0, edge_order=2)[1] * (-density[1] * gravity)
    gradient = full_velocity_gradient(normal, middle, horizontal, gradw, radial, radii[1])
    stress = (tensors + np.swapaxes(tensors, -1, -2)) / 2 - middle[..., :, None] * middle[..., None, :]
    total = -np.sum(stress * gradient, axis=(-2, -1))
    parts = les_transfer_decomposition(stress, gradient, normal)
    return np.stack((total, parts["horizontal_isotropic"], parts["horizontal_deviatoric"],
                     parts["vertical_normal"], parts["mixed"]), axis=-1)
