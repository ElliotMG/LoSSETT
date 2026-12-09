"""Longitude-FFT LES filtering and three-level reconstruction."""

import numpy as np

from lossett.calc.spherical_fft_kernels import PAIRS, build_kernels
from lossett.calc.spherical_les_reconstruction import reconstruct_les
from lossett.filtering.group_kernels import spherical_spatial_fiber_kernel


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


def calculate_les(latitude, longitude, radii, coordinate, density, gravity,
                  eastward, northward, radial, scale, *, coordinate_type, fluid,
                  atmosphere, shallow_radius=None, quadrature_tolerance=0.01,
                  kernel="mollifier", cutoff_multiplier=None, full_support=False):
    """Calculate spherical LES transfer and unnormalized H-kernel mass.

    Gaussian and heat kernels require either ``full_support=True`` or a
    ``cutoff_multiplier`` of H's effective radius.
    """
    from lossett.calc.compute_group_increments import _solid_angles
    from lossett.calc.group_increments import latlon_shell_fields
    from lossett.calc.spherical_vertical_reference import validate_vertical_reference

    lat, lon = np.asarray(latitude, dtype=float), np.asarray(longitude, dtype=float)
    if kernel == "mollifier" and (not np.isfinite(scale) or not 0 < 2 * scale < np.pi):
        raise ValueError("mollifier H support angle must be between zero and pi")
    spherical_spatial_fiber_kernel(scale, kernel=kernel, filter_kind="les",
                                   cutoff_multiplier=cutoff_multiplier, full_support=full_support)
    if not np.isfinite(quadrature_tolerance) or quadrature_tolerance <= 0:
        raise ValueError("quadrature tolerance must be positive and finite")
    _, _, metric_radii, _ = validate_vertical_reference(
        radii, coordinate, density, gravity, coordinate_type=coordinate_type,
        fluid=fluid, atmosphere=atmosphere, shallow_radius=shallow_radius,
    )
    weights = _solid_angles(lat, lon)
    arrays = [np.asarray(value, dtype=float) for value in (eastward, northward, radial)]
    if any(a.shape != (3, len(lat), len(lon)) or not np.isfinite(a).all() for a in arrays):
        raise ValueError("velocity fields must contain three finite latitude-longitude levels")
    velocities = [
        latlon_shell_fields(lat, lon, *(a[level] for a in arrays), radius=metric_radii[level])[1]
        for level in range(3)
    ]
    fields = [prepare_les_fields(lat, lon, velocity, weights) for velocity in velocities]
    vectors = np.empty((3, len(lat), len(lon), 3))
    tensors = np.empty((len(lat), len(lon), 3, 3))
    masses = np.empty((len(lat), len(lon)))
    for row in range(len(lat)):
        targets, kernels = build_kernels(lat, len(lon), row, scale, filter_kind="les",
                                         kernel=kernel, cutoff_multiplier=cutoff_multiplier,
                                         full_support=full_support)
        for level, field in enumerate(fields):
            vector, tensor, mass = evaluate_les_row(field, row, targets, kernels)
            vectors[level, row] = vector
            if level == 1:
                tensors[row], masses[row] = tensor, mass
    if not np.isfinite(masses).all() or np.max(np.abs(masses - 1)) > quadrature_tolerance:
        raise ArithmeticError(
            "H kernel mass differs from unity by more than the quadrature tolerance; "
            "refine the grid or increase the support"
        )
    result = reconstruct_les(
        lat, lon, radii, coordinate, density, gravity, vectors, tensors,
        coordinate_type=coordinate_type, fluid=fluid, atmosphere=atmosphere,
        shallow_radius=shallow_radius,
    )
    for row in (0, len(lat) - 1):
        if np.isclose(abs(lat[row]), np.pi / 2, rtol=0, atol=1e-14):
            result[row, 1:] = result[row, :1]
            masses[row, 1:] = masses[row, :1]
    if not np.isfinite(result).all():
        raise ArithmeticError("nonfinite spherical FFT LES transfer")
    return result, masses
