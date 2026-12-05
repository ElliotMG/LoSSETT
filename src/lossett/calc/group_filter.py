"""Coherent vector and rank-two filtering with a central SO(3) weight."""

import numpy as np

from lossett.calc.group_increments import _normalize_group_result, _transport
from lossett.filtering.group_kernels import heat_fiber_moments, mollifier_les_fiber_moments


def les_transfer_decomposition(stress, velocity_gradient, radial_direction):
    """Split the spherical stress-strain contraction using the local radial direction.

    The gradient must be the full three-dimensional covariant velocity gradient,
    including radial and curvature terms, expressed in the same Cartesian frame
    as the stress and radial direction.
    """
    stress = np.asarray(stress, dtype=float)
    gradient = np.asarray(velocity_gradient, dtype=float)
    normal = np.asarray(radial_direction, dtype=float)
    if (stress.ndim < 2 or stress.shape[-2:] != (3, 3) or stress.shape != gradient.shape
            or normal.shape != stress.shape[:-2] + (3,)
            or not all(np.all(np.isfinite(a)) for a in (stress, gradient, normal))):
        raise ValueError("stress, gradient and radial direction must be finite and have matching shapes")
    if not np.allclose(stress, np.swapaxes(stress, -1, -2), rtol=1e-12, atol=1e-12):
        raise ValueError("stress must be symmetric")
    if not np.allclose(np.linalg.norm(normal, axis=-1), 1, rtol=0, atol=1e-10):
        raise ValueError("radial directions must be unit vectors")
    projection = np.eye(3) - normal[..., :, None] * normal[..., None, :]
    strain = (gradient + np.swapaxes(gradient, -1, -2)) / 2
    stress_h = projection @ stress @ projection
    strain_h = projection @ strain @ projection
    kh = np.trace(stress_h, axis1=-2, axis2=-1) / 2
    theta = np.trace(strain_h, axis1=-2, axis2=-1)
    stress_dev = stress_h - kh[..., None, None] * projection
    strain_dev = strain_h - theta[..., None, None] * projection / 2
    stress_n = np.einsum("...ij,...j->...i", stress, normal)
    strain_n = np.einsum("...ij,...j->...i", strain, normal)
    tau_rr = np.sum(normal * stress_n, axis=-1)
    strain_rr = np.sum(normal * strain_n, axis=-1)
    stress_mixed = np.einsum("...ij,...j->...i", projection, stress_n)
    strain_mixed = np.einsum("...ij,...j->...i", projection, strain_n)
    return {
        "horizontal_isotropic": -kh * theta,
        "vertical_normal": -tau_rr * strain_rr,
        "horizontal_deviatoric": -np.einsum("...ij,...ij->...", stress_dev, strain_dev),
        "mixed": -2 * np.sum(stress_mixed * strain_mixed, axis=-1),
    }


def group_filter_shell(
    origin_direction, target_directions, vectors, tensors, solid_angle_weights,
    *, heat_time=None, mollifier_scale=None, fiber_tolerance=1e-9,
    quadrature_tolerance=1e-2, normalization="none",
):
    """Filter Cartesian vectors and rank-two tensors at one shell origin.

    All target tensor indices are pulled back by the same rotation. The
    result uses the LES filter H: choose its heat time or scalar mollifier
    angular scale, matching the corresponding group_increment_shell option.
    Weights integrate solid angle over the full sphere, without renormalizing
    individual samples or the paired kernels by default. With
    ``normalization="row"``, divide both filtered fields by the discrete kernel
    mass, which is returned unmodified and still checked against the tolerance.
    """
    x = np.asarray(origin_direction, dtype=float)
    y = np.asarray(target_directions, dtype=float)
    v = np.asarray(vectors, dtype=float)
    tensor = np.asarray(tensors, dtype=float)
    weights = np.asarray(solid_angle_weights, dtype=float)
    if x.shape != (3,) or y.ndim != 2 or y.shape[1] != 3:
        raise ValueError("origin direction must have shape (3,) and targets (N, 3)")
    n = len(y)
    if v.shape != (n, 3) or tensor.shape != (n, 3, 3) or weights.shape != (n,):
        raise ValueError("vector, tensor and weight shapes must match target directions")
    if not all(np.all(np.isfinite(a)) for a in (x, y, v, tensor, weights)):
        raise ValueError("inputs must be finite")
    if not np.isclose(np.linalg.norm(x), 1, rtol=0, atol=1e-10) or not np.allclose(
        np.linalg.norm(y, axis=1), 1, rtol=0, atol=1e-10
    ):
        raise ValueError("directions must be unit vectors")
    if np.any(weights < 0) or not np.isclose(weights.sum(), 4 * np.pi, rtol=1e-6):
        raise ValueError("solid angle weights must be nonnegative and sum to 4*pi")
    if not np.isfinite(quadrature_tolerance) or quadrature_tolerance <= 0:
        raise ValueError("quadrature_tolerance must be positive and finite")
    if normalization not in ("none", "row"):
        raise ValueError("normalization must be 'none' or 'row'")
    if (heat_time is None) == (mollifier_scale is None):
        raise ValueError("specify exactly one of heat_time and mollifier_scale")
    mu = np.clip(y @ x, -1, 1)
    if heat_time is not None:
        g, h, k = heat_fiber_moments(mu, heat_time, tolerance=fiber_tolerance)
    else:
        g, h, k = mollifier_les_fiber_moments(mu, mollifier_scale, tolerance=fiber_tolerance)
    mass = weights @ g
    if abs(mass - 1) > quadrature_tolerance:
        raise ValueError(f"endpoint quadrature under-resolves the kernel: kernel mass is {mass:.8g}")

    result = _group_filter_samples(x, y, v, tensor, weights, g, h, k)
    return _normalize_group_result(result, normalization)


def _group_filter_samples(x, y, v, tensor, weights, g, h, k):
    """Accumulate group-filter moments over validated samples."""
    target_x = np.broadcast_to(x, y.shape)
    rotation = np.stack([
        _transport(np.broadcast_to(axis, y.shape), y, target_x) for axis in np.eye(3)
    ], axis=-1)
    transported_v = np.einsum("nij,nj->ni", rotation, v)
    radial_v = transported_v @ x
    horizontal_v = transported_v - radial_v[:, None] * x
    vector_samples = h[:, None] * horizontal_v + (g * radial_v)[:, None] * x

    transported_t = np.einsum("nik,nkl,njl->nij", rotation, tensor, rotation)
    projection = np.eye(3) - np.outer(x, x)
    horizontal = np.einsum("ij,njk,kl->nil", projection, transported_t, projection)
    radial = np.einsum("i,nij,j->n", x, transported_t, x)[:, None, None] * np.outer(x, x)
    mixed = transported_t - horizontal - radial
    trace = np.trace(horizontal, axis1=1, axis2=2)
    isotropic = trace[:, None, None] * projection / 2
    antisymmetric = (horizontal - np.swapaxes(horizontal, 1, 2)) / 2
    traceless = (horizontal + np.swapaxes(horizontal, 1, 2)) / 2 - isotropic
    tensor_samples = (
        g[:, None, None] * (isotropic + antisymmetric + radial)
        + h[:, None, None] * mixed + k[:, None, None] * traceless
    )
    result = {
        "vector": np.einsum("n,ni->i", weights, vector_samples),
        "tensor": np.einsum("n,nij->ij", weights, tensor_samples),
        "kernel_mass": np.dot(weights, g),
    }
    return result
