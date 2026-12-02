"""Periodic horizontal Cartesian filters and equal-height velocity increments."""

import numpy as np


def mollifier_kernel(shape, spacing, support_radius):
    """Return a normalized, even compact mollifier on a periodic horizontal grid.

    The kernel is indexed by displacement, with zero displacement at (0, 0).
    ``spacing`` and ``support_radius`` must use the same length units. The
    support must fit inside half of each periodic domain.
    """
    if len(shape) != 2 or any(not isinstance(n, (int, np.integer)) or n < 3 for n in shape):
        raise ValueError("shape must contain two integer grid sizes of at least three")
    spacing = np.asarray(spacing, dtype=float)
    if spacing.shape != (2,) or not np.all(np.isfinite(spacing)) or np.any(spacing <= 0):
        raise ValueError("spacing must contain two positive finite values")
    if not np.isfinite(support_radius) or support_radius <= 0:
        raise ValueError("support_radius must be positive and finite")
    if support_radius >= min(np.asarray(shape) * spacing) / 2:
        raise ValueError("mollifier support must be smaller than half each domain length")
    x = np.fft.fftfreq(shape[0]) * shape[0] * spacing[0]
    y = np.fft.fftfreq(shape[1]) * shape[1] * spacing[1]
    radius_squared = (x[:, None] ** 2 + y[None, :] ** 2) / support_radius**2
    inside = radius_squared < 1
    kernel = np.zeros(shape)
    kernel[inside] = np.exp(-1 / (1 - radius_squared[inside]))
    return kernel / kernel.sum()


def _validated_kernel(kernel):
    kernel = np.asarray(kernel, dtype=float)
    if kernel.ndim != 2 or min(kernel.shape) < 3 or not np.all(np.isfinite(kernel)):
        raise ValueError("kernel must be a finite two-dimensional array")
    if not np.isclose(kernel.sum(), 1, rtol=0, atol=1e-12):
        raise ValueError("kernel must have unit discrete mass")
    return kernel


def matched_kernel(endpoint_kernel):
    """Return the exact discrete periodic convolution G = H * H."""
    kernel = _validated_kernel(endpoint_kernel)
    return np.fft.ifft2(np.fft.fft2(kernel) ** 2).real


def filter_horizontal(values, kernel):
    """Filter the first two axes of scalar, vector or tensor grid values.

    This computes sum_r kernel[r] * values[x+r]; trailing axes are untouched.
    """
    kernel = _validated_kernel(kernel)
    values = np.asarray(values, dtype=float)
    if values.ndim < 2 or values.shape[:2] != kernel.shape or not np.all(np.isfinite(values)):
        raise ValueError("values must be finite and have the kernel's horizontal shape")
    multiplier = np.conj(np.fft.fft2(kernel)).reshape(kernel.shape + (1,) * (values.ndim - 2))
    return np.fft.ifft2(np.fft.fft2(values, axes=(0, 1)) * multiplier, axes=(0, 1)).real


def velocity_increments(velocity, origin):
    """Return u(x+r)-u(x) for all periodic horizontal displacements."""
    velocity = np.asarray(velocity, dtype=float)
    if velocity.ndim != 3 or velocity.shape[-1] != 3 or not np.all(np.isfinite(velocity)):
        raise ValueError("velocity must be finite with shape (nx, ny, 3)")
    if (len(origin) != 2 or any(not isinstance(i, (int, np.integer)) for i in origin)
            or any(i < 0 or i >= n for i, n in zip(origin, velocity.shape[:2]))):
        raise ValueError("origin must contain two in-range integer indices")
    return np.roll(velocity, (-origin[0], -origin[1]), axis=(0, 1)) - velocity[origin]


def increment_moments(velocity, velocity_gradient, origin, kernel, *, density_log_gradient):
    r"""Compute equal-height increments and reference-mass separation transfer.

    ``velocity_gradient[..., i, j]`` is the target derivative of velocity i
    with respect to x, y or z (j). All three components and derivatives must
    be collocated at one height. The vertical contribution differentiates
    the target reference-density mass flux before taking equal heights.
    ``density_log_gradient`` is d(log(rho_0))/dz at that height.
    """
    kernel = _validated_kernel(kernel)
    velocity = np.asarray(velocity, dtype=float)
    delta = velocity_increments(velocity, origin)
    gradient = np.asarray(velocity_gradient, dtype=float)
    if velocity.shape[:2] != kernel.shape or gradient.shape != kernel.shape + (3, 3):
        raise ValueError("velocity and gradient must match the kernel grid")
    if not np.all(np.isfinite(gradient)) or not np.isfinite(density_log_gradient):
        raise ValueError("gradient and density_log_gradient must be finite")
    target_gradient = np.roll(gradient, (-origin[0], -origin[1]), axis=(0, 1))
    target_velocity = np.roll(velocity, (-origin[0], -origin[1]), axis=(0, 1))
    q = np.sum(delta * delta, axis=-1)
    derivative_q = 2 * np.einsum("...i,...ij->...j", delta, target_gradient)
    horizontal_divergence = target_gradient[..., 0, 0] + target_gradient[..., 1, 1]
    vertical_divergence = target_gradient[..., 2, 2] + density_log_gradient * target_velocity[..., 2]
    horizontal = -np.sum(kernel * (horizontal_divergence * q + np.sum(delta[..., :2] * derivative_q[..., :2], axis=-1))) / 4
    vertical = -np.sum(kernel * (vertical_divergence * q + delta[..., 2] * derivative_q[..., 2])) / 4
    return {
        "structure": np.sum(kernel * q),
        "vertical_flux": np.sum(kernel * delta[..., 2] * q),
        "mixed_moment": np.einsum("xy,xy,xyi->i", kernel, delta[..., 2], delta),
        "horizontal": horizontal,
        "vertical": vertical,
        "transfer": horizontal + vertical,
        "kernel_mass": kernel.sum(),
    }
