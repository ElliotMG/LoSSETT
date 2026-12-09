"""Periodic horizontal Cartesian filters and equal-height velocity increments."""

import numpy as np


def _validate_periodic_grid(shape, spacing):
    if len(shape) != 2 or any(not isinstance(n, (int, np.integer)) or n < 3 for n in shape):
        raise ValueError("shape must contain two integer grid sizes of at least three")
    spacing = np.asarray(spacing, dtype=float)
    if spacing.shape != (2,) or not np.all(np.isfinite(spacing)) or np.any(spacing <= 0):
        raise ValueError("spacing must contain two positive finite values")
    return spacing


def mollifier_kernel(shape, spacing, support_radius):
    """Return a normalized, even compact mollifier on a periodic horizontal grid.

    The kernel is indexed by displacement, with zero displacement at (0, 0).
    ``spacing`` and ``support_radius`` must use the same length units. The
    support must fit inside half of each periodic domain.
    """
    spacing = _validate_periodic_grid(shape, spacing)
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


def _periodic_gaussian_axis(size, spacing, radius):
    length = size * spacing
    ratio = radius / length
    if ratio >= 9:
        return np.ones(size)
    positions = np.fft.fftfreq(size) * size * spacing
    if ratio <= 0.5:
        images = int(np.ceil(28 * ratio + 0.5))
        return sum(np.exp(-((positions + image * length) / radius)**2)
                   for image in range(-images, images + 1))
    modes = int(np.ceil(28 / (np.pi * ratio)))
    phase = 2 * np.pi * np.arange(size) / size
    result = np.ones(size)
    for mode in range(1, modes + 1):
        result += 2 * np.exp(-(np.pi * ratio * mode)**2) * np.cos(mode * phase)
    return result


def noncompact_kernel(shape, spacing, effective_radius, *, kernel, cutoff_multiplier=None):
    """Sample a periodized Gaussian or heat kernel with unit discrete mass.

    The Gaussian 1/e radius and the heat diffusion length both equal
    ``effective_radius``. On a Cartesian plane their profiles are identical.
    A cutoff clips the original-plane profile before periodic image summation.
    """
    spacing = _validate_periodic_grid(shape, spacing)
    if kernel not in ("gaussian", "heat"):
        raise ValueError("kernel must be 'gaussian' or 'heat'")
    if not np.isfinite(effective_radius) or effective_radius <= 0:
        raise ValueError("effective_radius must be positive and finite")
    if cutoff_multiplier is not None and (
        not np.isfinite(cutoff_multiplier) or cutoff_multiplier <= 0
    ):
        raise ValueError("cutoff multiplier must be positive and finite")
    lengths = np.asarray(shape, dtype=float) * spacing
    if not np.isfinite(lengths).all():
        raise ValueError("periodic domain lengths must be finite")
    if cutoff_multiplier is None:
        axes = [_periodic_gaussian_axis(n, step, effective_radius) for n, step in zip(shape, spacing)]
        weights = axes[0][:, None] * axes[1][None, :]
    else:
        # Beyond 28 effective radii, exp(-r**2) underflows in float64.
        extent = min(cutoff_multiplier, 28.) * effective_radius
        if not np.isfinite(extent):
            raise ValueError("cutoff radius must be finite")
        offsets = [np.fft.fftfreq(n) * n * step for n, step in zip(shape, spacing)]
        images = [int(np.ceil(extent / length + 0.5)) for length in lengths]
        weights = np.zeros(shape)
        for i in range(-images[0], images[0] + 1):
            for j in range(-images[1], images[1] + 1):
                distance = np.hypot((offsets[0][:, None] + i * lengths[0]) / effective_radius,
                                    (offsets[1][None, :] + j * lengths[1]) / effective_radius)
                inside = distance <= cutoff_multiplier
                weights[inside] += np.exp(-distance[inside]**2)
    mass = weights.sum()
    if not np.isfinite(mass) or mass <= 0:
        raise ArithmeticError("periodic kernel normalization could not be resolved")
    return weights / mass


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


def increment_moments(velocity, velocity_gradient, origin, kernel, *, density_log_gradient,
                      decomposition=False):
    r"""Compute equal-height increments and reference-mass separation transfer.

    ``velocity_gradient[..., i, j]`` is the target derivative of velocity i
    with respect to x, y or z (j). All three components and derivatives must
    be collocated at one height. The vertical contribution differentiates
    the target reference-density mass flux before taking equal heights.
    ``density_log_gradient`` is d(log(rho_0))/dz at that height.
    With ``decomposition=True``, return the four increment-tensor contributions
    in addition to the existing totals, including the vertical and density terms.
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
    result = {
        "structure": np.sum(kernel * q),
        "vertical_flux": np.sum(kernel * delta[..., 2] * q),
        "mixed_moment": np.einsum("xy,xy,xyi->i", kernel, delta[..., 2], delta),
        "horizontal": horizontal,
        "vertical": vertical,
        "transfer": horizontal + vertical,
        "kernel_mass": kernel.sum(),
    }
    if decomposition:
        delta_h = delta[..., :2]
        q_h = np.sum(delta_h**2, axis=-1)
        dw = delta[..., 2]
        horizontal_iso = (
            q_h * horizontal_divergence / 2
            + np.einsum("...i,...j,...ij->...", delta_h, delta_h, target_gradient[..., :2, :2])
        )
        vertical_normal = 3 * dw**2 * target_gradient[..., 2, 2]
        vertical_normal += density_log_gradient * target_velocity[..., 2] * dw**2
        mixed = (dw**2 * horizontal_divergence
                 + 2 * dw * np.sum(delta_h * target_gradient[..., 2, :2], axis=-1)
                 + q_h * target_gradient[..., 2, 2]
                 + 2 * dw * np.sum(delta_h * target_gradient[..., :2, 2], axis=-1)
                 + density_log_gradient * target_velocity[..., 2] * q_h)
        result["decomposition"] = {
            "horizontal_isotropic": -np.sum(kernel * horizontal_iso) / 4,
            "vertical_normal": -np.sum(kernel * vertical_normal) / 4,
            "horizontal_deviatoric": -np.sum(kernel * horizontal_iso) / 4,
            "mixed": -np.sum(kernel * mixed) / 4,
        }
    return result


def increment_transfer_decomposition(velocity, velocity_gradient, kernel, *, density_log_gradient):
    """Compute the four increment-tensor contributions at all horizontal origins."""
    kernel = _validated_kernel(kernel)
    u = np.asarray(velocity, dtype=float)
    grad = np.asarray(velocity_gradient, dtype=float)
    if (u.shape != kernel.shape + (3,) or grad.shape != kernel.shape + (3, 3)
            or not np.all(np.isfinite(u)) or not np.all(np.isfinite(grad))
            or not np.isfinite(density_log_gradient)):
        raise ValueError("finite velocity and gradient matching the kernel and density gradient are required")

    def moment(i, j, factor):
        return (filter_horizontal(u[..., i] * u[..., j] * factor, kernel)
                - u[..., i] * filter_horizontal(u[..., j] * factor, kernel)
                - u[..., j] * filter_horizontal(u[..., i] * factor, kernel)
                + u[..., i] * u[..., j] * filter_horizontal(factor, kernel))

    div_h = grad[..., 0, 0] + grad[..., 1, 1]
    iso = sum(moment(i, i, div_h) for i in range(2)) / 2
    iso += sum(moment(i, j, grad[..., i, j]) for i in range(2) for j in range(2))
    vertical_factor = grad[..., 2, 2] + density_log_gradient * u[..., 2]
    normal = 3 * moment(2, 2, grad[..., 2, 2])
    normal += density_log_gradient * moment(2, 2, u[..., 2])
    mixed = moment(2, 2, div_h)
    mixed += 2 * sum(moment(2, j, grad[..., 2, j]) for j in range(2))
    mixed += sum(moment(i, i, vertical_factor) for i in range(2))
    mixed += 2 * sum(moment(2, i, grad[..., i, 2]) for i in range(2))
    return {
        "horizontal_isotropic": -iso / 4,
        "vertical_normal": -normal / 4,
        "horizontal_deviatoric": -iso / 4,
        "mixed": -mixed / 4,
    }


def les_transfer_decomposition(stress, velocity_gradient):
    """Split -stress:gradient into horizontal isotropic, vertical, deviatoric and mixed parts."""
    stress = np.asarray(stress, dtype=float)
    gradient = np.asarray(velocity_gradient, dtype=float)
    if (stress.ndim < 2 or stress.shape[-2:] != (3, 3) or stress.shape != gradient.shape
            or not np.all(np.isfinite(stress)) or not np.all(np.isfinite(gradient))):
        raise ValueError("stress and gradient must be finite arrays of matching (..., 3, 3) shape")
    if not np.allclose(stress, np.swapaxes(stress, -1, -2), rtol=1e-12, atol=1e-12):
        raise ValueError("stress must be symmetric")
    strain = (gradient + np.swapaxes(gradient, -1, -2)) / 2
    kh = (stress[..., 0, 0] + stress[..., 1, 1]) / 2
    theta = strain[..., 0, 0] + strain[..., 1, 1]
    stress_dev = stress[..., :2, :2] - kh[..., None, None] * np.eye(2)
    strain_dev = strain[..., :2, :2] - theta[..., None, None] * np.eye(2) / 2
    return {
        "horizontal_isotropic": -kh * theta,
        "vertical_normal": -stress[..., 2, 2] * strain[..., 2, 2],
        "horizontal_deviatoric": -np.einsum("...ij,...ij->...", stress_dev, strain_dev),
        "mixed": -2 * np.sum(stress[..., :2, 2] * strain[..., :2, 2], axis=-1),
    }
