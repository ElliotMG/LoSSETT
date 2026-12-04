"""Magnitude and orientation factors for the LES stress-strain transfer."""

import numpy as np


def les_transfer_orientation(stress, velocity_gradient, radial_direction):
    r"""Factor the horizontal deviatoric and mixed LES contractions.

    All tensors and unit radial directions must be expressed in one Cartesian
    frame. The gradient is the full three-dimensional covariant gradient.
    Tensor magnitudes are the positive eigenvalues of the horizontal trace-free
    parts. ``cos_principal_angle`` uses the acute angle between unoriented axes;
    their contraction depends on ``cos_twice_principal_angle``. Undefined
    normalized anisotropies and cosines are returned as NaN. No near-zero
    magnitude cutoff is imposed, so angles at tiny magnitudes can be ill-conditioned.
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

    def ratio(numerator, denominator):
        result = np.full(np.shape(numerator), np.nan)
        np.divide(numerator, denominator, out=result, where=denominator != 0)
        return result

    projection = np.eye(3) - normal[..., :, None] * normal[..., None, :]
    strain = (gradient + np.swapaxes(gradient, -1, -2)) / 2
    stress_h = projection @ stress @ projection
    strain_h = projection @ strain @ projection
    kh = np.trace(stress_h, axis1=-2, axis2=-1) / 2
    theta = np.trace(strain_h, axis1=-2, axis2=-1)
    stress_dev = stress_h - kh[..., None, None] * projection
    strain_dev = strain_h - theta[..., None, None] * projection / 2
    lambda_stress = np.sqrt(np.einsum("...ij,...ij->...", stress_dev, stress_dev) / 2)
    lambda_strain = np.sqrt(np.einsum("...ij,...ij->...", strain_dev, strain_dev) / 2)
    contraction = np.einsum("...ij,...ij->...", stress_dev, strain_dev)
    cos_twice = np.clip(ratio(contraction, 2 * lambda_stress * lambda_strain), -1, 1)

    stress_mixed = np.einsum("...ij,...jk,...k->...i", projection, stress, normal)
    strain_mixed = np.einsum("...ij,...jk,...k->...i", projection, strain, normal)
    stress_magnitude = np.linalg.norm(stress_mixed, axis=-1)
    strain_magnitude = np.linalg.norm(strain_mixed, axis=-1)
    mixed_dot = np.sum(stress_mixed * strain_mixed, axis=-1)
    cos_mixed = np.clip(ratio(mixed_dot, stress_magnitude * strain_magnitude), -1, 1)
    return {
        "horizontal_energy": kh,
        "horizontal_anisotropy": ratio(lambda_stress, kh),
        "deviatoric_stress_magnitude": lambda_stress,
        "deviatoric_strain_magnitude": lambda_strain,
        "cos_twice_principal_angle": cos_twice,
        "cos_principal_angle": np.sqrt((1 + cos_twice) / 2),
        "mixed_stress_magnitude": stress_magnitude,
        "mixed_strain_magnitude": strain_magnitude,
        "cos_mixed_angle": cos_mixed,
    }
