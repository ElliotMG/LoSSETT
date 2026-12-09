"""Periodic manufactured field shared by spectral and symbolic checks."""

import numpy as np


def periodic_spectral_field(n=24):
    x, y = np.meshgrid(2 * np.pi * np.arange(n) / n, 2 * np.pi * np.arange(n) / n, indexing="ij")
    psi_modes = ((1., 1, 0, 0.), (0.7, 0, 2, 0.3), (0.8, 1, 1, 0.2), (0.6, 2, 1, 0.9),
                 (0.5, 2, -1, 0.3), (0.4, 3, 2, 0.7))
    u = np.zeros((n, n, 3))
    for amplitude, kx, ky, phase in psi_modes:
        derivative = amplitude * np.cos(kx*x + ky*y + phase)
        u[..., 0] += ky * derivative
        u[..., 1] -= kx * derivative
    u[..., 2] = 0.6*np.sin(x - y + 0.4) + 0.4*np.cos(2*x + y) + 0.3
    u[..., 0] += 0.2
    wave = np.fft.fftfreq(n, d=1 / n)
    kx, ky = np.meshgrid(wave, wave, indexing="ij")
    uhat = np.fft.fft2(u, axes=(0, 1))
    gradient = np.zeros((n, n, 3, 3))
    gradient[..., 0] = np.fft.ifft2(1j * kx[..., None] * uhat, axes=(0, 1)).real
    gradient[..., 1] = np.fft.ifft2(1j * ky[..., None] * uhat, axes=(0, 1)).real
    return u, gradient, kx**2 + ky**2
