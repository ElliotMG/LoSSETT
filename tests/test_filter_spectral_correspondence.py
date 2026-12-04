"""Periodic manufactured-field checks of filtering spectra and spectral fluxes."""

import numpy as np

from lossett.calc.cartesian_filter import filter_horizontal, increment_moments, matched_kernel


def _field(n=24):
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


def _kernel(k_squared, kappa):
    return np.fft.ifft2(np.exp(-k_squared / (2 * kappa**2))).real


def _local_energies(u, kernel):
    filtered = filter_horizontal(u, kernel)
    filtered_square = filter_horizontal(np.sum(u*u, axis=-1), kernel)
    increment_square = filtered_square - 2*np.sum(u*filtered, axis=-1) + np.sum(u*u, axis=-1)
    return (np.sum(filtered**2, axis=-1)/2, increment_square,
            np.sum((filtered - u)**2, axis=-1)/2)


def test_local_filtering_spectra_and_their_global_weighted_sums():
    u, _, k_squared = _field()
    kappa, step = 1.7, 1e-5
    kernel = _kernel(k_squared, kappa)
    dm = np.exp(-k_squared / (2*kappa**2)) * k_squared / kappa**3
    derivative_kernel = np.fft.ifft2(dm).real
    filtered = filter_horizontal(u, kernel)
    derivative = np.fft.ifft2(
        np.fft.fft2(u, axes=(0, 1)) * dm[..., None], axes=(0, 1)
    ).real
    derivative_square = np.fft.ifft2(
        np.fft.fft2(np.sum(u*u, axis=-1)) * dm
    ).real
    analytic = (np.sum(filtered * derivative, axis=-1),
                derivative_square - 2*np.sum(u * derivative, axis=-1),
                np.sum((filtered - u) * derivative, axis=-1))
    plus = _local_energies(u, _kernel(k_squared, kappa + step))
    minus = _local_energies(u, _kernel(k_squared, kappa - step))
    for actual, p, m in zip(analytic, plus, minus):
        np.testing.assert_allclose(actual, (p - m) / (2*step), rtol=2e-6, atol=2e-9)

    for origin in ((0, 0), (3, 7), (15, 21)):
        delta = np.roll(u, (-origin[0], -origin[1]), axis=(0, 1)) - u[origin]
        direct = np.sum(derivative_kernel * np.sum(delta**2, axis=-1))
        np.testing.assert_allclose(analytic[1][origin], direct, atol=2e-14)

    uhat = np.fft.fft2(u, axes=(0, 1)) / np.prod(u.shape[:2])
    energy = np.sum(np.abs(uhat)**2, axis=-1) / 2
    multiplier = np.exp(-k_squared / (2*kappa**2))
    expected = (np.sum(energy * 2*multiplier*dm),
                -4*np.sum(energy * dm),
                -np.sum(energy * 2*(1 - multiplier)*dm))
    for local_derivative, spectral_sum in zip(analytic, expected):
        np.testing.assert_allclose(local_derivative.mean(), spectral_sum, atol=2e-14)
    assert np.ptp(analytic[0]) > 0.1
    assert np.ptp(analytic[1]) > 0.1
    assert np.ptp(analytic[2]) > 0.1


def test_increment_and_les_fluxes_match_spectral_transfer_and_sharp_flux_weights():
    u, gradient, k_squared = _field()
    np.testing.assert_allclose(gradient[..., 0, 0] + gradient[..., 1, 1], 0, atol=1e-13)
    nonlinear = np.einsum("...ij,...j->...i", gradient, u)
    norm = np.prod(u.shape[:2])
    uhat = np.fft.fft2(u, axes=(0, 1)) / norm
    nhat = np.fft.fft2(nonlinear, axes=(0, 1)) / norm
    transfer = -np.sum((uhat.conj() * nhat).real, axis=-1)
    np.testing.assert_allclose(transfer.sum(), 0, atol=1e-14)

    kappa = 1.7
    H = _kernel(k_squared, kappa)
    G = matched_kernel(H)
    multiplier = np.exp(-k_squared / (2*kappa**2))
    filtered = filter_horizontal(u, H)
    stress = filter_horizontal(u[..., :, None] * u[..., None, :], H)
    stress -= filtered[..., :, None] * filtered[..., None, :]
    pi = -np.einsum("...ij,...ij->...", stress, filter_horizontal(gradient, H))
    direct_increment = []
    for kernel in (H, G):
        direct_increment.append(np.mean([
            increment_moments(u, gradient, origin, kernel, density_log_gradient=0.)["transfer"]
            for origin in np.ndindex(u.shape[:2])
        ]))
    expected_increment = -np.sum(multiplier * transfer)
    expected_les = -np.sum(multiplier**2 * transfer)
    assert abs(expected_increment) > 1e-4
    assert abs(expected_les) > 1e-4
    np.testing.assert_allclose(direct_increment, [expected_increment, expected_les], atol=2e-14)
    np.testing.assert_allclose(pi.mean(), expected_les, atol=2e-14)

    shells = np.unique(k_squared)
    shell_transfer = np.array([transfer[k_squared == k2].sum() for k2 in shells])
    sharp_flux = -np.cumsum(shell_transfer)
    shell_multiplier = np.exp(-shells / (2*kappa**2))
    for power, expected in ((1, expected_increment), (2, expected_les)):
        response = shell_multiplier**power
        weights = response - np.r_[response[1:], 0.]
        np.testing.assert_allclose(weights @ sharp_flux, expected, atol=2e-14)


def test_les_spectral_work_retains_divergence_correction():
    u, gradient, k_squared = _field()
    x = 2*np.pi*np.arange(u.shape[0])/u.shape[0]
    u[..., 0] += 0.3*np.sin(x)[:, None]
    gradient[..., 0, 0] += 0.3*np.cos(x)[:, None]
    kernel = _kernel(k_squared, 1.7)
    filtered = filter_horizontal(u, kernel)
    stress = filter_horizontal(u[..., :, None]*u[..., None, :], kernel)
    stress -= filtered[..., :, None]*filtered[..., None, :]
    filtered_gradient = filter_horizontal(gradient, kernel)
    pi = -np.einsum("...ij,...ij->...", stress, filtered_gradient).mean()
    nonlinear = np.einsum("...ij,...j->...i", gradient, u)
    work = np.sum(filtered*filter_horizontal(nonlinear, kernel), axis=-1).mean()
    chi = np.trace(gradient, axis1=-2, axis2=-1)
    filtered_chi = np.trace(filtered_gradient, axis1=-2, axis2=-1)
    correction = (np.sum(filtered**2, axis=-1)*filtered_chi/2
                  - np.sum(filtered*filter_horizontal(u*chi[..., None], kernel), axis=-1)).mean()
    assert abs(correction) > 1e-4
    np.testing.assert_allclose(pi, work - correction, atol=2e-14)
