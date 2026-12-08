"""Continuum transfer references for an anelastic poloidal/radial flow."""

import numpy as np
import pytest

from lossett.calc.harmonic_increment_filter import calculate_increment
from lossett.calc.harmonic_les_filter import calculate_les
from lossett.calc.spherical_fft_increment_filter import calculate_increment as fft_increment
from lossett.calc.spherical_fft_les_filter import calculate_les as fft_les
from lossett.calc.spherical_pairwise_filter import PairwiseMap
from tests.spherical_anelastic_reference import continuum_reference, velocity_case


@pytest.mark.parametrize("profile", ["constant", "linear", "exponential"])
@pytest.mark.parametrize("degree", [8, 12, 16])
def test_anelastic_poloidal_radial_transfer_and_vertical_refinement(profile, degree):
    _, mu = velocity_case(profile, 25, 0.04)
    expected = continuum_reference(profile, mu)
    assert all(np.all(np.max(np.abs(reference), axis=(1, 2)) > 1e-6) for reference in expected)
    errors = []
    for step in (0.04, 0.02):
        args, _ = velocity_case(profile, 25, step)
        options = dict(lmax=degree, coordinate_type="height", fluid="anelastic", atmosphere="deep")
        increment = calculate_increment(*args, **options)[..., [0, 3, 4]]
        les = calculate_les(*args, **options)[0][..., [0, 3, 4]]
        errors.append(np.array([
            np.max(np.abs(actual - np.moveaxis(reference, 0, -1)), axis=(0, 1))
            for actual, reference in zip((increment, les), expected)
        ]))
    assert np.all(errors[1] < 0.26 * errors[0])
    assert np.max(errors[1][0]) < 3e-7
    assert np.max(errors[1][1]) < 1e-8


@pytest.mark.parametrize("profile", ["constant", "linear", "exponential"])
def test_anelastic_fft_and_pairwise_converge_to_analytic_components(profile):
    options = dict(coordinate_type="height", fluid="anelastic", atmosphere="deep",
                   quadrature_tolerance=0.1)
    errors = []
    for nlat in (17, 65):
        args, mu = velocity_case(profile, nlat, 0.02)
        row, col = 3 * (nlat - 1) // 4, 0
        increment, les = (reference[:, row, col] for reference in continuum_reference(profile, mu))
        pairwise = PairwiseMap(*args, **options)
        values = (
            (fft_increment(*args, **options)[0][row, col, [0, 3, 4]], increment),
            (pairwise.increment_at(row, col, decomposition=True)[0][[0, 3, 4]], increment),
            (fft_les(*args, **options)[0][row, col, [0, 3, 4]], les),
            (pairwise.les_at(row, col, decomposition=True)[0][[0, 3, 4]], les),
        )
        errors.append(np.stack([np.abs(actual - reference) for actual, reference in values]))
    assert np.all(errors[1] < 0.5 * errors[0])
    assert np.max(errors[1]) < 1e-6
