"""Global combined-flow convergence against independent SO(3) cubature."""

import numpy as np
import pytest
import sympy as sp

from lossett.calc.harmonic_increment_filter import calculate_increment
from lossett.calc.harmonic_les_filter import calculate_les
from lossett.calc.spherical_fft_increment_filter import calculate_increment as fft_increment
from lossett.calc.spherical_fft_les_filter import calculate_les as fft_les
from tests.spherical_combined_group_quadrature import combined_group_reference
from tests.spherical_combined_reference import (
    combined_velocity_case, reference_les_components, reference_values, symbolic_combined_transfers,
)
from tests.spherical_anelastic_reference import continuum_reference, velocity_case


@pytest.mark.parametrize("profile", ["constant", "linear", "exponential"])
def test_group_increment_components_recover_poloidal_closed_reference(profile):
    args, mu = velocity_case(profile, 25, 0.01)
    increment, _ = combined_group_reference(profile, args[0], args[1], toroidal=False)
    expected, _ = continuum_reference(profile, mu)
    np.testing.assert_allclose(np.moveaxis(increment[..., [0, 3, 4]], -1, 0), expected, atol=1e-11, rtol=0)
    np.testing.assert_allclose(increment[..., 0], np.sum(increment[..., 1:], axis=-1), atol=1e-11, rtol=0)


@pytest.mark.parametrize("profile", ["constant", "linear", "exponential"])
def test_combined_harmonic_global_transfers_converge_to_group_reference(profile):
    args, _, _ = combined_velocity_case(profile, 25, 0.04)
    expected_increment, expected_les = combined_group_reference(profile, args[0], args[1])
    assert np.all(np.max(np.abs(expected_increment), axis=(0, 1)) > 1e-5)
    assert np.all(np.max(np.abs(expected_les), axis=(0, 1)) > 1e-5)
    axis, other = (sp.sqrt(3)/2, 0, sp.Rational(1, 2)), (0, 1, 0)
    symbolic = symbolic_combined_transfers(axis, other)
    point_transfers, _ = reference_values(profile, symbolic)
    point_components, _ = reference_les_components(profile, symbolic, axis, other)
    np.testing.assert_allclose([expected_increment[16, 12, 0], expected_les[16, 12, 0]],
                               point_transfers, rtol=0, atol=1e-11)
    np.testing.assert_allclose(expected_les[16, 12, 1:], point_components, rtol=0, atol=1e-11)
    if profile == "exponential":
        other = (-sp.sqrt(2)/4, sp.sqrt(2)/2, sp.sqrt(6)/4)
        symbolic = symbolic_combined_transfers(axis, other)
        point_transfers, _ = reference_values(profile, symbolic)
        point_components, _ = reference_les_components(profile, symbolic, axis, other)
        np.testing.assert_allclose([expected_increment[16, 6, 0], expected_les[16, 6, 0]],
                                   point_transfers, rtol=0, atol=1e-11)
        np.testing.assert_allclose(expected_les[16, 6, 1:], point_components, rtol=0, atol=1e-11)
    errors = []
    for step in (0.04, 0.02, 0.01):
        args, _, _ = combined_velocity_case(profile, 25, step)
        options = dict(lmax=12, coordinate_type="height", fluid="anelastic", atmosphere="deep")
        increment = calculate_increment(*args, **options)
        les = calculate_les(*args, **options)[0]
        errors.append(np.concatenate((np.max(np.abs(increment - expected_increment), axis=(0, 1)),
                                      np.max(np.abs(les - expected_les), axis=(0, 1)))))
    for coarse, fine in zip(errors, errors[1:]):
        assert np.all((fine < 0.27 * coarse) | (fine < 1e-10))
    assert np.max(errors[-1]) < 1.5e-7


@pytest.mark.parametrize("profile", ["constant", "linear", "exponential"])
def test_combined_fft_full_map_refines_toward_group_reference(profile):
    args, _, _ = combined_velocity_case(profile, 25, 0.01)
    expected_increment, expected_les = combined_group_reference(profile, args[0], args[1])
    errors = []
    for nlat in (25, 49):
        args, _, _ = combined_velocity_case(profile, nlat, 0.01)
        stride = (nlat - 1) // 24
        options = dict(coordinate_type="height", fluid="anelastic", atmosphere="deep",
                       quadrature_tolerance=0.1)
        increment = fft_increment(*args, **options)[0][::stride, ::stride]
        les = fft_les(*args, **options)[0][::stride, ::stride]
        errors.append(np.concatenate((np.max(np.abs(increment - expected_increment), axis=(0, 1)),
                                      np.max(np.abs(les - expected_les), axis=(0, 1)))))
    assert np.all(errors[1] < 0.3 * errors[0])
    assert np.max(errors[1]) < 1.3e-5
