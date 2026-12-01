import numpy as np

from g_vector_tensor_support_scan import evaluate, evaluate_scalar, origin_step


def test_scalar_only_evaluation_matches_full_filter():
    x = np.array([0., 0., 1.])
    y = np.array([[0., 0., 1.], [0.2, 0., np.sqrt(0.96)], [0.8, 0., 0.6]])
    weights = np.array([0.1, 0.2, 0.3])
    splines = [lambda d: 1. - d, lambda d: 0.8 - d, lambda d: 0.7 - d]
    scalar, _, _, mass = evaluate(x, y, weights, splines, 0.5, 4)
    actual_scalar, actual_mass = evaluate_scalar(x, y, weights, splines[0], 0.5, 4)
    np.testing.assert_allclose([actual_scalar, actual_mass], [scalar, mass], rtol=0, atol=1e-14)


def test_origin_step_resolves_spacing_and_harmonic_scale():
    assert origin_step(2, 0.001) == 0.001 / 128
    assert origin_step(100, 1.) == 0.0002
