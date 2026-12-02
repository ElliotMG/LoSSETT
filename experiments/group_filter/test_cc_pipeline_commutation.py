import numpy as np

from cc_pipeline_commutation import field_grid, filter_at, local_derivatives, manufactured_fields
from lossett.calc.compute_group_increments import _solid_angles
from lossett.calc.group_filter import group_filter_shell
from lossett.filtering.group_kernels import heat_fiber_moments


def test_grid_derivatives_converge_for_degree_one_harmonic():
    r"""For \(f=A\cdot x\), check \(\nabla f=A-fx\) and
    \(\operatorname{div}\nabla f=\operatorname{curl}(x\times\nabla f)=-2f\)."""
    errors = []
    for grid in (16, 32, 64):
        data = field_grid(grid)
        row, col = 3 * grid // 4, grid // 4
        x = data["points"][row, col]
        scalar, gradient, _ = manufactured_fields(x)
        errors.append(np.array([
            np.linalg.norm(data["discrete_gradient"][row, col] - gradient),
            abs(data["divergence"][row, col] + 2 * scalar),
            abs(data["curl"][row, col] + 2 * scalar),
        ]))
    assert np.all(errors[2] < errors[1] / 3)
    assert np.all(errors[1] < errors[0] / 3)


def test_local_derivatives_use_spherical_vector_geometry():
    r"""Check the same degree-one identities using the origin derivative stencil."""
    latitude, longitude = 0.6, 0.4
    step = 1e-4
    gradient, divergence, curl = local_derivatives(latitude, longitude, step, step, manufactured_fields)
    x = np.array([np.cos(latitude) * np.cos(longitude),
                  np.cos(latitude) * np.sin(longitude), np.sin(latitude)])
    scalar, exact_gradient, _ = manufactured_fields(x)
    np.testing.assert_allclose(gradient, exact_gradient, rtol=0, atol=1e-8)
    np.testing.assert_allclose([divergence, curl], [-2 * scalar, -2 * scalar], rtol=0, atol=1e-8)


def test_tangent_vector_filter_matches_group_filter():
    r"""Check \(\mathcal F_1v(x)=\sum_y w_y h(x\cdot y)P_{y\to x}v(y)\) for tangent \(v\)."""
    data = field_grid(16)
    weights = _solid_angles(data["latitude"], data["longitude"])
    points = data["points"].reshape(-1, 3)
    x = data["points"][12, 4]
    velocity = data["gradient"].reshape(-1, 3)
    tensors = np.zeros((len(points), 3, 3))
    expected = group_filter_shell(x, points, velocity, tensors, weights.ravel(), heat_time=0.3)
    splines = [lambda d, channel=i: heat_fiber_moments(np.cos(d), 0.3)[channel]
               for i in range(3)]
    result = filter_at(x, data, weights, splines, np.pi + 1e-8)
    np.testing.assert_allclose(result[1], expected["vector"], rtol=0, atol=1e-12)


def test_filter_at_can_return_kernel_mass():
    r"""Check \(Z(x)=\sum_yw_y g(x\cdot y)\) is returned without changing filtered fields."""
    data = field_grid(16)
    weights = _solid_angles(data["latitude"], data["longitude"])
    points = data["points"].reshape(-1, 3)
    x = data["points"][12, 4]
    tensors = np.zeros((len(points), 3, 3))
    expected = group_filter_shell(x, points, data["gradient"].reshape(-1, 3), tensors,
                                  weights.ravel(), heat_time=0.3)
    splines = [lambda d, channel=i: heat_fiber_moments(np.cos(d), 0.3)[channel]
               for i in range(3)]
    raw = filter_at(x, data, weights, splines, np.pi + 1e-8)
    with_mass = filter_at(x, data, weights, splines, np.pi + 1e-8, return_mass=True)
    for actual, baseline in zip(with_mass[:6], raw):
        np.testing.assert_allclose(actual, baseline, atol=1e-14)
    np.testing.assert_allclose(with_mass[6], expected["kernel_mass"], atol=1e-14)


def test_discrete_filter_derivative_commutators_converge():
    r"""Check \(\mathcal F_1\nabla_hf-\nabla_h\mathcal F_0f\),
    \(\mathcal F_0\operatorname{div}_hv-\operatorname{div}_h\mathcal F_1v\), and
    \(\mathcal F_0\operatorname{curl}_hv-\operatorname{curl}_h\mathcal F_1v\) converge."""
    splines = [lambda d, channel=i: heat_fiber_moments(np.cos(d), 0.3)[channel]
               for i in range(3)]
    errors = []
    for grid in (16, 32):
        data = field_grid(grid)
        lat, lon = data["latitude"], data["longitude"]
        row = 3 * grid // 4
        x = data["points"][row, 0]
        weights = _solid_angles(lat, lon)
        evaluate = lambda origin: filter_at(origin, data, weights, splines, np.pi + 1e-8)
        center = evaluate(x)
        gradient, divergence, curl = local_derivatives(lat[row], lon[0], lat[1] - lat[0],
                                                        lon[1] - lon[0], evaluate)
        errors.append(np.array([np.linalg.norm(center[3] - gradient),
                                abs(center[4] - divergence), abs(center[5] - curl)]))
    assert np.all(errors[1] < errors[0] / 2)
