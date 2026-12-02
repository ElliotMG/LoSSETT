import numpy as np

from cc_pipeline_commutation import direction, field_grid, local_derivatives, manufactured_fields
from lossett.calc.compute_group_increments import _solid_angles
from lossett.calc.group_filter import group_filter_shell
from lossett.filtering.group_kernels import heat_fiber_moments
from real_field_commutation import compare_at, prepare_field


def test_real_field_preparation_matches_manufactured_derivatives():
    r"""For \(f=A\cdot x\) and \(v=x\times\nabla f\), check
    \(\nabla f=A-fx\), \(\operatorname{div}v=0\), and \(\operatorname{curl}v=-2f\)."""
    reference = field_grid(16)
    lat, lon, points = reference["latitude"], reference["longitude"], reference["points"]
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    east = np.stack((-np.sin(lo), np.cos(lo), np.zeros_like(lo)), axis=-1)
    north = np.cross(points, east)
    scalar, _, vector = manufactured_fields(points)
    u = np.sum(vector * east, axis=-1)
    v = np.sum(vector * north, axis=-1)
    actual = prepare_field(lat, lon, u, v, scalar)
    np.testing.assert_allclose(actual["discrete_gradient"], reference["discrete_gradient"], atol=1e-14)
    np.testing.assert_allclose(actual["curl"], reference["curl"], atol=1e-14)
    np.testing.assert_allclose(actual["gradient"], vector, atol=1e-14)
    assert np.max(np.abs(actual["divergence"][np.abs(lat) < np.deg2rad(75)])) < 0.015


def test_row_commutators_match_independent_group_filters():
    r"""Check \(\mathcal F_{\rm row}\nabla f-\nabla\mathcal F_{\rm row}f\),
    \(\mathcal F_{\rm row}\operatorname{div}v-\operatorname{div}\mathcal F_{\rm row}v\),
    and the analogous curl identity using independent group filters."""
    data = field_grid(12)
    lat, lon, points = data["latitude"], data["longitude"], data["points"]
    weights = _solid_angles(lat, lon)
    xpoints = points.reshape(-1, 3)
    zeros = np.zeros((len(xpoints), 3, 3))
    splines = [lambda d, channel=i: heat_fiber_moments(np.cos(d), 0.3)[channel]
               for i in range(3)]
    row, col = 11, 3

    def filter_vector(origin, vectors):
        return group_filter_shell(
            origin, xpoints, vectors.reshape(-1, 3), zeros, weights.ravel(),
            heat_time=0.3, quadrature_tolerance=1., normalization="row",
        )["vector"]

    def evaluate(origin):
        scalar = lambda name: filter_vector(origin, data[name][..., None] * points) @ origin
        return (scalar("scalar"), filter_vector(origin, data["gradient"]),
                filter_vector(origin, data["rotation"]), filter_vector(origin, data["discrete_gradient"]),
                scalar("divergence"), scalar("curl"))

    center = evaluate(direction(lat[row], lon[col]))
    grad, div, curl = local_derivatives(lat[row], lon[col], lat[1] - lat[0], lon[1] - lon[0], evaluate)
    expected = [np.linalg.norm(center[3] - grad), abs(center[4] - div), abs(center[5] - curl)]
    actual, _ = compare_at(data, weights, splines, np.pi + 1e-8, row, col)
    np.testing.assert_allclose(actual["row"], expected, rtol=0, atol=1e-12)
