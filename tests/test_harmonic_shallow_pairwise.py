import numpy as np

from experiments.group_filter.fft_increment_split import reconstruct_increment
from lossett.calc.group_increments import group_increment_shell
from lossett.calc.harmonic_derivatives import spectral_shell_fields
from lossett.calc.harmonic_increment_filter import calculate_increment
from tests.test_harmonic_vector_filter import cc_weights, grid


def test_shallow_increment_matches_pairwise_reconstruction():
    lat, lon, normal, east, north = grid(49, 96)
    potential = normal[..., 0] * normal[..., 2]
    tangent = np.stack((normal[..., 2], np.zeros_like(potential), normal[..., 0]), axis=-1)
    tangent -= 2 * potential[..., None] * normal
    velocity = (np.cross(np.array([0.2, 0.1, -0.3]), normal)
                + (1.2 + 0.25 * potential)[..., None] * normal + 0.2 * tangent)
    u, v, w = (np.sum(velocity * basis, axis=-1) for basis in (east, north, normal))
    fields = [np.array([0.8, 1., 1.2])[:, None, None] * value for value in (u, v, w)]
    heights = np.array([-1., 0., 1.])
    radii = 10. + heights
    scale, lmax, row, col = 0.7, 8, 24, 50
    actual = calculate_increment(
        lat, lon, radii, heights, None, None, *fields, scale, lmax=lmax,
        coordinate_type="height", fluid="boussinesq", atmosphere="shallow", shallow_radius=10.,
    )
    shells = [spectral_shell_fields(lat, lon, *(value[i] for value in fields), radius=10., lmax=lmax)
              for i in range(3)]
    references = []
    for direction, vector, grad, gradw in shells:
        references.append(group_increment_shell(
            direction[row, col], vector[row, col], direction.reshape(-1, 3), vector.reshape(-1, 3),
            grad.reshape(-1, 3, 3), gradw.reshape(-1, 3), cc_weights(len(lat), len(lon)).ravel(),
            radius=10., mollifier_scale=scale, atmosphere="shallow", decomposition=True,
        ))
    raw = np.array([[r["horizontal"], r["structure"], r["vertical_flux"], *r["mixed_moment"],
                     r["kernel_mass"]] for r in references])
    split = np.array([[r["horizontal_isotropic"], r["horizontal_mixed"], r["structure_horizontal"],
                       r["structure_vertical"], r["vertical_flux_normal"], r["vertical_flux_mixed"]]
                      for r in references])
    expected = reconstruct_increment(
        normal[row, col], np.stack([shell[1][row, col] for shell in shells]),
        heights, radii, raw, split, coordinate_type="height",
        fluid="boussinesq", atmosphere="shallow",
    )
    np.testing.assert_allclose(actual[row, col], expected, rtol=0, atol=8e-5)
