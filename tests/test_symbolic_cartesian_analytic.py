"""Symbolic checks for the affine Cartesian manufactured increment fields."""

import sympy as sp


def test_affine_strain_rotation_and_divergence_increment_transfers():
    variance = sp.symbols("variance", positive=True)
    matrices = {
        "strain": sp.diag(1, -1),
        "rotation": sp.Matrix([[0, -1], [1, 0]]),
        "divergence": sp.eye(2),
    }

    def isotropic_average(matrix):
        covariance = variance * matrix * matrix.T
        return -(sp.trace(matrix) * sp.trace(covariance) + 2 * sp.trace(matrix * covariance)) / 4

    assert isotropic_average(matrices["strain"]) == 0
    assert isotropic_average(matrices["rotation"]) == 0
    assert isotropic_average(matrices["divergence"]) == -2 * variance
