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


def test_affine_shell_integrals_for_strain_rotation_and_divergence():
    angle, radius = sp.symbols("theta r", real=True, nonnegative=True)
    normal = sp.Matrix([sp.sin(angle), sp.cos(angle)])
    fields = (
        (sp.diag(1, -1), 0),
        (sp.Matrix([[0, -1], [1, 0]]), 0),
        (sp.eye(2), 2 * sp.pi * radius**3),
    )
    for matrix, expected in fields:
        increment = radius * matrix * normal
        flux = normal.dot(increment) * increment.dot(increment)
        assert sp.simplify(sp.integrate(flux, (angle, 0, 2 * sp.pi)) - expected) == 0


def test_anelastic_sinusoidal_manufactured_field_and_gradient():
    x, z, rate = sp.symbols("x z rate", real=True)
    rho = sp.exp(rate*z)
    velocity = sp.Matrix([sp.sin(x)*sp.sin(z)/rho, 0, sp.cos(x)*sp.cos(z)/rho])
    gradient = velocity.jacobian([x, sp.Symbol("y"), z])
    expected = sp.Matrix([
        [sp.cos(x)*sp.sin(z)/rho, 0, sp.sin(x)*(sp.cos(z)-rate*sp.sin(z))/rho],
        [0, 0, 0],
        [-sp.sin(x)*sp.cos(z)/rho, 0, sp.cos(x)*(-sp.sin(z)-rate*sp.cos(z))/rho],
    ])
    assert all(sp.simplify(value) == 0 for value in gradient - expected)
    assert sp.simplify(sp.diff(rho*velocity[0], x) + sp.diff(rho*velocity[2], z)) == 0


def test_periodic_manufactured_flow_gradient_and_continuity_defect():
    x, y, z, beta, shear, dilation = sp.symbols("x y z beta shear dilation", real=True)
    f = 1 + shear*z
    velocity = sp.Matrix([
        -(beta*f - shear)*sp.cos(x) + sp.sin(x)*sp.cos(y) + dilation*sp.sin(x),
        -sp.cos(x)*sp.sin(y),
        f*sp.sin(x),
    ])
    gradient = velocity.jacobian([x, y, z])
    expected = sp.Matrix([
        [(beta*f-shear)*sp.sin(x)+sp.cos(x)*sp.cos(y)+dilation*sp.cos(x),
         -sp.sin(x)*sp.sin(y), -beta*shear*sp.cos(x)],
        [sp.sin(x)*sp.sin(y), -sp.cos(x)*sp.cos(y), 0],
        [f*sp.cos(x), 0, shear*sp.sin(x)],
    ])
    assert all(sp.simplify(value) == 0 for value in gradient - expected)
    assert sp.simplify(sp.trace(gradient) - beta*velocity[2] - dilation*sp.cos(x)) == 0
