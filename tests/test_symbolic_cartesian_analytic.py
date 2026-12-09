"""Symbolic checks for the affine Cartesian manufactured increment fields."""

import numpy as np
import sympy as sp

from tests.cartesian_spectral_reference import periodic_spectral_field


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


def test_periodic_spectral_field_gradient_and_energy():
    """Derive the spectral test field and its periodic mean energy."""
    x, y = sp.symbols("x y", real=True)
    modes = (
        (sp.Integer(1), 1, 0, sp.Integer(0)),
        (sp.Rational(7, 10), 0, 2, sp.Rational(3, 10)),
        (sp.Rational(4, 5), 1, 1, sp.Rational(1, 5)),
        (sp.Rational(3, 5), 2, 1, sp.Rational(9, 10)),
        (sp.Rational(1, 2), 2, -1, sp.Rational(3, 10)),
        (sp.Rational(2, 5), 3, 2, sp.Rational(7, 10)),
    )
    streamfunction = sum(a * sp.sin(kx*x + ky*y + phase) for a, kx, ky, phase in modes)
    velocity = sp.Matrix([
        sp.diff(streamfunction, y) + sp.Rational(1, 5),
        -sp.diff(streamfunction, x),
        sp.Rational(3, 5)*sp.sin(x-y+sp.Rational(2, 5))
        + sp.Rational(2, 5)*sp.cos(2*x+y) + sp.Rational(3, 10),
    ])
    gradient = velocity.jacobian([x, y])
    assert sp.simplify(sp.diff(velocity[0], x) + sp.diff(velocity[1], y)) == 0
    evaluate = sp.lambdify((x, y), list(velocity) + list(gradient), "numpy")
    numerical_velocity, numerical_gradient, _ = periodic_spectral_field()
    coordinates = 2*np.pi*np.arange(24)/24
    xx, yy = np.meshgrid(coordinates, coordinates, indexing="ij")
    values = evaluate(xx, yy)
    for i in range(3):
        np.testing.assert_allclose(values[i], numerical_velocity[..., i], rtol=0, atol=1e-14)
        for j in range(2):
            np.testing.assert_allclose(values[3 + 2*i + j], numerical_gradient[..., i, j],
                                       rtol=0, atol=1e-13)
    exact_speed_squared = (
        sp.Rational(1, 5)**2
        + sum(a*a*(kx*kx + ky*ky)/2 for a, kx, ky, _ in modes)
        + (sp.Rational(3, 5)**2 + sp.Rational(2, 5)**2)/2 + sp.Rational(3, 10)**2
    )
    np.testing.assert_allclose(np.mean(np.sum(numerical_velocity**2, axis=-1)),
                               float(exact_speed_squared), rtol=0, atol=2e-14)
