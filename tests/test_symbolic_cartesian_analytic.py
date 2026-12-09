"""Symbolic checks for the affine Cartesian manufactured increment fields."""

import numpy as np
import sympy as sp

from lossett.calc.cartesian_filter import filter_horizontal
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


def test_spectral_work_divergence_correction_for_exact_triad():
    """Derive nonzero transfer, nonlinear work and correction independently."""
    x, y = sp.symbols("X Y", nonzero=True)
    m = sp.symbols("m0:9", real=True)
    sin_x = (x - 1/x)/(2*sp.I)
    sin_y = (y - 1/y)/(2*sp.I)
    sin_xy = (x*y - 1/(x*y))/(2*sp.I)
    u = [sin_x + sin_y, sin_x + sin_xy]
    coords = (x, y)

    def filtered(expr):
        terms = []
        for term in sp.Add.make_args(sp.expand(expr)):
            powers = term.as_powers_dict()
            k, l = int(powers.get(x, 0)), int(powers.get(y, 0))
            terms.append(term*m[k*k + l*l])
        return sp.expand(sum(terms).subs(m[0], 1))

    def derivative(expr, coordinate):
        return sp.expand(sp.I*coordinate*sp.diff(expr, coordinate))

    def average(expr):
        terms = sp.Add.make_args(sp.expand(expr))
        return sp.simplify(sum(term for term in terms
                               if term.as_powers_dict().get(x, 0) == 0
                               and term.as_powers_dict().get(y, 0) == 0))

    mean = [filtered(value) for value in u]
    grad = [[derivative(mean[i], coords[j]) for j in range(2)] for i in range(2)]
    chi = sum(derivative(u[j], coords[j]) for j in range(2))
    stress = [[filtered(u[i]*u[j]) - mean[i]*mean[j] for j in range(2)] for i in range(2)]
    nonlinear = [sum(u[j]*derivative(u[i], coords[j]) for j in range(2)) for i in range(2)]
    transfer = -average(sum(stress[i][j]*grad[i][j] for i in range(2) for j in range(2)))
    work = average(sum(mean[i]*filtered(nonlinear[i]) for i in range(2)))
    correction = average(
        sum(value**2 for value in mean)*sum(grad[j][j] for j in range(2))/2
        - sum(mean[i]*filtered(u[i]*chi) for i in range(2))
    )
    expected = (m[1]**2*m[2]/4 - m[1]**2/2 + m[2]**2/4,
                m[2]**2/4, m[1]**2*(2 - m[2])/4)
    assert all(sp.expand(actual - reference) == 0
               for actual, reference in zip((transfer, work, correction), expected))
    assert sp.expand(work - correction - transfer) == 0

    n = 24
    xx, yy = np.meshgrid(2*np.pi*np.arange(n)/n, 2*np.pi*np.arange(n)/n, indexing="ij")
    velocity = np.stack((np.sin(xx) + np.sin(yy), np.sin(xx) + np.sin(xx + yy)), axis=-1)
    gradient = np.empty((n, n, 2, 2))
    gradient[..., 0, 0], gradient[..., 0, 1] = np.cos(xx), np.cos(yy)
    gradient[..., 1, 0] = np.cos(xx) + np.cos(xx + yy)
    gradient[..., 1, 1] = np.cos(xx + yy)
    wavenumber = np.fft.fftfreq(n, d=1/n)
    kx, ky = np.meshgrid(wavenumber, wavenumber, indexing="ij")
    for kappa in (0.8, 1.7, 3.):
        response = np.exp(-(kx*kx + ky*ky)/(2*kappa**2))
        kernel = np.fft.ifft2(response).real
        mean_u = filter_horizontal(velocity, kernel)
        mean_grad = filter_horizontal(gradient, kernel)
        tau = filter_horizontal(velocity[..., :, None]*velocity[..., None, :], kernel)
        tau -= mean_u[..., :, None]*mean_u[..., None, :]
        pi = -np.einsum("...ij,...ij->...", tau, mean_grad).mean()
        advective = np.einsum("...ij,...j->...i", gradient, velocity)
        nonlinear_work = np.sum(mean_u*filter_horizontal(advective, kernel), axis=-1).mean()
        div = np.trace(gradient, axis1=-2, axis2=-1)
        div_mean = np.trace(mean_grad, axis1=-2, axis2=-1)
        correction_value = (np.sum(mean_u**2, axis=-1)*div_mean/2
                            - np.sum(mean_u*filter_horizontal(velocity*div[..., None], kernel),
                                     axis=-1)).mean()
        reference = [float(value.subs({m[1]: np.exp(-1/(2*kappa**2)),
                                       m[2]: np.exp(-1/kappa**2)})) for value in expected]
        assert abs(reference[2]) > 1e-3
        np.testing.assert_allclose((pi, nonlinear_work, correction_value), reference,
                                   rtol=0, atol=1e-14)
