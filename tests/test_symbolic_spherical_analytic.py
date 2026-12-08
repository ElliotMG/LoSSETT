"""Symbolic checks independent of the spherical filtering implementations."""

import sympy as sp


def test_toroidal_group_projections_and_increment_expression():
    x, y, z = sp.symbols("x y z", real=True)
    coefficients = sp.symbols("bxx byy bzz bxy bxz byz", real=True)
    xx, yy, zz, xy, xz, yz = coefficients
    n = sp.Matrix([x, y, z])
    b = sp.Matrix([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
    b0 = sp.Matrix([[0, 0, 1], [0, 0, 0], [1, 0, 0]])
    u = n.cross(b * n)
    u0 = n.cross(b0 * n)
    derivative = u.jacobian(n)
    strain = (derivative + derivative.T) / 2
    base_derivative = u0.jacobian(n)
    generators = (
        sp.Matrix([[0, 0, 0], [0, 0, -1], [0, 1, 0]]),
        sp.Matrix([[0, 0, 1], [0, 0, 0], [-1, 0, 0]]),
        sp.Matrix([[0, -1, 0], [1, 0, 0], [0, 0, 0]]),
    )

    def rotation_derivative(expression, generator):
        change = generator * b - b * generator
        independent = (change[0, 0], change[1, 1], change[2, 2],
                       change[0, 1], change[0, 2], change[1, 2])
        return sp.expand(sum(value * sp.diff(expression, variable)
                             for variable, value in zip(coefficients, independent)))

    def casimir(expression):
        return sp.expand(-sum(rotation_derivative(rotation_derivative(expression, generator), generator)
                              for generator in generators))

    def sphere(expression):
        return sp.factor(sp.reduced(sp.expand(expression), [x*x + y*y + z*z - 1], x, y, z)[1])

    def projections(expression):
        c1 = casimir(expression)
        c2 = casimir(c1)
        substitutions = dict(zip(coefficients, (0, 0, 0, 0, 1, 0)))
        return tuple(sphere(value.subs(substitutions)) for value in (
            (c2 - 26*c1 + 120*expression) / 120,
            -(c2 - 20*c1) / 84,
            (c2 - 6*c1) / 280,
        ))

    f = y * (x*x - z*z)
    les_product = (u.T * base_derivative * u)[0]
    cross_strain = (u0.T * strain * u)[0]
    for actual, expected in zip(projections(les_product), (0, 3*f/7, 4*f/7)):
        assert sphere(actual - expected) == 0
    for actual, expected in zip(projections(cross_strain), (0, 6*f/7, f/7)):
        assert sphere(actual - expected) == 0
    assert sphere((u0.T * base_derivative * u0)[0] - f) == 0
    assert sum(sp.diff(f, variable, 2) for variable in (x, y, z)) == 0

    g2, g3, g4 = sp.symbols("g2 g3 g4")
    expanded_increment = -sp.Rational(1, 2) * (
        g3*f - 2*(6*g2*f/7 + g4*f/7) + g2*f
    )
    closed_increment = ((5*g2 + 2*g4)/7 - g3) * f / 2
    assert sp.expand(expanded_increment - closed_increment) == 0


def test_radial_increment_structure_and_third_moments():
    mu, target, amplitude, g1, g2, g3 = sp.symbols("mu target A g1 g2 g3", real=True)
    p2 = (3*mu**2 - 1) / 2
    p3 = (5*mu**3 - 3*mu) / 2
    moments = (1, g1*mu, sp.Rational(1, 3) + 2*g2*p2/3,
               3*g1*mu/5 + 2*g3*p3/5)

    def filter_polynomial(expression):
        polynomial = sp.Poly(expression, target)
        return sum(coefficient * moments[power[0]] for power, coefficient in polynomial.terms())

    difference = amplitude * (target - mu)
    structure = filter_polynomial(difference**2)
    flux = filter_polynomial(difference**3)
    expected_structure = amplitude**2 * (sp.Rational(1, 3) + 2*g2*p2/3 - 2*g1*mu**2 + mu**2)
    expected_flux = amplitude**3 * (
        3*g1*mu/5 + 2*g3*p3/5
        - 3*mu*(sp.Rational(1, 3) + 2*g2*p2/3) + 3*g1*mu**3 - mu**3
    )
    assert sp.expand(structure - expected_structure) == 0
    assert sp.expand(flux - expected_flux) == 0


def test_poloidal_increment_closed_expression():
    mu, g1, g2, g3 = sp.symbols("mu g1 g2 g3", real=True)
    p2 = (3*mu**2 - 1) / 2
    p3 = (5*mu**3 - 3*mu) / 2
    mean_t = g1 * mu
    mean_t2 = sp.Rational(1, 3) + 2*g2*p2/3
    mean_t3 = 3*g1*mu/5 + 2*g3*p3/5
    mean_t_dot = mu * (1 + 2*g2) / 3
    increment = 2*mean_t - 2*mean_t_dot - mean_t3 + 2*mu*mean_t2 - mu**2*mean_t
    expected = mu * (7*g1/5 - 2*g2 + 3*g3/5 + mu**2*(-g1 + 2*g2 - g3))
    assert sp.expand(increment - expected) == 0


def test_poloidal_strain_and_les_stress_trace():
    x, y, z, h1, h2 = sp.symbols("x y z h1 h2", real=True)
    n = sp.Matrix([x, y, z])
    projector = sp.eye(3) - n * n.T
    axis = sp.Matrix([0, 0, 1])
    velocity = projector * axis
    derivative = velocity.jacobian(n)
    strain = projector * (derivative + derivative.T) * projector / 2
    for value in strain + z * projector:
        assert sp.reduced(sp.expand(value), [x*x + y*y + z*z - 1], x, y, z)[1] == 0
    p2 = (3*z*z - 1) / 2
    filtered_speed = 1 - (sp.Rational(1, 3) + 2*h2*p2/3)
    stress_trace = filtered_speed - h1**2 * (1 - z*z)
    expected = 2*(1 - h2*p2)/3 - h1**2*(1 - z*z)
    assert sp.expand(stress_trace - expected) == 0


def test_poloidal_and_radial_field_satisfies_spherical_anelastic_continuity():
    radius, surface, integration_radius = sp.symbols("r R s", positive=True)
    density = sp.Function("rho")
    amplitude = sp.Function("a")
    integral = sp.Integral(integration_radius * density(integration_radius) * amplitude(integration_radius),
                           (integration_radius, surface, radius))
    radial_amplitude = 2 * integral / (radius**2 * density(radius))
    divergence = (
        sp.diff(radius**2 * density(radius) * radial_amplitude, radius) / radius**2
        - 2 * density(radius) * amplitude(radius) / radius
    )
    assert sp.simplify(divergence) == 0
    assert sp.simplify(radial_amplitude.subs(radius, surface)) == 0
