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


def test_anelastic_poloidal_radial_total_transfers():
    mu, t, c, g1, g2, g3 = sp.symbols("mu t c g1 g2 g3", real=True)
    a, b, da, db, radius = sp.symbols("a b da db r", real=True, nonzero=True)
    p2, p3 = (3*mu**2 - 1)/2, (5*mu**3 - 3*mu)/2
    mean1 = g1*mu
    mean2 = (1 + 2*g2*p2)/3
    mean3 = (3*g1*mu + 2*g3*p3)/5
    mean_dot = mu*(1 + 2*g2)/3
    moments = {(0, 0): 1, (1, 0): mean1, (2, 0): mean2,
               (3, 0): mean3, (0, 1): g1, (1, 1): mean_dot}

    def filtered(expression):
        return sp.expand(sum(coefficient * moments[powers]
                             for powers, coefficient in sp.Poly(expression, t, c).terms()))

    horizontal_squared = 2 - 2*c - (t - mu)**2
    radial_squared = (t - mu)**2
    mixed_inner = (t - mu) * (1 - t*t - c + mu*t)
    shear = da + (b - a)/radius
    strain_contraction = ((b - a)/radius * a*a*t*horizontal_squared
                          + db*b*b*t*radial_squared + shear*a*b*mixed_inner)
    e1 = (2 - mu**2)*mean1 - 2*mean_dot - mean3 + 2*mu*mean2
    e2 = mean3 - 2*mu*mean2 + mu**2*mean1
    e3 = mean1 - mu - mean3 + 2*mu*mean2 - mean_dot + mu*g1 - mu**2*mean1
    expected_increment = -sp.Rational(1, 2) * (
        a*a*(b - a)/radius*e1 + b*b*db*e2 + shear*a*b*e3)
    assert sp.expand(-filtered(strain_contraction)/2 - expected_increment) == 0

    h1, h2, tangent = sp.symbols("h1 h2 tangent", real=True)
    axis = sp.Matrix([tangent, 0, mu])
    transform = sp.diag(a, a, b)
    alpha, beta = (1 - h2)/3, h2 - h1**2
    stress = transform * (alpha*sp.eye(3) + h2*axis*axis.T) * transform
    mean = h1 * transform * axis
    stress -= mean * mean.T
    strain = h1 * sp.Matrix([
        [(b - a)*mu/radius, 0, shear*tangent/2],
        [0, (b - a)*mu/radius, 0],
        [shear*tangent/2, 0, db*mu],
    ])
    actual_les = -sp.trace(stress * strain)
    expected_les = -h1*mu * (
        a*a*(2*alpha + beta*(1 - mu**2))*(b - a)/radius
        + a*b*beta*(1 - mu**2)*shear + b*b*(alpha + beta*mu**2)*db)
    assert sp.reduced(sp.expand(actual_les - expected_les),
                      [tangent**2 + mu**2 - 1], tangent, mu)[1] == 0
    expected_normal = -h1*mu*b*b*(alpha + beta*mu**2)*db
    expected_mixed = -h1*mu*a*b*beta*(1 - mu**2)*shear
    for actual, expected in ((-stress[2, 2]*strain[2, 2], expected_normal),
                             (-2*stress[0, 2]*strain[0, 2], expected_mixed)):
        assert sp.reduced(sp.expand(actual - expected),
                          [tangent**2 + mu**2 - 1], tangent, mu)[1] == 0

    log_rate = sp.symbols("log_rate", real=True)
    s2, s3 = filtered((t - mu)**2), filtered((t - mu)**3)
    horizontal_structure = filtered(horizontal_squared)
    flux = filtered((t - mu)*horizontal_squared)
    cross_integrand = (t - mu)*(c - mu*t - (1 - mu**2))
    cross = filtered(cross_integrand)
    mixed_horizontal = filtered(
        (-2*a*t/radius + 2*b*mu/radius)*b*b*radial_squared
        - 2*a*a*b/radius*cross_integrand + 2*a*b*b/radius*mixed_inner)
    expected_horizontal = (-2*a/radius*b*b*e2 + 2*b*mu/radius*b*b*s2
                           - 2*a*a*b/radius*cross + 2*a*b*b/radius*e3)
    assert sp.expand(mixed_horizontal - expected_horizontal) == 0
    ar, br = sp.Function("a")(radius), sp.Function("b")(radius)
    substitutions = {ar: a, br: b, sp.diff(ar, radius): da, sp.diff(br, radius): db}
    normal_flux = br**3*s3
    normal_terms = (
        sp.diff(normal_flux, radius) + 3*sp.diff(br, radius)*mu*br**2*s2
        + 2*normal_flux/radius + log_rate*(normal_flux + br**3*mu*s2)
    )
    expected_normal_inc = -b*b * (
        (3*db + (2/radius + log_rate)*b)*s3 + (3*db + log_rate*b)*mu*s2) / 4
    assert sp.expand(-normal_terms.subs(substitutions)/4 - expected_normal_inc) == 0
    mixed_flux = br*ar**2*flux
    mixed_vertical_terms = (
        sp.diff(mixed_flux, radius) + sp.diff(br, radius)*mu*ar**2*horizontal_structure
        + 2*ar*br*sp.diff(ar, radius)*cross + 2*mixed_flux/radius
        + log_rate*(mixed_flux + br*mu*ar**2*horizontal_structure)
    )
    expected_vertical = -(
        (db*a*a + 2*b*a*da)*flux + db*mu*a*a*horizontal_structure
        + 2*a*b*da*cross + 2/radius*b*a*a*flux
        + log_rate*b*a*a*(flux + mu*horizontal_structure)) / 4
    assert sp.expand(-mixed_vertical_terms.subs(substitutions)/4 - expected_vertical) == 0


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
