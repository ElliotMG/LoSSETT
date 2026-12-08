"""Symbolic checks independent of the spherical filtering implementations."""

import sympy as sp
import numpy as np


def test_spherical_filter_spectrum_manufactured_degree_energies():
    """Derive the orthogonal degree energies used by the local-spectrum test."""
    z = sp.symbols("z", real=True)
    modes = (
        (0, 0, sp.Rational(3, 2)),
        (1, sp.Rational(1, 4), 3*z/5),
        (3*z/2, 0, (3*z*z - 1)/5),
    )
    for degree, factor, radial_amplitude in (
        (1, 1, sp.Rational(3, 5)), (2, sp.Rational(1, 2), sp.Rational(2, 5))
    ):
        scalar = sp.legendre(degree, z)
        assert sp.expand(sp.diff((1-z*z)*sp.diff(scalar, z), z)
                         + degree*(degree+1)*scalar) == 0
        assert modes[degree][0] == factor*sp.diff(scalar, z)
        assert sp.expand(modes[degree][2] - radial_amplitude*scalar) == 0

    def inner(left, right):
        tangent = (1-z*z) * (left[0]*right[0] + left[1]*right[1])
        return sp.integrate(tangent + left[2]*right[2], (z, -1, 1))/2

    for i, left in enumerate(modes):
        for right in modes[i+1:]:
            assert inner(left, right) == 0
    expected = (
        sp.Rational(3, 2)**2/2,
        ((1 + sp.Rational(1, 4)**2)*sp.Rational(2, 3) + sp.Rational(3, 5)**2/3)/2,
        (sp.Rational(1, 4)*sp.Rational(6, 5) + sp.Rational(2, 5)**2/5)/2,
    )
    for mode, energy in zip(modes, expected):
        assert sp.simplify(inner(mode, mode)/2 - energy) == 0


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


def test_legacy_axisymmetric_three_dimensional_strain():
    phi, radius = sp.symbols("phi r", real=True, nonzero=True)
    rotation, divergence, radial, dr_rotation, dr_divergence, dr_radial = sp.symbols(
        "rotation divergence radial dr_rotation dr_divergence dr_radial", real=True
    )
    h1, h2 = sp.symbols("h1 h2", real=True)
    mu, cosine = sp.sin(phi), sp.cos(phi)
    u = h1 * rotation * cosine
    v = h2 * divergence * mu * cosine
    w = h1 * radial * mu
    actual = sp.Matrix([
        [(w - v * sp.tan(phi)) / radius, 0,
         (h1 * dr_rotation * cosine - u / radius) / 2],
        [0, (sp.diff(v, phi) + w) / radius,
         (h2 * dr_divergence * mu * cosine - v / radius + sp.diff(w, phi) / radius) / 2],
        [(h1 * dr_rotation * cosine - u / radius) / 2,
         (h2 * dr_divergence * mu * cosine - v / radius + sp.diff(w, phi) / radius) / 2,
         h1 * dr_radial * mu],
    ])
    expected = sp.Matrix([
        [(radial*h1*mu - divergence*h2*mu**2)/radius, 0,
         h1*cosine*(dr_rotation - rotation/radius)/2],
        [0, (radial*h1*mu + divergence*h2*(1 - 2*mu**2))/radius,
         cosine*(h2*mu*(dr_divergence - divergence/radius) + radial*h1/radius)/2],
        [h1*cosine*(dr_rotation - rotation/radius)/2,
         cosine*(h2*mu*(dr_divergence - divergence/radius) + radial*h1/radius)/2,
         dr_radial*h1*mu],
    ])
    assert all(sp.trigsimp(value) == 0 for value in actual - expected)


def test_legacy_radial_flow_discrete_transfer_reference(monkeypatch):
    from tests.spherical_radial_reference import radial_flow_reference

    mu, t = sp.symbols("mu t", real=True)
    h1, h2, h3 = sp.Rational(3, 5), sp.Rational(2, 5), sp.Rational(1, 5)
    g1, g2, g3 = h1**2, h2**2, h3**2
    moments = (1, g1*mu, (1 + 2*g2*sp.legendre(2, mu))/3,
               (3*g1*mu + 2*g3*sp.legendre(3, mu))/5)

    def average(polynomial):
        return sum(coefficient * moments[power[0]]
                   for power, coefficient in sp.Poly(polynomial, t).terms())

    amplitudes = [sp.Rational(4, 5), sp.Integer(1), sp.Rational(6, 5)]
    pressure = [sp.Integer(1), sp.Integer(2), sp.Integer(3)]
    density = [sp.Rational(11, 10), sp.Rational(13, 10), sp.Rational(8, 5)]
    gravity, radius = sp.Rational(4, 5), sp.Rational(21, 5)
    a = amplitudes[1]
    rate = -density[1]*gravity*(amplitudes[2] - amplitudes[0])/(pressure[2] - pressure[0])
    log_rate = -density[1]*gravity*sp.log(density[2]/density[0])/(pressure[2] - pressure[0])
    second = average((t - mu)**2)
    third = average((t - mu)**3)
    flux_rate = -density[1]*gravity*(amplitudes[2]**3 - amplitudes[0]**3)*third / (
        pressure[2] - pressure[0])
    vertical = -(flux_rate + 3*rate*mu*a**2*second + 2*a**3*third/radius
                 + log_rate*(a**3*third + a**3*mu*second))/4
    mixed = -a**3*mu*second/(2*radius)
    stress = a**2*((1 + 2*h2*sp.legendre(2, mu))/3 - h1**2*mu**2)
    les = -stress*h1*mu*rate
    values = np.array([-1., -0.3, 0.4, 1.])
    monkeypatch.setattr("tests.spherical_radial_reference.compact_mollifier_responses",
                        lambda _scale, _degree: np.array([1., float(h1), float(h2), float(h3)]))
    expected_les, expected_increment = radial_flow_reference(
        np.arcsin(values), np.array([0.]), np.asarray(pressure, dtype=float),
        np.asarray(density, dtype=float), float(gravity), np.asarray(amplitudes, dtype=float),
        float(radius), 0.7,
    )
    for actual, symbolic in ((expected_les[:, 0, 0], les),
                             (expected_increment[:, 0, 0], vertical + mixed),
                             (expected_increment[:, 0, 3], vertical),
                             (expected_increment[:, 0, 4], mixed)):
        np.testing.assert_allclose(actual, sp.lambdify(mu, symbolic, "numpy")(values),
                                   rtol=1e-13, atol=1e-14)


def test_legacy_tensor_divergence_manufactured_fields():
    phi, lon, radius, response = sp.symbols("phi lon R h", real=True, nonzero=True)
    s, c = sp.sin(phi), sp.cos(phi)
    cases = (
        (response*100*s, 0, response*100*s, 0, response*100*c/radius),
        ((1-response)*100/3, 0, response*100*c*c + (1-response)*100/3,
         0, -response*300*s*c/radius),
        (response*200*s*sp.cos(2*lon), -response*100*(1+s*s)*sp.sin(2*lon),
         -response*200*s*sp.cos(2*lon), -response*400*s*c*sp.sin(2*lon)/radius,
         -response*400*c*sp.cos(2*lon)/radius),
    )
    for ee, en, nn, expected_east, expected_north in cases:
        east = (sp.diff(ee, lon)/c + sp.diff(en, phi) - 2*sp.tan(phi)*en)/radius
        north = (sp.diff(en, lon)/c + sp.diff(nn, phi) + sp.tan(phi)*(ee - nn))/radius
        assert sp.trigsimp(east - expected_east) == 0
        assert sp.trigsimp(north - expected_north) == 0


def test_legacy_spherical_gradient_and_radial_shell_integrals():
    phi, lon, radius, amplitude, bearing, a, b = sp.symbols(
        "phi lon R A theta a b", real=True, nonzero=True
    )
    for east, north, expected_divergence, expected_curl in (
        (0, amplitude*sp.cos(phi), -2*amplitude*sp.sin(phi)/radius, 0),
        (-amplitude*sp.cos(phi), 0, 0, -2*amplitude*sp.sin(phi)/radius),
    ):
        divergence = (sp.diff(east, lon) + sp.diff(north*sp.cos(phi), phi))/(radius*sp.cos(phi))
        curl = (sp.diff(north, lon) - sp.diff(east*sp.cos(phi), phi))/(radius*sp.cos(phi))
        assert sp.trigsimp(divergence - expected_divergence) == 0
        assert sp.trigsimp(curl - expected_curl) == 0
    longitudinal = a + b*sp.cos(bearing)
    integrand = longitudinal**3
    expected = 2*sp.pi*(a**3 + sp.Rational(3, 2)*a*b**2)
    assert sp.simplify(sp.integrate(integrand, (bearing, 0, 2*sp.pi)) - expected) == 0


def test_legacy_degree_one_and_two_harmonic_flow_divergence():
    x, y, z, ax, ay, az = sp.symbols("x y z ax ay az", real=True)
    n = sp.Matrix([x, y, z])
    axis = sp.Matrix([ax, ay, az])
    projection = sp.eye(3) - n*n.T

    def on_sphere(expression):
        return sp.reduced(sp.expand(expression), [x*x + y*y + z*z - 1], x, y, z)[1]

    for scalar, degree in ((axis.dot(n), 1), (x*z, 2)):
        gradient = projection*sp.Matrix([sp.diff(scalar, coordinate) for coordinate in n])
        rotation = n.cross(gradient)
        divergence = sp.trace(projection*gradient.jacobian(n))
        rotated_divergence = sp.trace(projection*rotation.jacobian(n))
        assert on_sphere(divergence + degree*(degree+1)*scalar) == 0
        assert on_sphere(rotated_divergence) == 0


def test_legacy_degree_two_surface_hessian_and_solid_rotation_gradient():
    x, y, z, radius = sp.symbols("x y z r", real=True, nonzero=True)
    wx, wy, wz = sp.symbols("wx wy wz", real=True)
    n = sp.Matrix([x, y, z])
    projector = sp.eye(3) - n*n.T
    scalar = x*z
    gradient = projector*sp.Matrix([z, 0, x])
    surface_hessian = projector*gradient.jacobian(n)*projector
    matrix = sp.Matrix([[0, 0, 1], [0, 0, 0], [1, 0, 0]])
    expected_hessian = projector*matrix*projector - 2*scalar*projector

    def on_sphere(expression):
        return sp.reduced(sp.expand(expression), [x*x + y*y + z*z - 1], x, y, z)[1]

    assert all(on_sphere(value) == 0 for value in surface_hessian - expected_hessian)
    rotation = sp.Matrix([[0, -wz, wy], [wz, 0, -wx], [-wy, wx, 0]])
    velocity = radius*rotation*n
    full_gradient = velocity.jacobian(n)*projector/radius + sp.diff(velocity, radius)*n.T
    assert all(sp.expand(value) == 0 for value in full_gradient - rotation)


def test_legacy_fixed_shell_gradient_for_radial_harmonic_and_rotation():
    x, y, z, radius = sp.symbols("x y z r", real=True, nonzero=True)
    coefficient = sp.symbols("c", real=True)
    ax, ay, az, wx, wy, wz = sp.symbols("ax ay az wx wy wz", real=True)
    n = sp.Matrix([x, y, z])
    projector = sp.eye(3) - n*n.T
    rotation = sp.Matrix([[0, -wz, wy], [wz, 0, -wx], [-wy, wx, 0]])
    velocity = sp.Matrix([ax, ay, az]) + rotation*n + coefficient*n
    gradient = velocity.jacobian(n)*projector/radius
    expected = (rotation + coefficient*sp.eye(3))*projector/radius
    assert all(sp.expand(value) == 0 for value in gradient - expected)

    radial = sp.legendre(8, z)
    gradient = (radial*n).jacobian(n)*projector/radius
    dz = projector*sp.Matrix([0, 0, 1])
    expected = (radial*projector + n*sp.diff(radial, z)*dz.T)/radius
    assert all(sp.expand(value) == 0 for value in gradient - expected)


def test_legacy_spectral_shell_work_equals_radial_energy_flux_divergence():
    x, y, z, radius = sp.symbols("x y z r", real=True)
    a, b, c = sp.symbols("a b c", real=True)
    point = sp.Matrix([x, y, z])
    velocity = sp.Matrix([x*x + a*x + c, -(2*x + a)*y + b, 0])
    gradient = velocity.jacobian(point)
    assert sp.trace(gradient) == 0
    nonlinear = gradient*velocity
    nx, ny, nz = sp.symbols("nx ny nz", real=True)
    normal = sp.Matrix([nx, ny, nz])

    def average(expression):
        polynomial = sp.Poly(sp.expand(expression.subs(dict(zip(point, radius*normal)))), nx, ny, nz)
        total = 0
        for powers, coefficient in polynomial.terms():
            if any(power % 2 for power in powers):
                continue
            half = [power//2 for power in powers]
            total += coefficient*sp.prod(sp.rf(sp.Rational(1, 2), power) for power in half) \
                / sp.rf(sp.Rational(3, 2), sum(half))
        return sp.expand(total)

    flux = average((velocity.dot(velocity)/2)*velocity.dot(normal))
    work = average(velocity.dot(nonlinear))
    expected_flux = a*radius*(-35*b**2 + 35*c**2 + 56*c*radius**2 + 9*radius**4)/105
    assert sp.expand(flux - expected_flux) == 0
    assert sp.expand(work - sp.diff(flux, radius) - 2*flux/radius) == 0


def test_impermeable_toroidal_shell_local_work():
    x, y, z = sp.symbols("x y z", real=True)
    point = sp.Matrix([x, y, z])
    matrix = sp.Matrix([[0, 0, 1], [0, 0, 0], [1, 0, 0]])
    velocity = point.cross(matrix*point)
    gradient = velocity.jacobian(point)
    work = sp.expand(velocity.dot(gradient*velocity))
    expected = y*(x*x - z*z)*(x*x + y*y + z*z)
    assert sp.expand(point.dot(velocity)) == 0
    assert sp.trace(gradient) == 0
    assert sp.expand(work - expected) == 0
    assert sp.expand(work.subs(y, -y) + work) == 0


def test_anelastic_increment_component_integrands_sum_to_total():
    radius, log_density = sp.symbols("r L", real=True, nonzero=True)
    u, v, w, u0, v0, w0 = sp.symbols("u v w u0 v0 w0", real=True)
    g = sp.Matrix(3, 3, sp.symbols("g0:9", real=True))
    g[2, 2] = -log_density*w - g[0, 0] - g[1, 1]
    delta = sp.Matrix([u - u0, v - v0, w - w0])
    tangent = sp.Matrix([delta[0], delta[1], 0])
    qh, dw = tangent.dot(tangent), delta[2]
    div = g[0, 0] + g[1, 1] - 2*dw/radius
    isotropic = -(div*qh/2 + (tangent.T*g*tangent)[0] - dw*qh/radius)/4
    normal = -dw**2*(3*g[2, 2] + 2*dw/radius + log_density*w)/4
    radial_gradient = (g*tangent)[2] + (tangent[0]*u + tangent[1]*v)/radius
    horizontal_mixed = -(div*dw**2 + 2*dw*radial_gradient
                         - 2*dw*(tangent[0]*u0 + tangent[1]*v0)/radius)/4
    vertical_mixed = -(g[2, 2]*qh + 2*dw*(tangent[0]*g[0, 2] + tangent[1]*g[1, 2])
                       + (2*dw/radius + log_density*w)*qh)/4
    total = -(delta.T*g*delta)[0]/2
    assert sp.simplify(2*isotropic + normal + horizontal_mixed + vertical_mixed - total) == 0


def test_legacy_spherical_anelastic_budget_manufactured_field():
    x, y, z = sp.symbols("x y z", real=True)
    coordinates = sp.Matrix([x, y, z])
    r2 = coordinates.dot(coordinates)
    potential = x + x*y + x*z + y*z + sp.Rational(3, 10)*z*z
    dp = sp.Matrix([sp.diff(potential, coordinate) for coordinate in coordinates])
    hessian = dp.jacobian(coordinates)
    mass = sp.Matrix([2*y*potential + r2*dp[1], -2*x*potential - r2*dp[0], 0])
    expected_derivative = sp.zeros(3)
    expected_derivative[0, :] = (2*sp.Matrix([[0, 1, 0]])*potential
                                + 2*y*dp.T + 2*coordinates.T*dp[1] + r2*hessian[1, :])
    expected_derivative[1, :] = -(2*sp.Matrix([[1, 0, 0]])*potential
                                 + 2*x*dp.T + 2*coordinates.T*dp[0] + r2*hessian[0, :])
    assert all(sp.expand(value) == 0 for value in mass.jacobian(coordinates) - expected_derivative)
    assert sp.expand(sp.trace(mass.jacobian(coordinates))) == 0
    rho = 1 + r2
    velocity = mass/rho
    expected_gradient = expected_derivative/rho - mass*(2*coordinates).T/rho**2
    assert all(sp.simplify(value) == 0 for value in velocity.jacobian(coordinates) - expected_gradient)
    assert sp.simplify(sum(sp.diff(rho*velocity[i], coordinates[i]) for i in range(3))) == 0
