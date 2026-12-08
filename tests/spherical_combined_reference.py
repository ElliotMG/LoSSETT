"""Exact SO(3) polynomial-moment reference for the combined analytic flow."""

from functools import lru_cache

import numpy as np
import sympy as sp

from tests.spherical_analytic_support import compact_mollifier_responses
from tests.spherical_anelastic_reference import (
    HEIGHT, SCALE, SURFACE, density_and_log_rate, horizontal_amplitude, horizontal_rate,
    radial_amplitude, velocity_case,
)


def _reference_substitutions(profile, combined_reference):
    variables, h, g, _, _ = combined_reference
    a, b, t, da, db, dt, radius = variables
    height = HEIGHT
    log_rate = density_and_log_rate(profile, height)[1]
    aa, bb = horizontal_amplitude(height), radial_amplitude(profile, height)
    tt = 0.7*np.sin(np.pi*height/8)
    responses = compact_mollifier_responses(SCALE, 6)
    values = {a: aa, b: bb, t: tt, da: horizontal_rate(height),
              db: 2*aa/(SURFACE+height) - (2/(SURFACE+height)+log_rate)*bb,
              dt: 0.7*np.pi/8*np.cos(np.pi*height/8), radius: SURFACE+height,
              **dict(zip(h[1:], responses[1:5])), **dict(zip(g[1:], responses[1:7]**2))}
    return values, ({t: 0, dt: 0}, {a: 0, b: 0, da: 0, db: 0})


def _evaluate_with_cross_terms(expressions, values, separate_flows):
    def cross(expression):
        return expression - sum(expression.subs(flow) for flow in separate_flows)

    return (np.array([float(expression.subs(values)) for expression in expressions]),
            np.array([float(cross(expression).subs(values)) for expression in expressions]))


def reference_values(profile, combined_reference):
    values, separate_flows = _reference_substitutions(profile, combined_reference)
    return _evaluate_with_cross_terms(combined_reference[3:], values, separate_flows)


def reference_les_components(profile, combined_reference, axis, other):
    values, separate_flows = _reference_substitutions(profile, combined_reference)
    expressions = _symbolic_combined_reference(axis, other)[5]
    return _evaluate_with_cross_terms(expressions, values, separate_flows)


def combined_velocity_case(profile, nlat, step):
    args, _ = velocity_case(profile, nlat, step)
    lat, lon, radii, z, density, gravity, zero, poloidal, radial, scale = args
    lat_grid, lon_grid = np.meshgrid(lat, lon, indexing="ij")
    amp = 0.7*np.sin(np.pi*z/8)
    tor_u = -amp[:, None, None]*np.cos(2*lat_grid)*np.cos(lon_grid)
    tor_v = -amp[:, None, None]*np.sin(lat_grid)*np.sin(lon_grid)
    return (lat, lon, radii, z, density, gravity, tor_u, poloidal + tor_v, radial, scale), \
        (zero, poloidal, radial), (tor_u, tor_v, zero)


@lru_cache(maxsize=None)
def symbolic_combined_transfers(axis, other):
    """Derive continuum totals at a local origin with n=(0, 0, 1).

    ``axis`` and ``other`` are the mutually orthogonal unit vectors defining
    the poloidal axis and the degree-two toroidal matrix, in a right-handed
    local Cartesian frame. Their entries may be exact SymPy expressions.
    """
    return _symbolic_combined_reference(axis, other)[:5]


@lru_cache(maxsize=None)
def _symbolic_combined_reference(axis, other):
    axis, other = sp.Matrix(axis), sp.Matrix(other)
    if any(sp.simplify(value) != 0 for value in (
        axis.dot(axis) - 1, other.dot(other) - 1, axis.dot(other),
    )):
        raise ValueError("axis and other must be orthogonal unit vectors")
    quaternion = sp.symbols("q0:4", real=True)
    w, x, y, z = quaternion
    rotation = sp.Matrix([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
    ])
    rotated_axis, rotated_other = rotation*axis, rotation*other
    tensor = rotated_axis*rotated_other.T + rotated_other*rotated_axis.T
    n = sp.Matrix(sp.symbols("n0:3", real=True))
    a, b, t, da, db, dt, radius = sp.symbols("a b t da db dt r", real=True)
    variables = (a, b, t, da, db, dt, radius)
    projection = sp.eye(3) - n*n.T
    toroidal = n.cross(tensor*n)
    poloidal = projection*rotated_axis
    radial = rotated_axis.dot(n)*n
    velocity = t*toroidal + a*poloidal + b*radial
    velocity_rate = dt*toroidal + da*poloidal + db*radial
    gradient = velocity.jacobian(n)*projection/radius + velocity_rate*n.T
    origin = {n[0]: 0, n[1]: 0, n[2]: 1}
    velocity = velocity.subs(origin)
    strain = ((gradient + gradient.T)/2).subs(origin)
    unrotated = velocity.subs(dict(zip(quaternion, (1, 0, 0, 0))))

    def sphere_moment(powers):
        if any(power % 2 for power in powers):
            return sp.S.Zero
        half = [power//2 for power in powers]
        return sp.prod(sp.rf(sp.Rational(1, 2), power) for power in half) / sp.rf(2, sum(half))

    def filtered(expression, responses):
        polynomial = sp.Poly(expression, *quaternion)
        total = 0
        for degree, response in enumerate(responses):
            character = sp.Poly(sp.chebyshevu(2*degree, w), w)
            expectation = sum(
                coefficient*factor*sphere_moment((powers[0]+power, *powers[1:]))
                for powers, coefficient in polynomial.terms()
                for (power,), factor in character.terms()
            )
            total += (2*degree+1)*response*expectation
        return sp.expand(total)

    h = (sp.S.One, *sp.symbols("h1:5", real=True))
    g = (sp.S.One, *sp.symbols("g1:7", real=True))
    difference = velocity - unrotated
    increment = filtered(-(difference.T*strain*difference)[0]/2, g)
    mean = velocity.applyfunc(lambda value: filtered(value, h))
    mean_strain = strain.applyfunc(lambda value: filtered(value, h))
    second = (velocity*velocity.T).applyfunc(lambda value: filtered(value, h))
    stress = second - mean*mean.T
    les = sp.expand(-sp.trace(stress*mean_strain))
    isotropic = -(stress[0, 0] + stress[1, 1]) * (mean_strain[0, 0] + mean_strain[1, 1]) / 2
    horizontal = -sum(stress[i, j] * mean_strain[i, j] for i in range(2) for j in range(2))
    normal = -stress[2, 2] * mean_strain[2, 2]
    mixed = -2 * sum(stress[i, 2] * mean_strain[i, 2] for i in range(2))
    components = tuple(sp.expand(value) for value in (isotropic, horizontal - isotropic, normal, mixed))
    return variables, h, g, increment, les, components
