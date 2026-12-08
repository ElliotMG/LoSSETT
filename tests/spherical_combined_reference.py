"""Exact SO(3) polynomial-moment reference for the combined analytic flow."""

from functools import lru_cache

import sympy as sp


@lru_cache(maxsize=None)
def symbolic_combined_transfers(axis, other):
    """Derive continuum totals at a local origin with n=(0, 0, 1).

    ``axis`` and ``other`` are the mutually orthogonal unit vectors defining
    the poloidal axis and the degree-two toroidal matrix, in a right-handed
    local Cartesian frame. Their entries may be exact SymPy expressions.
    """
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
    return variables, h, g, increment, les
