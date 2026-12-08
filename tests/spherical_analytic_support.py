"""Numerical kernel responses for independent spherical analytic references."""

import numpy as np
from scipy.integrate import quad


def compact_mollifier_responses(scale, degree):
    def integral(order):
        def integrand(theta):
            profile = np.exp(-1 / (1 - (theta / (2 * scale))**2))
            return profile * np.sin(theta) * np.polynomial.legendre.Legendre.basis(order)(np.cos(theta))

        return quad(integrand, 0, 2 * scale, epsabs=1e-13, epsrel=1e-13)[0]

    responses = np.array([integral(order) for order in range(degree + 1)])
    return responses / responses[0]
