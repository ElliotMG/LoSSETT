"""Optional accelerated evaluation of a Legendre series."""

import numpy as np
from numba import njit


@njit(cache=True)
def legendre_series(x, coefficients):
    c0 = np.full_like(x, coefficients[-2])
    c1 = np.full_like(x, coefficients[-1])
    next_c1 = np.empty_like(x)
    for j in range(3, len(coefficients) + 1):
        nd = len(coefficients) - j + 2
        for i in range(len(x)):
            next_c1[i] = c0[i] + c1[i] * x[i] * (2 * nd - 1) / nd
            c0[i] = coefficients[-j] - c1[i] * (nd - 1) / nd
        c1, next_c1 = next_c1, c1
    result = np.empty_like(x)
    for i in range(len(x)):
        result[i] = c0[i] + c1[i] * x[i]
    return result
