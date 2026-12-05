import numpy as np
import pytest

from experiments.group_filter.regional_pairwise_map import calculate, region_indices


def test_region_wraps_and_orders_longitude():
    rows, cols, longitude = region_indices(np.array([-90, 30, 50, 70, 90]),
                                           np.array([0, 30, 90, 180, 230, 270, 330]))
    np.testing.assert_array_equal(rows, [1, 2, 3])
    np.testing.assert_array_equal(cols, [4, 5, 6, 0, 1])
    np.testing.assert_array_equal(longitude, [-130, -90, -30, 0, 30])


def test_calculate_keeps_requested_origins_and_rejects_bad_closure():
    class Calculator:
        quadrature_tolerance = 0.01

        def increment_at(self, row, col, *, decomposition):
            assert decomposition
            return np.array([row + col, row, col, 0, 0]), 1.

        def les_at(self, row, col, *, decomposition):
            assert decomposition
            return np.array([row - col, row, -col, 0, 0]), 1.

    calc = Calculator()
    values, masses = calculate(calc, [2, 5], [7, 1])
    np.testing.assert_array_equal(values[:, :, :, 0], [[[9, 3], [12, 6]], [[-5, 1], [-2, 4]]])
    np.testing.assert_array_equal(masses, np.ones((2, 2, 2)))
    calc.les_at = lambda row, col, *, decomposition: (np.array([1., 0, 0, 0, 0]), 1.)
    with pytest.raises(ArithmeticError, match="invalid result"):
        calculate(calc, [2], [7])
