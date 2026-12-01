import numpy as np

from disk_group_benchmark import select_rows


def test_hemisphere_selects_every_southern_ring_and_equator():
    np.testing.assert_array_equal(select_rows(9, 3, hemisphere=True), np.arange(5))
    np.testing.assert_array_equal(select_rows(9, 3, exclude_poles=True, hemisphere=True), np.arange(1, 5))


def test_default_sampled_rows_are_unchanged():
    np.testing.assert_array_equal(select_rows(9, 3), [0, 4, 8])
    np.testing.assert_array_equal(select_rows(9, 3, exclude_poles=True), [1, 4, 7])
