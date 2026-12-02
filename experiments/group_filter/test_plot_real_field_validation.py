import numpy as np

from plot_real_field_validation import commutator_maxima, underresolved


def test_commutator_maxima_are_per_channel_and_normalization():
    rows = [
        {"raw_commutators_over_rms": [1., 4., 2.], "row_commutators_over_rms": [3., 1., 7.]},
        {"raw_commutators_over_rms": [2., 3., 5.], "row_commutators_over_rms": [1., 5., 6.]},
    ]
    np.testing.assert_array_equal(commutator_maxima(rows, "none"), [2., 4., 5.])
    np.testing.assert_array_equal(commutator_maxima(rows, "row"), [3., 5., 7.])


def test_underresolved_marks_floor_and_global_mass_tolerance():
    assert underresolved((481, 640), 100., 0.001)
    assert underresolved((961, 1280), 100., 0.023)
    assert not underresolved((961, 1280), 200., 0.006)
