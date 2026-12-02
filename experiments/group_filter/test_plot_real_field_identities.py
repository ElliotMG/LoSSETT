import numpy as np
import pytest

from plot_real_field_identities import balance_values, continuity_values, tendency_errors


def test_balance_values_compare_sides_and_preserve_signed_residual():
    row = {"increment_transfer": 3., "les_transfer": 1., "flux_divergence": 4.,
           "endpoint_commutator": -3., "left_minus_right": 1.}
    np.testing.assert_array_equal(balance_values([row]), [[2., 1., 1.]])


def test_tendency_errors_use_peak_across_the_sampled_origins():
    rows = [{"direct_refined": 2., "filtered_expansion": 2.5},
            {"direct_refined": -1., "filtered_expansion": -1.25}]
    np.testing.assert_allclose(tendency_errors(rows), [0.2, 0.1])


def test_continuity_values_preserve_signed_correction_and_validate_residual():
    row = {"left_minus_right": 2., "continuity_correction": 3., "continuity_corrected_residual": -1.}
    np.testing.assert_array_equal(continuity_values([row]), [[2., 3., -1.]])
    row["continuity_corrected_residual"] = 1.
    with pytest.raises(ValueError, match="continuity-corrected residual"):
        continuity_values([row])
