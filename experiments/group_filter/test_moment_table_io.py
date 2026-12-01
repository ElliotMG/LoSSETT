import numpy as np

from moment_table_io import build_tables, read_array, write_array


def test_sparse_table_matches_dense_including_outside_support():
    directions = np.array([[1., 0., 0.], [0.98, 0.2, 0.], [0., 1., 0.], [-1., 0., 0.]])
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    indices = np.array([0, 1], dtype=np.int64)
    supports = np.array([0.3, 0.1])
    coefficients = np.zeros((2, 2, 2, 3))
    coefficients[:, :, 0, :] = [[1., 2., 3.], [4., 5., 6.]]

    dense, sparse = build_tables(directions[0], directions, indices, supports, coefficients, 2)

    assert dense.shape == (2, 2, 2, 3)
    assert sparse.shape == (2, 2, 3)
    np.testing.assert_array_equal(sparse, dense.reshape(2, -1, 3)[:, indices, :])
    assert np.count_nonzero(dense.reshape(2, -1, 3)[:, 2:, :]) == 0
    assert np.count_nonzero(sparse[1, 1]) == 0


def test_array_io_round_trip_and_refuses_overwrite(tmp_path):
    import pytest

    array = np.arange(60., dtype=np.float64).reshape(2, 10, 3)
    path = tmp_path / "table.npy"
    written = write_array(path, array)
    loaded, read = read_array(path)
    np.testing.assert_array_equal(loaded, array)
    assert written["bytes"] == read["bytes"] == path.stat().st_size
    assert written["sha256"] == read["sha256"]
    with pytest.raises(FileExistsError):
        write_array(path, array)
