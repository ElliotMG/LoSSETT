import numpy as np

import g_commutator_step_scan as scan


def test_step_scan_normalizes_filter_at_each_shifted_origin(monkeypatch):
    def evaluate(x, *_args):
        return 2. + x[0], np.array([1., 0., 0.]), None, 1. + 0.2 * x[0]

    monkeypatch.setattr(scan, "evaluate", evaluate)
    records = scan.commutators(np.array([0., 0., 1.]), None, None, None, None, 2, [0.01, 0.005], 1.)
    np.testing.assert_allclose([r["raw"] for r in records], 0., atol=1e-8)
    np.testing.assert_allclose([r["row"] for r in records], 0.4, atol=1e-8)
