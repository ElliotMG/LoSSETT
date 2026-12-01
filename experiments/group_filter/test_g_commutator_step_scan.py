import numpy as np

import g_commutator_step_scan as scan


def test_step_scan_normalizes_filter_at_each_shifted_origin(monkeypatch):
    r"""Check \(v/Z-\nabla(f/Z)\) with \(f=2+x\), \(Z=1+0.2x\), and \(v=1\)."""
    def evaluate(x, *_args):
        return 2. + x[0], np.array([1., 0., 0.]), None, 1. + 0.2 * x[0]

    monkeypatch.setattr(scan, "evaluate", evaluate)
    records = scan.commutators(np.array([0., 0., 1.]), None, None, None, None, 2, [0.01, 0.005], 1.)
    np.testing.assert_allclose([r["raw"] for r in records], 0., atol=1e-8)
    np.testing.assert_allclose([r["row"] for r in records], 0.4, atol=1e-8)


def test_steps_resolve_grid_spacing_on_fine_grids():
    steps = scan.step_sizes(4, 0.001)
    assert steps[0] == 0.005
    np.testing.assert_allclose(steps[1:], np.array([1 / 8, 1 / 32, 1 / 128, 1 / 512]) * 0.001)
    assert np.all(np.diff(steps) < 0)
