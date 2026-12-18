from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pytest
import torch
from research.B_native_restoration_baseline_v1 import kernel
from research.B_native_restoration_baseline_v1.projection import Projector
from research.B_native_restoration_baseline_v1.scope import scoped_projector


def rows():
    return np.zeros((20, 10)), np.zeros(20), np.ones(20, bool)


def test_lp_box_conflict():
    a, b, _ = rows(); a[0, 0] = 1.; b[0] = 2.
    _, slack, checks, _ = kernel.minimum_slack(a, b)
    assert slack == pytest.approx(1.) and np.max(checks) < 1e-7


def test_joint_conflict():
    a, b, mask = rows(); a[:2, 0] = [1, -1]; b[:2] = .8
    value = kernel.solve(a, b, mask, np.ones(10))
    assert value['minimum_slack'] == pytest.approx(.8)
    assert abs(value['control'][0]) < 1e-7


def test_original_feasible():
    a, b, mask = rows(); a[0, 0] = 1.; b[0] = .5
    value = kernel.solve(a, b, mask, np.zeros(10))
    assert value['minimum_slack'] == 0 and value['control'][0] == pytest.approx(.5, abs=1e-7)


def test_inactive_row():
    a, b, mask = rows(); a[0, 0] = 1.; b[0] = 100.; mask[0] = False
    value = kernel.solve(a, b, mask, np.zeros(10))
    np.testing.assert_allclose(value['control'], 0, atol=1e-8)
    assert value['minimum_slack'] == 0


def test_checked_alternate():
    a, b, mask = rows(); a[0, 0] = 1.; b[0] = .5
    with patch.object(kernel, 'nearest', side_effect=RuntimeError('test primary failure')):
        value = kernel.solve(a, b, mask, np.zeros(10))
    assert value['primary_QP_failed'] and np.max(value['qp_checks']) < 1e-6


def test_both_failed_not_silent_fallback():
    a, b, mask = rows()
    with patch.object(kernel, 'nearest', side_effect=RuntimeError('primary')):
        with patch.object(kernel, 'alternate', return_value=(None, None, {'passed': False})):
            with pytest.raises(RuntimeError, match='Both'):
                kernel.solve(a, b, mask, np.zeros(10))


def test_scope_root_and_foreign():
    old, new = object(), object()
    module = SimpleNamespace(project_cbf_forces=old)
    root, foreign = SimpleNamespace(safety_filter_mode='cbf'), object()
    with scoped_projector(module, foreign, root, new) as changed:
        assert not changed and module.project_cbf_forces is old
    with scoped_projector(module, root, root, new) as changed:
        assert changed and module.project_cbf_forces is new
    assert module.project_cbf_forces is old


def test_scope_restores_on_error():
    old, new = object(), object(); module = SimpleNamespace(project_cbf_forces=old)
    root = SimpleNamespace(safety_filter_mode='cbf')
    with pytest.raises(RuntimeError):
        with scoped_projector(module, root, root, new):
            raise RuntimeError('test')
    assert module.project_cbf_forces is old


def test_projector_diagnostics_use_actual_unrelaxed_rows():
    p = torch.zeros(2, 5, 2); p[:, :, 0] = torch.arange(5)-2
    zero = torch.zeros_like(p)
    projector = Projector()
    force, diag = projector(p, zero, zero, torch.zeros(2, 2), torch.tensor([[1., 0.], [1., 0.]]),
        torch.full((2,), .5), 1.2, .07, masses=torch.ones(5), pair_margin=.02,
        wall_margin=.03, lookahead=.7, funnel_slope=.5, k0=16., k1=8.)
    row = projector.rows[0]
    expected = np.maximum(np.where(row['active'], row['bounds']-
        np.einsum('bmn,bn->bm', row['normals'], force.numpy().reshape(2, 10)), 0.), 0.).max(-1)
    np.testing.assert_allclose(diag['max_residual'].numpy(), expected, atol=1e-7)
    np.testing.assert_allclose(force, 0, atol=1e-7)
