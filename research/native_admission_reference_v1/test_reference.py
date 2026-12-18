import numpy as np

from research.native_admission_reference_v1.signals import replacement_mask
from research.native_admission_reference_v1.controller import AuditedDelegate


def test_exact_gate_excludes_healthy_unique_admitted_inconsistent():
    edges = np.array([0., .5, 1.])
    retained = np.zeros((2, 5, 4, 2), bool)
    retained[:, :, :2, 0] = True
    retained[0, 2, 1] = False
    healthy = np.zeros((2, 5), bool)
    healthy[0, 1] = True
    g = np.full((2, 5), .9)
    d = np.full((2, 5), 3)
    g[0, 3], d[0, 3] = .3, 0
    actual = replacement_mask(g, d, retained, healthy, edges, np.array([False, True]))
    expected = np.zeros((2, 5), bool)
    expected[0, [0, 4]] = True
    np.testing.assert_array_equal(actual, expected)


def test_delegate_restores_scenario_even_on_failure():
    from types import SimpleNamespace
    import torch
    import pytest
    scenario = SimpleNamespace(world=SimpleNamespace(device='cpu'), _compensation_parameters='saved')
    signal = SimpleNamespace(latest=dict(gains=np.ones((1, 5)), delays=np.zeros((1, 5), int)))

    class Delegate:
        def __init__(self):
            self.scenario = scenario

        def __call__(self, intended):
            g, d = self.scenario._compensation_parameters()
            assert torch.equal(g, torch.ones((1, 5)))
            assert torch.equal(d, torch.zeros((1, 5), dtype=torch.long))
            raise RuntimeError('retained test failure')

    with pytest.raises(RuntimeError, match='retained test failure'):
        AuditedDelegate(Delegate(), signal)(None)
    assert scenario._compensation_parameters == 'saved'
