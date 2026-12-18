import copy
from types import SimpleNamespace
import numpy as np
import torch

from research.native_admission_reference_v1.common import ROOT
from research.native_admission_reference_v1.controller import AuditedDelegate
from research.shared_public_model_reference_v1.signals import SharedDelegate


class Delegate:
    def __init__(self, scenario):
        self.scenario = scenario

    def __call__(self, intended):
        gains, delays = self.scenario._compensation_parameters()
        return intended * gains[...,None] + delays[...,None]


def test_success_identity_and_absent_method_restoration():
    scenario = SimpleNamespace(world=SimpleNamespace(device='cpu'))
    signal = SimpleNamespace(enabled=True, latest=dict(
        gains=np.full((2,5), .4, np.float32), delays=np.full((2,5), 3, np.int64)))
    action = torch.ones((2,5,2))
    old = SharedDelegate(Delegate(scenario), signal)(action)
    assert '_compensation_parameters' not in scenario.__dict__
    new = AuditedDelegate(Delegate(scenario), signal)
    torch.testing.assert_close(old, new(action), rtol=0, atol=0)
    assert '_compensation_parameters' not in scenario.__dict__
    assert (new.rows[0]['parameter_reads'] == 1).all()


def test_hypothetical_fork_retains_original_delegate_type():
    scenario = SimpleNamespace(world=SimpleNamespace(device='cpu'))
    original = Delegate(scenario)
    wrapped = AuditedDelegate(original, SimpleNamespace())
    clone = copy.deepcopy(wrapped)
    assert type(clone) is Delegate and clone is not original
