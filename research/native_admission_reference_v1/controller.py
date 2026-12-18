import copy
import numpy as np
import torch

from research.native_admission_reference_v1.common import ROOT
from research.handoff_preview_reference_v1.controller import Proposal as OriginalProposal
from research.native_admission_reference_v1.signals import AdmissionSignal

ADMISSION_ENABLED = False


class AuditedDelegate:
    def __init__(self, delegate, signal):
        self.delegate, self.signal = delegate, signal
        self.rows = []

    def __getattr__(self, name):
        return getattr(self.delegate, name)

    def __deepcopy__(self, memo):
        return copy.deepcopy(self.delegate, memo)

    def __call__(self, intended):
        scenario = self.delegate.scenario
        own = '_compensation_parameters' in scenario.__dict__
        previous = scenario.__dict__.get('_compensation_parameters')
        gains = torch.as_tensor(self.signal.latest['gains'], dtype=torch.float32, device=scenario.world.device)
        delays = torch.as_tensor(self.signal.latest['delays'], dtype=torch.long, device=scenario.world.device)
        reads = []

        def parameters():
            reads.append((gains.detach().cpu().numpy().copy(), delays.detach().cpu().numpy().copy()))
            return gains, delays

        scenario._compensation_parameters = parameters
        try:
            answer = self.delegate(intended)
            for g, d in reads:
                np.testing.assert_array_equal(g, self.signal.latest['gains'].astype(np.float32))
                np.testing.assert_array_equal(d, self.signal.latest['delays'])
            self.rows.append(dict(parameter_reads=np.full(len(gains), len(reads)),
                gains=gains.detach().cpu().numpy().copy(), delays=delays.detach().cpu().numpy().copy()))
            return answer
        finally:
            if own:
                scenario._compensation_parameters = previous
            else:
                del scenario.__dict__['_compensation_parameters']


class Proposal(OriginalProposal):
    def __init__(self, scenario, delegate, enabled, world):
        super().__init__(scenario, delegate, enabled, world)
        self.signal = AdmissionSignal(self.E, admission_enabled=ADMISSION_ENABLED)
        self.controller.signal = self.signal
        self.delegate = AuditedDelegate(delegate, self.signal)
